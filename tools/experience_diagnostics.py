#!/usr/bin/env python3
"""上车前一键自检：把所有「只能上车才能发现」的失败提前到点火之前。

为什么需要这个
--------------
这套改动里有相当一部分错的代价很大（红灯不停 = 闯红灯），但错的表现又很安静：
进程起来了、日志也在刷，只是某一路数据没接上。真正上车再逐条排查，一次路口
就要跑一趟车。这个脚本把能静态判定的东西全查一遍，上车只需要：

    python3 -m tools.experience_diagnostics

逐项 PASS / WARN / FAIL，每条 WARN/FAIL 都带「怎么修」。

刻意不 import 被测模块
----------------------
诊断工具如果依赖被诊断的代码，被测文件一坏它就跟着坏，最后只剩一句 traceback。
所以参数读取、端口探测、模型形状检查全部在这里重写一遍（源码路径/键名与
selfdrive/carrot 保持一致，冲突时以那边为准）。

退出码：0 = 无 FAIL，1 = 有 FAIL。
"""
from opendbc.feature_compat import environment_value
import argparse
import json
import os
import re
import socket
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

VISION = os.path.join(ROOT, 'selfdrive', 'carrot', 'trafficlight_vision.py')
SERV = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_serv.py')
FUNC = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_functions.py')
NAVI = os.path.join(ROOT, 'selfdrive', 'carrot', 'amap_navi.py')
BRIDGE = os.path.join(ROOT, 'selfdrive', 'carrot', 'nav_route_bridge.py')
CMDAUD = os.path.join(ROOT, 'selfdrive', 'experience', 'assistant', 'command_audit.py')
PROC = os.path.join(ROOT, 'system', 'manager', 'process_config.py')
MODEL = os.path.join(ROOT, 'tools', 'camerastream', 'best.onnx')

SERV_SHM = '/dev/shm/op_traffic_light_state'
AHEAD_SHM = environment_value('OP_NAV_LIGHT_AHEAD_PATH', os.environ) or '/dev/shm/op_navigation_light_ahead'
BUS_OFFSET = environment_value('NETA_BUS_OFFSET_PATH', os.environ) or '/data/data/neta_bus_offset'
GOAL_FILE = '/tmp/op_navigation_goal'
TL_AUDIT = '/tmp/op_traffic_light_audit'
CMD_AUDIT = environment_value('OP_COMMAND_AUDIT_DIR', os.environ) or '/tmp/op_command_audit'

# 端口：(名字, 协议, 谁应该在上面)
PORTS = [
  (4210, 'udp', 'App 设备发现'),
  (7705, 'udp', 'App 命令/状态'),
  (7706, 'udp', 'App 主入口 -> carrot_man'),
  (7709, 'tcp', '路线桥 -> carrot_man'),
  (8082, 'tcp', 'fleet_manager'),
  (8889, 'tcp', 'cfif'),
]

# 红绿灯链路的关键常量（源码级回归门禁）。右边是「允许范围 + 越界意味着什么」。
TL_GUARDS = [
  ('TL_RED_CONFIRM_SEC', 0.3, 3.0, '判红确认时长；<0.3 等于一帧即红（遇车就刹）'),
  ('TL_HOLD_SEC', 1.0, 6.0, 'App 结果保鲜；<1.0 两包之间会掉成「无灯」'),
  ('TL_EXT_STALE_SEC', 0.5, 20.0, 'App 源失效判据'),
  ('TL_VIS_STALE_SEC', 0.5, 20.0, '视觉源失效判据'),
  ('TL_VIS_MIN_CONF', 0.2, 0.9, '视觉最低可信度；太低会用噪声否决 App'),
  # [navigation_light_prior] 导航先验的三个常量。都是「只会更保守」的方向，越界就是行为变了。
  ('TL_NAV_GUARD_M', 20.0, 200.0, '护栏距离；<20 基本不触发，>200 每个路口都拖半秒'),
  ('TL_NAV_GREEN_CONFIRM_SEC', 0.2, 2.0, '单源绿确认；>2s 会被当成「绿灯不起步」'),
  ('GATE_NEAR_M', 60.0, 400.0, '视觉全速档距离；太小远处红灯还没看清'),
]

REQ_PROCS = ['nav_route_bridge', 'traffic_light_observer']


class R(object):
  def __init__(self):
    self.items = []
    self.n = {'ok': 0, 'warn': 0, 'fail': 0, 'skip': 0}

  def add(self, level, name, detail='', fix=''):
    self.items.append((level, name, detail, fix))
    self.n[level] += 1

  def ok(self, name, detail='', fix=''):
    self.add('ok', name, detail, fix)

  def warn(self, name, detail='', fix=''):
    self.add('warn', name, detail, fix)

  def fail(self, name, detail='', fix=''):
    self.add('fail', name, detail, fix)

  def skip(self, name, detail=''):
    self.add('skip', name, detail)

  def code(self):
    return 1 if self.n['fail'] else 0

  def dump(self):
    sym = {'ok': ' ok ', 'warn': 'WARN', 'fail': 'FAIL', 'skip': ' -- '}
    for lv, name, detail, fix in self.items:
      line = ' [%s] %s' % (sym[lv], name)
      if detail:
        line += '  %s' % detail
      print(line)
      if lv in ('warn', 'fail') and fix:
        for f in fix.split('\n'):
          print('        -> %s' % f)


# ---------------------------------------------------------------- 参数（直读文件）

def param_dirs():
  d = []
  for p in (environment_value('OP_PARAM_DIR', os.environ), os.path.expanduser('~/.comma/params/d'),
            '/data/params/d', '/cache/params/d'):
    if p and p not in d:
      d.append(p)
  return d


def param_text(key):
  for d in param_dirs():
    p = os.path.join(d, key)
    try:
      with open(p, 'rb') as f:
        v = f.read().strip().rstrip(b'\x00').decode('utf-8', 'ignore').strip()
      if v:
        return v
    except OSError:
      pass
  return ''


def _int(text, default=None):
  try:
    return int(float(text))
  except (TypeError, ValueError):
    return default


# ---------------------------------------------------------------- 1 环境

def chk_env(r):
  print('\n== 1. 运行环境 ==')
  v = sys.version_info
  r.ok('python %d.%d.%d' % (v[0], v[1], v[2])) if v[:2] >= (3, 7) else \
    r.fail('python 版本过低', '%d.%d' % v[:2], '需要 >= 3.7')

  try:
    import numpy as np
    r.ok('numpy %s' % np.__version__)
  except ImportError:
    r.fail('numpy 缺失', '', 'pip3 install numpy（车上一般已有）')

  have_ort = have_cv = None
  try:
    import onnxruntime as ort
    have_ort = ort.__version__
    r.ok('onnxruntime %s' % have_ort)
  except ImportError:
    r.warn('onnxruntime 未安装', '',
           'pip3 install onnxruntime  # 视觉红绿灯需要；不上车只是少一路源')
  try:
    import cv2
    have_cv = cv2.__version__
    r.ok('cv2 %s' % have_cv)
  except ImportError:
    r.warn('cv2 未安装', '', 'pip3 install opencv-python-headless（截图/留证需要）')
  if have_ort is None and have_cv is None:
    r.fail('两个推理后端都没有', '', '视觉红绿灯会直接退出，融合退化为 App 单源')

  try:
    os.sched_getaffinity(0)
    ncpu = len(os.sched_getaffinity(0))
  except AttributeError:
    ncpu = os.cpu_count() or 1
  (r.ok if ncpu >= 2 else r.warn)('CPU %d 核' % ncpu, '',
                                  '单核跑 YOLO 会抢 modeld 的时间，考虑降到 2Hz')

  if os.path.exists('/dev/shm'):
    try:
      st = os.statvfs('/dev/shm')
      free = st.f_bavail * st.f_frsize / 1048576.0
      (r.ok if free >= 16 else r.warn)(
        '/dev/shm 可用 %.0f MB' % free, '',
        '证据图/状态文件都写这里；<16MB 时建议关 TLAuditEnable 或调小 TLAuditMax')
    except OSError:
      r.skip('/dev/shm 容量', 'statvfs 失败')
  else:
    r.warn('/dev/shm 不存在', '', '红绿灯状态文件默认路径就在那里，需要改 OP_TRAFFIC_LIGHT_STATE_PATH')


# ---------------------------------------------------------------- 2 模型

def chk_model(r):
  print('\n== 2. 模型 ==')
  if not os.path.exists(MODEL):
    r.fail('模型不存在', MODEL, '把 tools/camerastream/best.onnx 拷到车上同路径')
    return
  r.ok('模型存在', '%.1f MB' % (os.path.getsize(MODEL) / 1048576.0))

  try:
    sys.path.insert(0, ROOT)
    from selfdrive.carrot.trafficlight_vision import CLASSES
    ncls_expect = len(CLASSES)
  except Exception:
    ncls_expect = 7
  if ncls_expect != 7:
    r.warn('类别表长度 %d' % ncls_expect, '期望 7',
           'CLASSES 与模型输出通道对不上会导致类别映射错位')
  else:
    r.ok('类别表 7 类（GREEN×2/RED/RED_LEFT/YELLOW/GREEN_LEFT/RED_YELLOW）')

  try:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(MODEL, so, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    shape = [d if isinstance(d, int) else -1 for d in inp.shape]
    (r.ok if shape[2:4] == [512, 512] else r.warn)(
      '输入形状 %s' % shape, '',
      '模型若不是 512，--imgsz 自动探测会兜住，但显存/CPU 预算要重算')
    nc = None
    try:
      nc = int(out.shape[1]) - 4
    except (TypeError, IndexError):
      pass
    if nc is None:
      r.warn('输出通道读不出', str(out.shape), '解码会自动识形态，但建议核一次')
    elif nc != ncls_expect:
      r.fail('模型类别数 %s != 类别表 %d' % (nc, ncls_expect), str(out.shape),
             '类别表与模型不匹配 -> 颜色映射会错（可能把红绿对调）')
    else:
      r.ok('输出 %d 通道 = 4 + %d 类，与类别表一致' % (nc + 4, nc))
  except ImportError:
    r.skip('模型形状检查', '没有 onnxruntime')
  except Exception as e:
    r.warn('模型加载失败', '%s: %s' % (type(e).__name__, e),
           'onnxruntime 版本太旧/模型损坏；先 `python3 -c "import onnxruntime"` 试')


# ---------------------------------------------------------------- 3 参数

def chk_params(r):
  print('\n== 3. 参数 ==')
  if not param_dirs():
    r.fail('找不到 Params 目录', '', '设 OP_PARAM_DIR 指向 ~/.comma/params/d')
    return
  r.ok('Params 目录', param_dirs()[0])

  reg = {}
  try:
    sys.path.insert(0, ROOT)
    from openpilot.common.params import Params
    p = Params()
    for k in ('TrafficLightDetectMode', 'TrafficLightFusionMode', 'TrafficLightVisionEnabled',
              'TrafficLightVisionFrequencyHz', 'TLAuditEnable', 'TLArrowWeight'):
      try:
        p.get(k)
        reg[k] = True
      except Exception:
        reg[k] = False
  except Exception:
    reg = {}

  mode = param_text('TrafficLightDetectMode')
  mi = _int(mode, 2)
  (r.ok if mi == 2 else r.warn)('TrafficLightDetectMode = %s' % (mode or '(空)默认2'), '',
                                '0=关掉红绿灯 1=只提示 2=参与停车')

  fm = param_text('TrafficLightFusionMode')
  fi = _int(fm, 1)
  if fi in (0, 1, 2, 3):
    r.ok('TrafficLightFusionMode = %s' % (fm or '(空)默认1'), {0: '仅 App', 1: 'AND(保守)',
                                                    2: 'OR(激进)', 3: '仅视觉'}[fi])
  else:
    r.warn('TrafficLightFusionMode 取值异常', fm, '只认 0/1/2/3，其余按 1 处理')

  ve = param_text('TrafficLightVisionEnabled')
  if ve == '0':
    r.warn('TrafficLightVisionEnabled = 0（已关）', '',
           'traffic_light_observer 不起来，融合退化为 App 单源；--force 可临时绕过')

  for k, v in sorted(reg.items()):
    if not v:
      r.warn('%s 未在 Params 注册' % k, '',
             'Params.get/Put 会抛 UnknownKeyName；OP 侧已改直读参数文件，\n'
             '但**UI 里改这个键可能不生效**，需要用 echo 直接写文件')

  key = param_text('AMapKey1')
  if key:
    r.ok('AMapKey1 已配置', key[:4] + '***' + key[-4:] if len(key) > 10 else '***')
  else:
    r.warn('AMapKey1 为空', '', '路线桥会退到 /tmp/op_amap_key / ~/.amap_key；'
                                '高德 Web 服务 key 与 Android key 不通用（报 10009）')


# ---------------------------------------------------------------- 4 总线基准

def chk_bus(r):
  print('\n== 4. CAN 总线基准 ==')
  if not os.path.exists(BUS_OFFSET):
    r.warn('偏移文件不存在', BUS_OFFSET,
           '默认按 0/1/2 走；若这车不是标准布局，转向/刹车会串总线\n'
           'echo 1 > /data/data/neta_bus_offset（具体值见 11_总线基准与门禁文件核查）')
    return
  try:
    with open(BUS_OFFSET) as f:
      txt = f.read().strip()
  except OSError as e:
    r.warn('偏移文件读不出', str(e))
    return
  val = _int(txt, 0)
  (r.ok if txt in ('0', '1', '2') else r.warn)(
    'neta_bus_offset = %r' % txt, '',
    '非 0/1/2 会被当成无效并回落 0；确认没有多余换行/空格')


# ---------------------------------------------------------------- 5 端口

def _listening_ports():
  """从 /proc/net 读已绑定端口。返回 {'udp': set, 'tcp': set}。"""
  out = {'udp': set(), 'tcp': set()}
  for name, path in (('udp', '/proc/net/udp'), ('tcp', '/proc/net/tcp')):
    try:
      with open(path) as f:
        lines = f.readlines()[1:]
    except OSError:
      continue
    for ln in lines:
      parts = ln.split()
      if len(parts) < 4:
        continue
      try:
        port = int(parts[1].split(':')[1], 16)
      except (IndexError, ValueError):
        continue
      if name == 'tcp' and parts[3] != '0A':   # 0A = LISTEN
        continue
      out[name].add(port)
  return out


def chk_ports(r):
  print('\n== 5. 端口 ==')
  if not os.path.exists('/proc/net/udp'):
    r.skip('端口检查', '非 Linux（PC 预检不查端口）')
    return
  lp = _listening_ports()
  for port, proto, who in PORTS:
    if port in lp[proto]:
      r.ok('%s/%s 已监听' % (port, proto), who)
    else:
      r.warn('%s/%s 未监听' % (port, proto), who,
             'amap_navi / carrot_man 没起来，或进程崩了（journalctl -u comma | grep %d）'
             % port)


# ---------------------------------------------------------------- 6 相机

def chk_camera(r):
  print('\n== 6. 相机 / VisionIPC ==')
  try:
    sys.path.insert(0, ROOT)
    from msgq.visionipc import VisionIpcClient
    streams = VisionIpcClient.available_streams('camerad', block=False)
  except Exception as e:
    r.skip('VisionIPC 流', '%s: %s' % (type(e).__name__, str(e)[:60]))
    return
  names = [str(s) for s in streams]
  if not names:
    r.fail('camerad 没有可用流', '', 'camerad 没启动，或模型/相机没配好')
    return
  r.ok('camerad 流', ', '.join(names))
  has_road = any('ROAD' in n and 'WIDE' not in n for n in names)
  (r.ok if has_road else r.warn)('road 流可用' if has_road else '缺 road 流', '',
                                 '视觉红绿灯默认取 road；可用 --stream wide 改')


# ---------------------------------------------------------------- 7 红绿灯链路

def _const(src_text, name):
  m = re.search(r'^%s\s*=\s*([0-9.]+)' % re.escape(name), src_text, re.M)
  return float(m.group(1)) if m else None


def chk_tl(r):
  print('\n== 7. 红绿灯链路 ==')
  for path, name in ((VISION, '视觉检测'), (SERV, 'carrot_serv'),
                     (NAVI, 'amap_navi'), (CMDAUD, '命令留证')):
    (r.ok if os.path.exists(path) else r.fail)(
      '%s 文件存在' % name, os.path.basename(path),
      'deploy_*.sh 没拷全' if not os.path.exists(path) else '')

  # 常量分居两个文件：判红/保鲜在 carrot_functions，灯态保鲜在 carrot_serv。
  # 两处都搜，免得只改一边就漏检。
  tl_src = ''
  for path in (FUNC, SERV, VISION):
    try:
      tl_src += open(path, encoding='utf-8').read() + '\n'
    except OSError:
      pass
  for name, lo, hi, why in TL_GUARDS:
    v = _const(tl_src, name)
    if v is None:
      r.fail('%s 找不到' % name, '', '源码被改坏了？这条是判红/保鲜的核心')
      continue
    if lo <= v <= hi:
      r.ok('%s = %g' % (name, v))
    else:
      r.fail('%s = %g 越界 [%g, %g]' % (name, v, lo, hi), '', why)

  try:
    proc_src = open(PROC, encoding='utf-8').read()
  except OSError:
    proc_src = ''
  for name in REQ_PROCS:
    (r.ok if ('"%s"' % name) in proc_src else r.fail)(
      '进程已注册 %s' % name, '',
      'system/manager/process_config.py 里没有它，代码改了但根本不会跑')

  # 视觉状态文件新鲜度
  if not os.path.exists(SERV_SHM):
    r.warn('%s 不存在' % SERV_SHM, '',
           'traffic_light_observer 没在跑（only_onroad：只有 onroad 才启动）')
  else:
    try:
      import time
      age = time.time() - os.path.getmtime(SERV_SHM)
      with open(SERV_SHM, encoding='utf-8') as f:
        obj = json.loads(f.read().strip() or '{}')
      if age <= 5.0:
        r.ok('视觉状态新鲜', '%.1fs 前 state=%s conf=%s top=%s'
             % (age, obj.get('state'), obj.get('conf'), obj.get('top', '-')))
      else:
        r.warn('视觉状态已过期 %.0fs' % age, str(obj),
               'traffic_light_observer 挂了或没在推理；这段时间融合会退化成 App 单源')
    except Exception as e:
      r.warn('视觉状态读不出', str(e), '半行/非法 JSON：写侧不是原子写？')

  # 导航灯位先验（第三源，只做位置）。没开导航时这里 WARN 是正常的。
  if not os.path.exists(AHEAD_SHM):
    r.warn('%s 不存在' % AHEAD_SHM, '',
           '没开导航 / 路线桥没跑。不影响判红判绿，只是少了算力调度与盲区诊断')
  else:
    try:
      age = time.time() - os.path.getmtime(AHEAD_SHM)
      with open(AHEAD_SHM, encoding='utf-8') as f:
        kv = json.loads(f.read().strip() or '{}')
      d = kv.get('dist')
      name = ('前方灯距 %.0fm' % d) if isinstance(d, (int, float)) else '在导航但前方无灯'
      (r.ok if age <= 5.0 else r.warn)(
        name, 'age=%.1fs n=%s total=%s off=%s'
        % (age, kv.get('n'), kv.get('total'), kv.get('off_m')),
        'age 大 = 路线桥没在写（没在导航？进程挂了？）')
      # 灯位没跟路线同基准转换的典型症状：dist 卡在 ~500 且永远不为 0
      if isinstance(d, (int, float)) and d > 450 and (kv.get('total') or 0) > 0:
        r.fail('灯距 %.0fm 不合理（疑似基准没同转）' % d, '',
               '见 03_文档/16 第 3 节：GCJ/WGS 漏转会差约 538m')
    except Exception as e:
      r.warn('导航灯距读不出', str(e), '半行/非法 JSON：写侧不是原子写？')

  for d, name in ((TL_AUDIT, '视觉留证'), (CMD_AUDIT, '命令留证')):
    if os.path.isdir(d):
      n = len(os.listdir(d))
      r.ok('%s 目录可写' % name, '%s（%d 项）' % (d, n))
    else:
      r.warn('%s 目录不存在' % name, d,
             '首次写会自动建；若一直是 warn 说明目录不可写（只读根分区？）')


# ---------------------------------------------------------------- 8 路线

def chk_route(r):
  print('\n== 8. 路线桥 ==')
  (r.ok if os.path.exists(BRIDGE) else r.fail)('nav_route_bridge 存在', '')
  goal = ''
  try:
    with open(GOAL_FILE, encoding='utf-8') as f:
      goal = f.read().strip()
  except OSError:
    pass
  if goal:
    r.ok('目的地', goal + '（App 推过来后由 carrot_serv 落盘）')
  else:
    r.warn('尚无目的地', GOAL_FILE, '正常：App 还没下发导航；上车前不用管')

  key = param_text('AMapKey1')
  if key and len(key) < 20:
    r.warn('AMapKey1 长度可疑', '%d 字符' % len(key), 'Web 服务 key 一般 32 位')


# ---------------------------------------------------------------- main

def main():
  ap = argparse.ArgumentParser(description='上车前一键自检')
  ap.add_argument('--json', action='store_true', help='另存一份 JSON 结果')
  ap.add_argument('--out', default='', help='JSON 输出路径')
  ap.add_argument('--only', default='', help='只跑某几节，逗号分隔：env,model,params,bus,ports,camera,tl,route')
  a = ap.parse_args()

  print('=' * 62)
  print('上车前自检   root=%s' % ROOT)
  print('=' * 62)

  r = R()
  secs = {
    'env': chk_env, 'model': chk_model, 'params': chk_params, 'bus': chk_bus,
    'ports': chk_ports, 'camera': chk_camera, 'tl': chk_tl, 'route': chk_route,
  }
  want = [s.strip() for s in a.only.split(',') if s.strip()] or list(secs)
  for name in want:
    fn = secs.get(name)
    if fn is None:
      print('未知小节: %s' % name)
      continue
    try:
      fn(r)
    except Exception as e:
      r.fail('%s 小节异常' % name, '%s: %s' % (type(e).__name__, e))

  print('\n' + '=' * 62)
  r.dump()
  print('-' * 62)
  print('合计 %d ok / %d warn / %d fail / %d skip'
        % (r.n['ok'], r.n['warn'], r.n['fail'], r.n['skip']))
  if r.n['fail']:
    print('结论：有 %d 项 FAIL，先修完再上车。' % r.n['fail'])
  elif r.n['warn']:
    print('结论：可以上车，注意上面 WARN 项（多数是「少一路源」，不是「会撞」）。')
  else:
    print('结论：全绿。')

  if a.json or a.out:
    out = a.out or '/tmp/op_experience_diagnostics.json'
    try:
      with open(out, 'w', encoding='utf-8') as f:
        json.dump([{'level': lv, 'name': n, 'detail': d, 'fix': fx}
                   for lv, n, d, fx in r.items], f, ensure_ascii=False, indent=1)
      print('JSON -> %s' % out)
    except OSError as e:
      print('JSON 写失败: %s' % e)
  return r.code()


if __name__ == '__main__':
  sys.exit(main())
