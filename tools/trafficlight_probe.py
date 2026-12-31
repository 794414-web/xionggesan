#!/usr/bin/env python3
"""红绿灯链路诊断（车上跑，只读，不抢端口）。

回答三个现场必须知道的问题：
  1. TrafficLightDetectMode 当前到底是几（0 一关，全部判据都不生效）
  2. 哪吒 App 到底发不发 DETECT —— 发到 7705(cmd 路径) 还是 7706(carrotCmd 路径)
  3. 发了多少、大概几 Hz（决定「2 包确认」会延迟多久）

不 bind 端口（7705/7706 由 op 自己占着），只读 op 日志：
  - amap_navi 的 `cmd: DETECT/... index=...`            -> 走 7705
  - carrot_serv 的 `carrotCmd = DETECT, ...`            -> 走 7706
  - carrot_functions 的 `CARROT_XS ... trf=...`         -> 灯态实际变化

用法（必须用跑 openpilot 的同一用户）：
  cd /home/sxq/zuixin && .venv/bin/python tools/trafficlight_probe.py
  .venv/bin/python tools/trafficlight_probe.py --minutes 10
  .venv/bin/python tools/trafficlight_probe.py --raw        # 额外用 AF_PACKET 旁路抓包(需 sudo)

退出码：0 一切正常 / 1 参数关着 / 2 完全没收到 DETECT / 3 收到了但灯态没变
"""
from opendbc.feature_compat import environment_value
import argparse
import os
import re
import subprocess
import sys
import time

PARAM_DIRS = ('/data/params/d', os.path.expanduser('~/.comma/params/d'))
DETECT_PORTS = {7705: 'amap_navi(cmd 路径)', 7706: 'carrot_man(carrotCmd 路径)'}


def read_param(name):
  """直读参数文件：AMapKey 之类没在 params_keys.h 注册的键，Params.get 会抛异常。"""
  for d in PARAM_DIRS:
    p = os.path.join(d, name)
    try:
      with open(p, 'rb') as f:
        raw = f.read()
    except OSError:
      continue
    s = raw.split(b'\x00')[0].decode('utf-8', 'ignore').strip()
    if s:
      return s, p
  return None, None


def journal(minutes, unit):
  """取最近 N 分钟的 op 日志。返回 (行列表, 错误说明)。"""
  cmd = ['journalctl', '-u', unit, '--since', '%d min ago' % minutes,
         '--no-pager', '-o', 'cat']
  try:
    out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         timeout=30)
  except FileNotFoundError:
    return None, '没有 journalctl（不在车上？）'
  except Exception as e:
    return None, '%s: %s' % (type(e).__name__, e)
  if out.returncode != 0:
    return None, out.stderr.decode('utf-8', 'ignore').strip()[:200]
  return out.stdout.decode('utf-8', 'ignore').splitlines(), None


RE_CMD_7705 = re.compile(r'cmd:\s*DETECT/(\S+)\s+index=(\d+)')
RE_CMD_7706 = re.compile(r'carrotCmd\s*=\s*DETECT,\s*(.*)$')
RE_XS = re.compile(r'CARROT_XS\s+.*?trf=TrafficState\.(\w+)')
RE_ANY_CMD = re.compile(r'cmd:\s*(\w+)/(\S*)\s+index=')


def analyze(lines):
  hits = {'7705': [], '7706': [], 'xs': [], 'other_cmd': {}}
  for ln in lines:
    m = RE_CMD_7705.search(ln)
    if m:
      hits['7705'].append(m.group(1))
      continue
    m = RE_CMD_7706.search(ln)
    if m:
      hits['7706'].append(m.group(1))
      continue
    m = RE_ANY_CMD.search(ln)
    if m:
      hits['other_cmd'][m.group(1)] = hits['other_cmd'].get(m.group(1), 0) + 1
      continue
    m = RE_XS.search(ln)
    if m:
      hits['xs'].append(m.group(1))
  return hits


def raw_sniff(seconds):
  """AF_PACKET 旁路抓 UDP 7705/7706，只读不抢包。需要 root。"""
  import socket
  import struct
  try:
    s = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
  except PermissionError:
    print('  --raw 需要 root：sudo .venv/bin/python tools/trafficlight_probe.py --raw')
    return
  except Exception as e:
    print('  --raw 不可用: %s' % e)
    return
  s.settimeout(1.0)
  import time as _t
  end = _t.time() + seconds
  got = 0
  print('  旁路抓包 %ds（只打印含 cmd / carrotCmd 的包）...' % seconds)
  while _t.time() < end:
    try:
      pkt = s.recv(65535)
    except socket.timeout:
      continue
    except Exception:
      break
    if len(pkt) < 42 or pkt[12:14] != b'\x08\x00':
      continue
    if pkt[23] != 17:                      # UDP
      continue
    sport, dport = struct.unpack('!HH', pkt[34:38])
    if dport not in DETECT_PORTS and sport not in DETECT_PORTS:
      continue
    body = pkt[42:]
    try:
      txt = body.decode('utf-8', 'ignore')
    except Exception:
      continue
    if 'cmd' not in txt and 'carrotCmd' not in txt:
      continue
    got += 1
    print('    :%d -> %s' % (dport, txt[:200]))
  print('  共 %d 个相关包' % got)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--minutes', type=int, default=20, help='回看多少分钟日志')
  ap.add_argument('--unit', default='openpilot.service', help='systemd 单元名')
  ap.add_argument('--raw', action='store_true', help='额外旁路抓包（需 root）')
  ap.add_argument('--raw-seconds', type=int, default=30)
  args = ap.parse_args()

  print('=' * 62)
  print('红绿灯链路诊断')
  print('=' * 62)

  # ---- 1. 参数
  print('\n[1] TrafficLightDetectMode（0=全关 1=只停 2=停走）')
  val, path = read_param('TrafficLightDetectMode')
  if val is None:
    print('  未读到参数文件（%s）-> 按默认 2 处理' % ', '.join(PARAM_DIRS))
    mode = 2
  else:
    print('  值 = %s   (%s)' % (val, path))
    try:
      mode = int(val)
    except ValueError:
      mode = 2
  if mode == 0:
    print('  !! mode=0：视觉 stopSign 与外部 DETECT 都会被整体关掉，红绿灯必然不停车')
  else:
    print('  OK：红绿灯判据已启用')

  # ---- 2. 日志
  print('\n[2] 最近 %d 分钟日志（%s）' % (args.minutes, args.unit))
  lines, err = journal(args.minutes, args.unit)
  if lines is None:
    print('  跳过：%s' % err)
    hits = {'7705': [], '7706': [], 'xs': [], 'other_cmd': {}}
  else:
    print('  取到 %d 行' % len(lines))
    hits = analyze(lines)
    print('  DETECT 走 7705（amap_navi cmd 路径）: %d 包' % len(hits['7705']))
    print('  DETECT 走 7706（carrotCmd 路径）     : %d 包' % len(hits['7706']))
    if hits['7705']:
      print('    前几条 arg: %s' % ', '.join(repr(x) for x in hits['7705'][:3]))
    if hits['7706']:
      print('    前几条 arg: %s' % ', '.join(repr(x) for x in hits['7706'][:3]))
    if hits['other_cmd']:
      print('  其它命令: %s' % ', '.join('%s×%d' % (k, v) for k, v in
                                    sorted(hits['other_cmd'].items())))
    if hits['xs']:
      seq = []
      for s in hits['xs']:
        if not seq or seq[-1] != s:
          seq.append(s)
      print('  灯态变化序列: %s' % ' -> '.join(seq[:20]))
    else:
      print('  灯态变化: 无（CARROT_XS 没有 trf= 变化记录）')

  # ---- 2.5 视觉源（第二路）
  print('\n[2.5] 车载视觉源（trafficlight_vision.py -> /dev/shm/op_traffic_light_state）')
  vis_path = environment_value('OP_TRAFFIC_LIGHT_STATE_PATH', os.environ) or '/dev/shm/op_traffic_light_state'
  vis = {}
  try:
    with open(vis_path, 'r', encoding='utf-8') as f:
      import json
      vis = json.load(f)
  except (OSError, ValueError):
    pass
  if not vis:
    print('  ✗ 读不到 %s' % vis_path)
    print('    说明视觉进程没在跑，或 TrafficLightVisionEnabled=0（此时融合只能靠 App 单源）。')
  else:
    age = time.time() - float(vis.get('ts', 0) or 0)
    names = {0: 'unknown', 1: 'red', 2: 'green'}
    print('  state=%s conf=%.2f  (%.1fs 前)  后端=%s %sHz 延迟=%sms'
          % (names.get(int(vis.get('state', 0)), '?'), float(vis.get('conf', 0) or 0), age,
             vis.get('kind', '?'), vis.get('hz', '?'), vis.get('lat_ms', '?')))
    if age > 3.0:
      print('  ✗ 数据已过期 %.0fs —— 视觉进程可能挂了（journalctl | grep tlvision）' % age)
    elif int(vis.get('state', 0)) == 0:
      print('  · 当前没看到可信信号灯（正常：不在路口 / 灯太远 / 画面过曝）')

  defaults = {'TrafficLightVisionEnabled': 0, 'TrafficLightVisionFrequencyHz': 3, 'TrafficLightFusionMode': 1}
  for k, dv in defaults.items():
    v, _p = read_param(k)
    print('  %-16s = %s' % (k, v if v is not None else '%s（默认）' % dv))

  # ---- 3. 结论
  n = len(hits['7705']) + len(hits['7706'])
  print('\n[3] 结论')
  rc = 0
  if mode == 0:
    print('  ✗ 参数是 0，先把 TrafficLightDetectMode 设成 2：')
    print('      echo -n 2 > /data/params/d/TrafficLightDetectMode   (属主须与 op 同用户)')
    print('      或上车机页面改「红绿灯检测模式」= 停走模式')
    rc = 1
  elif n == 0:
    print('  ✗ %d 分钟内一条 DETECT 都没收到。' % args.minutes)
    print('    说明 App/手机侧没有在下发红绿灯结果（不是 op 丢掉，是压根没来）。')
    print('    先确认：App 里红绿灯检测开关是否打开、手机摄像头是否对准前方。')
    rc = 2
  else:
    rate = n / float(max(1, args.minutes * 60))
    print('  ✓ 收到 DETECT 共 %d 包，平均 %.2f Hz' % (n, rate))
    if rate < 0.2:
      print('    !! 频率偏低。「2 包确认」需要至少 0.5/Hz 秒才生效，')
      print('       2Hz 下约 1 秒，这里可能更久 —— 建议让 App 提高发送频率。')
    if hits['xs']:
      print('  ✓ 灯态有变化，链路已打通')
    else:
      print('  ! 收到 DETECT 但灯态没有变化，检查：')
      print('     - 车在路口转弯中？(方向盘 >20° 会整体关掉判灯)')
      print('     - 是否 myDrivingMode=High（高速模式不判灯）')
      rc = 3

  if args.raw:
    print('\n[4] 旁路抓包')
    raw_sniff(args.raw_seconds)

  print('')
  return rc


if __name__ == '__main__':
  sys.exit(main())
