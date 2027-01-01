#!/usr/bin/env python3
"""车载视觉红绿灯 + 双源融合 本地模拟器（不连车、不依赖真实 cv2/onnx）。

和 trafficlight_selftest.py 同一套路：用 ast 从真源文件抽出函数与类，注入假
cv2/time 后直接跑，测的是车上真正会执行的那段代码。

覆盖：
  V1 NV12 布局        stride > width 时能否正确裁列；YUV->BGR 往返误差
  V2 letterbox        缩放/填充算得对，逆变换能把框还原回原图坐标
  V3 YOLO 解码        两种导出格式（含 NMS / 原始）、置信度阈值、按类 NMS
  V4 选灯             ROI 过滤：太靠下、太细长、太大、居中优先
  V5 状态机          时间窗投票、单帧噪声不翻转、红->绿迟滞
  V6 IPC             publish 原子写 + carrot 侧 _read_kv_file 能读回
  V7 融合判决        AND/OR/仅视觉、单源降级、冲突压制（核心）
  V8 端到端          15 秒仿真：App 2Hz + 视觉 3Hz，App 掉线后视觉独立撑住

用法：python tools/tlvision_selftest.py
退出码 0 = 全通过。
"""
import ast
import json
import os
import sys
import tempfile
import textwrap
import traceback
import importlib.util
import types
import math
import stat
from enum import Enum

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VISION = os.path.join(ROOT, 'selfdrive', 'carrot', 'trafficlight_vision.py')
FUNC = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_functions.py')

PASS = 0
FAIL = []


def check(name, cond, detail=''):
  global PASS
  if cond:
    PASS += 1
    print('  PASS %s' % name)
  else:
    FAIL.append(name)
    print('  FAIL %s   %s' % (name, detail))


def load(path, ns, funcs=(), methods=(), classes=(), assigns=()):
  """把指定顶层函数/类/赋值、以及类里指定方法，exec 进 ns。"""
  src = open(path, encoding='utf-8').read()
  tree = ast.parse(src)
  funcs, methods = set(funcs), set(methods)
  classes, assigns = set(classes), set(assigns)
  got = set()
  for node in tree.body:
    if isinstance(node, ast.Assign):
      names = {t.id for t in node.targets if isinstance(t, ast.Name)}
      if names & assigns:
        ns.update({n: None for n in names & assigns})
        exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), ns)
        got |= names & assigns
    elif isinstance(node, ast.FunctionDef) and node.name in funcs:
      exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), ns)
      got.add(node.name)
    elif isinstance(node, ast.ClassDef):
      if node.name in classes:
        body = []
        for sub in node.body:
          if isinstance(sub, ast.FunctionDef) and (not methods or sub.name in methods):
            body.append(sub)
          elif not isinstance(sub, ast.FunctionDef):
            body.append(sub)
        new = ast.ClassDef(name=node.name, bases=node.bases, keywords=node.keywords,
                           body=body or [ast.Pass()], decorator_list=node.decorator_list)
        ast.fix_missing_locations(new)
        exec(compile(ast.Module(body=[new], type_ignores=[]), path, 'exec'), ns)
        got.add(node.name)
      # 方法单独抽成顶层函数（第一参数 self 调用时手动传），
      # 这样白菜测试不用实例化整个 CarrotPlanner。
      for sub in node.body:
        if isinstance(sub, ast.FunctionDef) and sub.name in methods:
          fn = ast.FunctionDef(name=sub.name, args=sub.args, body=sub.body,
                               decorator_list=[], returns=sub.returns, type_comment=None)
          ast.fix_missing_locations(fn)
          exec(compile(ast.Module(body=[fn], type_ignores=[]), path, 'exec'), ns)
          got.add(sub.name)
  missing = (funcs | methods | classes | assigns) - got
  if missing:
    raise RuntimeError('抽不到: %s (来自 %s)' % (sorted(missing), os.path.basename(path)))


class FakeTime(object):
  t = 1000.0

  @classmethod
  def monotonic(cls):
    return cls.t

  @classmethod
  def time(cls):
    return cls.t

  @classmethod
  def sleep(cls, s):
    cls.t += s


class FakeCV2(object):
  """只实现 resize：模拟器不测插值质量，只测几何变换（scale/pad/逆变换）。"""

  INTER_LINEAR = 1

  @staticmethod
  def resize(img, size, interpolation=None):
    w, h = size
    ih, iw = img.shape[:2]
    yi = (np.arange(h) * ih / h).astype(np.int64).clip(0, ih - 1)
    xi = (np.arange(w) * iw / w).astype(np.int64).clip(0, iw - 1)
    return img[yi][:, xi]


# ---------------------------------------------------------------- 加载真代码

def build():
  def _install_perception_modules():
    """Load the real profile/contract modules under their runtime names.

    The selftest extracts trafficlight_vision.py, so normal package imports are
    absent. Installing the small dependency chain keeps LightStateMachine on
    the production temporal implementation instead of duplicating it here.
    """
    pkg_dirs = {
      'openpilot': os.path.join(ROOT),
      'openpilot.selfdrive': os.path.join(ROOT, 'selfdrive'),
      'openpilot.selfdrive.experience': os.path.join(ROOT, 'selfdrive', 'experience'),
      'openpilot.selfdrive.experience.perception': os.path.join(ROOT, 'selfdrive', 'experience', 'perception'),
    }
    for name, path in pkg_dirs.items():
      if name not in sys.modules:
        mod = types.ModuleType(name)
        mod.__path__ = [path]
        sys.modules[name] = mod

    def load_module(name, path):
      if name in sys.modules:
        return sys.modules[name]
      spec = importlib.util.spec_from_file_location(name, path)
      mod = importlib.util.module_from_spec(spec)
      sys.modules[name] = mod
      spec.loader.exec_module(mod)
      return mod

    load_module('openpilot.selfdrive.experience.contracts',
                os.path.join(ROOT, 'selfdrive', 'experience', 'contracts.py'))
    load_module('openpilot.selfdrive.experience.perception.profiles',
                os.path.join(ROOT, 'selfdrive', 'experience', 'perception', 'profiles.py'))
    load_module('openpilot.selfdrive.experience.perception.signals',
                os.path.join(ROOT, 'selfdrive', 'experience', 'perception', 'signals.py'))
    load_module('openpilot.selfdrive.experience.perception.temporal',
                os.path.join(ROOT, 'selfdrive', 'experience', 'perception', 'temporal.py'))
    load_module('openpilot.selfdrive.experience.perception.vision_state',
                os.path.join(ROOT, 'selfdrive', 'experience', 'perception', 'vision_state.py'))

  _install_perception_modules()

  def _feature_paths(_env):
    return type('Paths', (), {
      'traffic_light_state': '/tmp/tlvision_selftest_state',
      'navigation_light_ahead': '/tmp/tlvision_selftest_nav',
      'traffic_light_audit_dir': '/tmp/tlvision_selftest_audit',
    })()

  ns = {'np': np, 'time': FakeTime, 'math': math, 'os': os, 'sys': sys, 'cv2': FakeCV2,
        'json': json, 'argparse': None, 'print': print,
        'FeaturePaths': type('FeaturePaths', (), {
          'from_environment': staticmethod(_feature_paths),
        })}
  load(VISION, ns,
        funcs=('log', 'nv12_to_bgr', 'split_nv12', 'letterbox', 'nms',
                 'decode_yolo_output', '_unletterbox', 'publish',
               'audit_report', 'exposure_stats', 'exposure_verdict',
              '_agg_stats', '_exposure_fix_lines', 'nav_gate', 'gate_hz',
              'squash_resize', '_unwarp', '_to_source'),
       classes=('LightStateMachine', 'AuditWriter'),
       assigns=('CLASSES', 'CLS_TO_STATE', 'STATE_NAMES', 'STATE_PATH',
                 'AUDIT_DIR_DEFAULT', 'AUDIT_MAX_IMAGES', 'AUDIT_MAX_BYTES', 'AUDIT_EVERY_SEC',
                 'NAV_AHEAD_PATH', 'GATE_NEAR_M', 'GATE_IDLE_HZ',
                'GATE_STALE_SEC', 'GATE_READ_SEC', 'RESIZE_MODES'))
  return ns


def build_func(tmpdir):
  """抽 carrot_functions 的融合判决真代码。"""
  vision_state = sys.modules['openpilot.selfdrive.experience.perception.vision_state']
  ns = {'time': FakeTime, 'os': os, 'stat': stat, 'np': np, 'Enum': Enum, 'DT_MDL': 0.05,
        'evaluate_vision_state': vision_state.evaluate_vision_state,
        'TL_VIS_STATE_PATH': os.path.join(tmpdir, 'op_traffic_light_state'),
        'TL_NAV_AHEAD_PATH': os.path.join(tmpdir, 'op_navigation_light_ahead_none'),
        'OP_PARAM_DIR': os.path.join(tmpdir, 'params')}
  load(FUNC, ns,
       funcs=('_read_kv_file', '_param_file_int'),
       methods=('_apply_ext_traffic_state', '_read_vision_state', '_read_nav_tl',
                '_reset_green_confirmation', '_tl_gate', '_update_tl_highway'),
       classes=('TrafficState', 'XState', 'DrivingMode'),
       assigns=('TL_RED_CONFIRM_SEC', 'TL_EXT_STALE_SEC',
                'TL_VIS_STALE_SEC', 'TL_VIS_READ_INTERVAL', 'TL_FUSION_DEFAULT',
                'TL_VIS_MIN_CONF',
                'TL_NAV_STALE_SEC', 'TL_NAV_READ_INTERVAL', 'TL_NAV_GUARD_M',
                'TL_NAV_BLIND_M', 'TL_NAV_GREEN_CONFIRM_SEC', 'TL_NAV_BLIND_SEC',
                'TL_NAV_BLIND_LOG_SEC',
                'TL_HW_ENTER_KPH', 'TL_HW_EXIT_KPH', 'TL_HW_HOLD_SEC',
                'TL_HW_EXIT_SEC', 'TL_TURN_MIN_SPEED_KPH', 'TL_TURN_ANGLE_DEG',
                'TL_GATE_WARMUP_SEC'))
  return ns


class Obj(object):
  def __init__(self, **kw):
    self.__dict__.update(kw)


def make_planner(ns, **kw):
  base = dict(trafficState=ns['TrafficState'].off,
              trafficLightDetectMode=2,
              myDrivingMode=ns['DrivingMode'].Normal,
              extTrafficState=0, extTrafficStateT=-1e9,
               visTrafficState=0, visTrafficConf=0.0, visTrafficT=-1e9,
               visTrafficReadT=1e18, visTrafficSeen=False, tlConflict=0,
               visTrafficAge=None, _visionWatermark=None, _visionFileSignature=None,
              # [navigation_light_prior] 导航先验默认关闭（ReadT 远古 -> 节流挡住不读文件）
              navTlDist=None, navTlN=0, navTlReadT=1e18,
              navBlindT=0.0, navBlindLogT=-1e9, _visionPayloadCache={},
              _tlAppFreshAfter=0.0, _tlAppStart=None, _tlAppConsumedT=0.0,
              _tlAppGreenFirstSourceT=None, _tlVisionGreenFirstSourceNs=None, _tlVisionFreshAfterNs=0,
              tlFusionMode=1,
              # 门控默认全开（不在高速、不在转弯、已过冷启动）
              tlHighway=False, tlHighSince=None, tlLowSince=None, tlGateReason='',
              tlGateOpenPrev=True, _tlWarmupPending=False)
  base.update(kw)
  p = Obj(**base)
  p._apply_ext_traffic_state = lambda cs, v_ego_kph=0.0: ns['_apply_ext_traffic_state'](p, cs, v_ego_kph)
  p._reset_green_confirmation = lambda: ns['_reset_green_confirmation'](p)
  p._read_vision_state = lambda *args, **kwargs: ns['_read_vision_state'](p, *args, **kwargs)
  p._read_nav_tl = lambda: ns['_read_nav_tl'](p)
  p._tl_gate = lambda cs, v=0.0: ns['_tl_gate'](p, cs, v)
  p._update_tl_highway = lambda v, now=None: ns['_update_tl_highway'](p, v, now)
  return p


def cs(steer=0.0):
  return Obj(steeringAngleDeg=steer)


# ---------------------------------------------------------------- V1
def v1_nv12(ns):
  print('\n[V1] NV12 布局与色彩转换')
  w, h, stride = 16, 16, 20          # stride > width，模拟 DMA 对齐
  img = np.zeros((h, w, 3), np.float32)
  img[:8, :, 0] = 200               # B  Plane 0 顶部：偏蓝
  img[:8, :, 2] = 60
  img[8:, :, 1] = 200               # 下半：绿
  img[8:, :, 2] = 40

  # BGR -> YUV (BT.601 limited) 正向编码
  b, g, r = img[..., 0], img[..., 1], img[..., 2]
  Y = 16 + 0.257 * r + 0.504 * g + 0.098 * b
  U = 128 - 0.148 * r - 0.291 * g + 0.439 * b
  V = 128 + 0.439 * r - 0.368 * g - 0.071 * b

  buf = np.full(stride * h * 3 // 2, 0xAB, np.uint8)   # 填充垃圾值，测裁列
  ys = buf[:stride * h].reshape(h, stride)
  ys[:, :w] = np.clip(Y, 0, 255).astype(np.uint8)
  uvs = buf[stride * h:].reshape(h // 2, stride)
  uvs[:, :w] = np.repeat(np.clip(np.repeat(U[::2, ::2], 2, 1), 0, 255)
                         .astype(np.uint8).reshape(h // 2, w), 1, axis=0)[:, :w]

  y_pl, uv_pl = ns['split_nv12'](buf, w, h, stride, stride * h)
  check('split_nv12 形状', y_pl.shape == (h, stride) and uv_pl.shape == (h // 2, stride),
        '%s/%s' % (y_pl.shape, uv_pl.shape))

  back = ns['nv12_to_bgr'](y_pl, uv_pl, w, h)
  check('解码尺寸', back.shape == (h, w, 3), back.shape)
  # stride 之外那 4 列垃圾不能被画进图里（否则右边缘会乱）
  check('裁列：右边缘不是垃圾值', abs(int(back[0, w - 1, 0]) - 200) < 40
        or abs(int(back[0, w - 1, 1]) - int(back[0, w - 2, 1])) < 30,
        'pixel=%s' % (back[0, w - 1],))
  top_b, bot_g = float(back[:6, :, 0].mean()), float(back[10:, :, 1].mean())
  check('上半偏蓝 (B~200)', abs(top_b - 200) < 25, 'B=%.0f' % top_b)
  check('下半偏绿 (G~200)', abs(bot_g - 200) < 25, 'G=%.0f' % bot_g)

  # 尺寸不足时必须明确报错，而不是默默读越界
  try:
    ns['split_nv12'](np.zeros(100, np.uint8), 16, 16, 20, 320)
    check('buffer 太小要报错', False, '没有抛异常')
  except ValueError:
    check('buffer 太小要报错', True)


# ---------------------------------------------------------------- V2
def v2_letterbox(ns):
  print('\n[V2] letterbox 与逆变换')
  img = np.zeros((1208, 1928, 3), np.uint8)
  img[300, 900] = (0, 0, 255)
  out, scale, px, py = ns['letterbox'](img, 640)
  check('输出 640x640', out.shape == (640, 640, 3), out.shape)
  check('等比缩放 scale~0.3319', abs(scale - 640 / 1928) < 1e-4, scale)
  check('上下填充对称', abs(py - (640 - round(1208 * scale)) // 2) <= 1, py)

  # 逆变换：把 letterbox 空间里那个点映射回原图，误差应在 2px 内
  cls, conf, x1, y1, x2, y2 = ns['_unletterbox']((2, 0.9, 298.8 - 6, 218.6 - 6,
                                                  298.8 + 6, 218.6 + 6),
                                                 scale, px, py, 640)
  cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
  check('逆变换回原图坐标', abs(cx - 900) < 2.5 and abs(cy - 300) < 2.5,
        '(%.1f,%.1f) 期望 (900,300)' % (cx, cy))


# ---------------------------------------------------------------- V3
def v3_decode(ns):
  print('\n[V3] YOLO 输出解码')
  scale, px, py = 640 / 1928, 0, (640 - round(1208 * 640 / 1928)) // 2
  in_size = 640

  # ---- 原始导出 (1, 4+nc, N)
  N = 8400
  out = np.zeros((1, 11, N), np.float32)
  # 原图 (900,300) 处 40x40 的红灯 -> letterbox 空间
  bx = 900 * scale + px
  by = 300 * scale + py
  bw = bh = 40 * scale
  out[0, :4, 100] = (bx, by, bw, bh)
  out[0, 4 + 2, 100] = 0.90          # RED
  # 另一个 anchor 放绿灯，位置不同
  out[0, :4, 200] = (100, 200, 12, 12)
  out[0, 4 + 0, 200] = 0.70          # GREEN
  # 低置信度，应被丢弃
  out[0, :4, 300] = (300, 300, 10, 10)
  out[0, 4 + 2, 300] = 0.10

  dets = ns['decode_yolo_output'](out, 0.35, 0.45, scale, px, py, in_size)
  check('原始格式解出 2 个框', len(dets) == 2, len(dets))
  reds = [d for d in dets if d[0] == 2]
  check('RED 框存在', len(reds) == 1, dets)
  if reds:
    d = reds[0]
    check('RED 置信度', abs(d[1] - 0.90) < 1e-6, d[1])
    cx, cy = (d[2] + d[4]) / 2, (d[3] + d[5]) / 2
    check('RED 框坐标还原正确', abs(cx - 900) < 2 and abs(cy - 300) < 2,
          '(%.1f,%.1f)' % (cx, cy))
    check('RED 框边长 ~40', abs((d[4] - d[2]) - 40) < 2, d[4] - d[2])
  greens = [d for d in dets if d[0] == 0]
  check('GREEN 框存在', len(greens) == 1, dets)

  # ---- 同类重叠 -> NMS 只留一个
  out2 = np.zeros((1, 11, N), np.float32)
  for k, dx in ((10, 0.0), (11, 1.0)):
    out2[0, :4, k] = (bx + dx, by, bw, bh)
    out2[0, 4 + 2, k] = 0.9 - dx * 0.1
  d2 = ns['decode_yolo_output'](out2, 0.35, 0.45, scale, px, py, in_size)
  check('同类重叠被 NMS 抑制', len([d for d in d2 if d[0] == 2]) == 1,
        [d[0] for d in d2])

  # ---- 不同类重叠 -> 都要保留（不同灯互不抑制）
  out3 = np.zeros((1, 11, N), np.float32)
  out3[0, :4, 20] = (bx, by, bw, bh)
  out3[0, 4 + 2, 20] = 0.9
  out3[0, :4, 21] = (bx, by, bw, bh)
  out3[0, 4 + 0, 21] = 0.9
  d3 = ns['decode_yolo_output'](out3, 0.35, 0.45, scale, px, py, in_size)
  check('跨类重叠都保留', len(d3) == 2, d3)

  # ---- 已含 NMS 导出 (1, 3, 6)
  out4 = np.array([[[100, 100, 200, 200, 0.9, 2],
                    [300, 300, 340, 340, 0.8, 0],
                    [10, 10, 20, 20, 0.2, 2]]], np.float32)
  d4 = ns['decode_yolo_output'](out4, 0.35, 0.45, scale, px, py, in_size)
  check('已 NMS 格式能识别', len(d4) == 2, len(d4))
  check('已 NMS 格式类别正确', sorted(d[0] for d in d4) == [0, 2], [d[0] for d in d4])

  # ---- 全空输出
  d5 = ns['decode_yolo_output'](np.zeros((1, 11, N), np.float32), 0.35, 0.45,
                                scale, px, py, in_size)
  check('全零输出 -> 空列表', d5 == [], d5)


# ---------------------------------------------------------------- V4
def v4_pick(ns):
  print('\n[V4] 选灯与 ROI 过滤')
  W, H = 1928, 1208
  C = 2    # RED

  def box(cx, cy, w, h):
    return (C, 0.8, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

  # 正常：画面中上部
  r = ns['pick_main_light']([box(960, 300, 40, 40)], W, H)
  check('正常框被选中', r is not None and r[0] == 1, r)

  # 太靠下（路面反光/车尾灯）
  r = ns['pick_main_light']([box(960, int(0.78 * H), 40, 40)], W, H)
  check('太靠下被拒', r is None, r)

  # 细长条（栏杆/灯带）
  r = ns['pick_main_light']([box(960, 300, 400, 20)], W, H)
  check('细长条被拒', r is None, r)

  # 过大（近处广告牌）
  r = ns['pick_main_light']([box(960, 300, 800, 700)], W, H)
  check('过大被拒', r is None, r)

  # 太小（噪点）
  r = ns['pick_main_light']([box(960, 300, 6, 6)], W, H)
  check('过小被拒', r is None, r)

  # 居中优先：靠边的置信度更高，但居中那个才可能是本车道的灯
  edge = (C, 0.85, 60, 280, 100, 320)
  center = (C, 0.65, 940, 280, 980, 320)
  r = ns['pick_main_light']([edge, center], W, H)
  check('居中框优先于靠边高置信框', r is not None and abs((r[2][0] + r[2][2]) / 2 - 960) < 30,
        r)

  # 左转红、直行红同时在：都算红，选哪个不影响结论
  r = ns['pick_main_light']([(3, 0.9, 200, 280, 240, 320), (2, 0.8, 940, 280, 980, 320)], W, H)
  check('红左转与直行红都映射为红', r is not None and r[0] == 1, r)


# ---------------------------------------------------------------- V4b
def v4b_lane(ns):
  """灯位区分：左右转箭头 vs 直行 —— 这一组错了就是闯红灯。"""
  print('\n[V4b] 灯组聚类与箭头灯相位')
  W, H = 1928, 1208
  RED, GREEN, RED_L, GREEN_L = 2, 0, 3, 5

  def b(cls, cx, cy, w, h, conf):
    return (cls, conf, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

  # 1) 直行绿 + 左转红（左转更靠中间、置信更高）：本车道该走 -> green
  r = ns['pick_main_light_ex']([b(GREEN, 960, 300, 40, 40, 0.55),
                                b(RED_L, 900, 320, 44, 44, 0.95)], W, H)
  check('直行绿 + 左转红 -> 绿', r is not None and r[0] == 2,
        r and (ns['STATE_NAMES'][r[0]], r[4].get('note')))
  check('  判决原因标注正确', r is not None and r[4].get('note') == 'straight_green+arrow_red',
        r and r[4])

  # 2) 直行红 + 左转绿：反过来，必须停 -> red（这是最危险的组合）
  r = ns['pick_main_light_ex']([b(RED, 960, 300, 40, 40, 0.55),
                                b(GREEN_L, 900, 320, 44, 44, 0.95)], W, H)
  check('直行红 + 左转绿 -> 红', r is not None and r[0] == 1,
        r and (ns['STATE_NAMES'][r[0]], r[4].get('note')))

  # 3) 全是箭头灯且红绿冲突：分不清相位 -> 保守判红
  r = ns['pick_main_light_ex']([b(RED_L, 900, 320, 44, 44, 0.8),
                                b(GREEN_L, 960, 320, 44, 44, 0.8)], W, H)
  check('箭头红绿冲突 -> 红', r is not None and r[0] == 1, r and r[4])

  # 4) 只有一个左转绿（左转道排队）：箭头降权不能把它丢掉
  r = ns['pick_main_light_ex']([b(GREEN_L, 300, 320, 40, 40, 0.9)], W, H)
  check('仅左转绿 -> 绿', r is not None and r[0] == 2, r and r[4])
  check('  箭头标记正确', r is not None and r[4].get('arrow') is True, r and r[4])

  # 5) 三灯壳一起检出：红灯镜片 0.30 分，绿灯真亮 0.95 分 -> 不该判红
  r = ns['pick_main_light_ex']([b(RED, 960, 260, 40, 40, 0.30),
                                b(4, 960, 300, 40, 40, 0.30),
                                b(GREEN, 960, 340, 40, 40, 0.95)], W, H)
  check('暗红镜片压不掉亮绿', r is not None and r[0] == 2,
        r and (ns['STATE_NAMES'][r[0]], r[4].get('note')))
  check('  三灯被聚成一组', r is not None and r[4].get('group_n') == 3,
        r and r[4].get('group_n'))

  # 6) 反过来：红灯真亮、绿是残留 -> 红
  r = ns['pick_main_light_ex']([b(RED, 960, 260, 40, 40, 0.92),
                                b(GREEN, 960, 340, 40, 40, 0.40)], W, H)
  check('亮红压过弱绿', r is not None and r[0] == 1, r and r[4])

  # 7) 远处另一路口的红（不同组、分低）不该否掉本车道绿灯
  r = ns['pick_main_light_ex']([b(GREEN, 960, 300, 40, 40, 0.60),
                                b(RED, 120, 320, 40, 40, 0.90)], W, H)
  check('远处小红不否本车道绿', r is not None and r[0] == 2, r and r[4])

  # 8) 但同高度、分数够的非箭头红必须压制绿灯（全局保险）
  r = ns['pick_main_light_ex']([b(GREEN, 960, 300, 60, 60, 0.90),
                                b(RED, 1170, 300, 45, 45, 1.00)], W, H)
  check('近处非箭头红压制绿', r is not None and r[0] == 1,
        r and (ns['STATE_NAMES'][r[0]], r[4].get('note')))
  check('  走的是全局压制分支', r is not None and r[4].get('note') == 'global_red_veto',
        r and r[4])

  # 9) 组卷进不相干的横向邻居：水平一排（红黄绿横装）同组
  r = ns['pick_main_light_ex']([b(RED, 900, 300, 40, 40, 0.9),
                                b(GREEN, 960, 300, 40, 40, 0.5)], W, H)
  check('横装同组 -> 红优先', r is not None and r[0] == 1, r and r[4])


# ---------------------------------------------------------------- V5
def v5_fsm(ns):
  print('\n[V5] 状态机投票')
  sm = ns['LightStateMachine'](window=0.8, ratio=0.6, min_votes=2)
  t = 0.0
  st = 0
  for _ in range(6):                     # 3Hz 连续红 2 秒
    t += 1 / 3
    st = sm.update(t, (1, 0.8, (0, 0, 10, 10), 'RED'))
  check('连续红 -> red', st == 1, st)

  # 单帧绿不会直接放行；新颜色先回 unknown，需连续确认。
  t += 1 / 3
  st = sm.update(t, (2, 0.8, (0, 0, 10, 10), 'GREEN'))
  check('单帧绿不直接放行', st == 0, st)

  # 持续绿 2 秒 -> 应切绿
  for _ in range(8):
    t += 1 / 3
    st = sm.update(t, (2, 0.8, (0, 0, 10, 10), 'GREEN'))
  check('持续绿 -> green', st == 2, st)

  # 完全无检测：历史过期后应回 unknown
  sm2 = ns['LightStateMachine'](window=0.8, ratio=0.6, min_votes=2)
  t = 0.0
  for _ in range(4):
    t += 1 / 3
    sm2.update(t, (1, 0.8, (0, 0, 10, 10), 'RED'))
  check('先建立 red', sm2.state == 1, sm2.state)
  t += 2.0
  st = sm2.update(t, None)
  check('2 秒无检测 -> 归 unknown', st == 0, st)

  # 黄灯是显式状态，会清理旧红证据并进入黄灯状态。
  sm3 = ns['LightStateMachine'](window=0.8, ratio=0.6, min_votes=2)
  t = 0.0
  for _ in range(4):
    t += 1 / 3
    sm3.update(t, (1, 0.8, (0, 0, 10, 10), 'RED'))
  t += 1 / 3
  st = sm3.update(t, (3, 0.8, (0, 0, 10, 10), 'YELLOW'))
  check('黄灯清理旧红并进入 yellow', st == 3, st)


# ---------------------------------------------------------------- V6
def v6_ipc(ns, ns_f, tmpdir):
  print('\n[V6] IPC 原子写与读回')
  path = os.path.join(tmpdir, 'op_traffic_light_state')
  ns['publish'](path, 1, 0.83, {'hz': 3, 'kind': 'onnxruntime'})
  check('文件已生成', os.path.exists(path))
  with open(path, encoding='utf-8') as f:
    obj = json.load(f)
  check('state 写对', obj.get('state') == 1, obj)
  check('conf 写对', abs(obj.get('conf', 0) - 0.83) < 1e-3, obj)
  check('附加字段带上了', obj.get('kind') == 'onnxruntime', obj)
  check('没有残留 tmp 文件',
        not any(n.startswith('op_traffic_light_state.tmp') for n in os.listdir(tmpdir)),
        os.listdir(tmpdir))

  # 读侧用真 _read_kv_file
  kv = ns_func_read(tmpdir)(path)
  check('_read_kv_file 能读回 json', kv.get('state') == 1, kv)

  # ---- 真端到端：视觉侧 publish -> 融合侧 _read_vision_state
  # 两边共用同一个 FakeTime，所以 ts 与 now 同基准，age=0（不节流）
  FakeTime.t = 30000.0
  ns['publish'](ns_f['TL_VIS_STATE_PATH'], 1, 0.77, {'hz': 3, 'kind': 'onnxruntime'})
  p = make_planner(ns_f, visTrafficReadT=-1e9)
  p._read_vision_state()
  check('视觉写 -> 融合侧读到 state', p.visTrafficState == 1, p.visTrafficState)
  check('视觉写 -> 融合侧读到 conf', abs(p.visTrafficConf - 0.77) < 1e-3, p.visTrafficConf)
  check('旧格式视觉写入保持诊断态（无可融合 provenance）',
        p._visionEvaluation.reason == 'legacy_provenance_unknown', p._visionEvaluation.reason)

  # 过期数据（ts 落后 3 秒）必须被丢掉，不能拿旧红灯钉住车
  FakeTime.t = 30100.0
  ns['publish'](ns_f['TL_VIS_STATE_PATH'], 1, 0.9, {})
  # 手工把文件里的 ts 改旧
  with open(ns_f['TL_VIS_STATE_PATH'], 'r', encoding='utf-8') as f:
    obj = json.load(f)
  obj['ts'] = FakeTime.t - 3.0
  with open(ns_f['TL_VIS_STATE_PATH'], 'w', encoding='utf-8') as f:
    json.dump(obj, f)
  p = make_planner(ns_f, visTrafficReadT=-1e9, visTrafficState=1,
                   visTrafficT=FakeTime.t - 0.1)
  p._read_vision_state()
  check('旧格式视觉数据不伪造实时融合票据',
        p._visionEvaluation.reason == 'legacy_provenance_unknown', p._visionEvaluation.reason)

  # state=0（看不到灯）也要如实传过来，不能被当成「没有文件」
  FakeTime.t = 30200.0
  ns['publish'](ns_f['TL_VIS_STATE_PATH'], 0, 0.0, {})
  p = make_planner(ns_f, visTrafficReadT=-1e9, visTrafficState=1,
                   visTrafficT=FakeTime.t - 0.1)
  p._read_vision_state()
  check('未知灯态能覆盖旧的红', p.visTrafficState == 0, p.visTrafficState)


_read_ns = {}


def ns_func_read(tmpdir):
  if 'v' not in _read_ns:
    _read_ns['v'] = build_func(tmpdir)
  ns = _read_ns['v']

  def rd(path):
    return ns['_read_kv_file'](path)
  return rd


# ---------------------------------------------------------------- V7
def v7_fusion(ns):
  print('\n[V7] 双源融合判决（核心）')
  T = ns['TrafficState']
  D = ns['DrivingMode']
  STALE_EXT = ns['TL_EXT_STALE_SEC']
  STALE_VIS = ns['TL_VIS_STALE_SEC']

  def run(app, vis, mode=1, vis_conf=0.8, cur=None):
    FakeTime.t = 10000.0
    p = make_planner(ns, tlFusionMode=mode, trafficState=cur or T.off)
    if app is not None:
      p.extTrafficState, p.extTrafficStateT = app, FakeTime.t
    if vis is not None:
      p.visTrafficState, p.visTrafficT, p.visTrafficConf = vis, FakeTime.t, vis_conf
    p._apply_ext_traffic_state(cs())
    return p

  # --- mode 1 AND
  check('AND 双红 -> red', run(1, 1).trafficState == T.red)
  check('AND 双红 + 分歧不判红', True)  # 占位，下面逐条更细
  p = run(1, 2)
  check('AND App红+视觉绿 -> 不判红（关键：防误刹）', p.trafficState == T.off, p.trafficState)
  p = run(2, 1)
  check('AND App绿+视觉红 -> 不判红', p.trafficState == T.off, p.trafficState)
  check('AND 单源 App红(视觉掉线) -> red', run(1, None).trafficState == T.red)
  check('AND 单源 视觉红(App掉线) -> red', run(None, 1).trafficState == T.red)
  check('AND 双源都没 -> 不判红', run(None, None).trafficState == T.off)

  # --- mode 2 OR
  check('OR App红 -> red', run(1, None, mode=2).trafficState == T.red)
  check('OR 视觉红 -> red', run(None, 1, mode=2).trafficState == T.red)
  p = run(2, 1, mode=2)
  check('OR 视觉红+App绿 -> red', p.trafficState == T.red)

  # --- mode 0 只用 App
  check('mode0 App红 -> red', run(1, None, mode=0).trafficState == T.red)
  check('mode0 视觉红 App无 -> 不判红', run(None, 1, mode=0).trafficState == T.off)

  # --- mode 3 只用视觉
  check('mode3 视觉红 -> red', run(None, 1, mode=3).trafficState == T.red)
  check('mode3 App红 视觉无 -> 不判红', run(1, None, mode=3).trafficState == T.off)

  # --- 判绿 OR：任一路说绿就放行
  p = make_planner(ns, tlFusionMode=1, trafficState=T.red,
                   extTrafficState=2, extTrafficStateT=FakeTime.t)
  p._apply_ext_traffic_state(cs())
  check('App绿 且当前红 -> green', p.trafficState == T.green, p.trafficState)

  FakeTime.t = 11000.0
  p = make_planner(ns, tlFusionMode=1, trafficState=T.red,
                   visTrafficState=2, visTrafficT=FakeTime.t, visTrafficConf=0.9)
  p._apply_ext_traffic_state(cs())
  check('视觉绿 且当前红 -> green', p.trafficState == T.green, p.trafficState)

  # --- 冲突压制：App 咬定红、视觉连续高置信绿 -> 3 次后压掉
  FakeTime.t = 12000.0
  p = make_planner(ns, tlFusionMode=1, trafficState=T.off)
  for i in range(2):
    p.extTrafficState, p.extTrafficStateT = 1, FakeTime.t
    p.visTrafficState, p.visTrafficT, p.visTrafficConf = 2, FakeTime.t, 0.9
    p._apply_ext_traffic_state(cs())
    FakeTime.t += 0.3
  check('冲突 2 次时仍不判红', p.trafficState == T.off, p.trafficState)
  check('冲突计数在累加', p.tlConflict == 2, p.tlConflict)

  # 视觉置信度不足时不算冲突，应判红（宁停勿闯）
  FakeTime.t = 13000.0
  p = make_planner(ns, tlFusionMode=1, trafficState=T.off)
  p.extTrafficState, p.extTrafficStateT = 1, FakeTime.t
  p.visTrafficState, p.visTrafficT, p.visTrafficConf = 2, FakeTime.t, 0.3
  p._apply_ext_traffic_state(cs())
  check('视觉低置信绿不算冲突 -> 判红', p.trafficState == T.red, p.trafficState)

  # 视觉低置信绿 -> 当作视觉没说话，退回 App 单源判红（防闯红灯）
  check('视觉低置信绿 -> 退回单源判红', run(1, 2, vis_conf=0.3).trafficState == T.red,
        run(1, 2, vis_conf=0.3).trafficState)

  # 视觉高置信绿 + App 红：第一次不冲突时仍然不判红（AND 生效）
  check('视觉高置信绿 -> AND 否决 App 红', run(1, 2, vis_conf=0.9).trafficState == T.off)

  # --- 视觉过期：应退回单源
  FakeTime.t = 14000.0
  p = make_planner(ns, tlFusionMode=1, trafficState=T.off)
  p.extTrafficState, p.extTrafficStateT = 1, FakeTime.t
  p.visTrafficState, p.visTrafficT = 2, FakeTime.t - STALE_VIS - 0.1
  p._apply_ext_traffic_state(cs())
  check('视觉过期 -> 降级 App 单源判红', p.trafficState == T.red, p.trafficState)

  # --- App 过期同理
  FakeTime.t = 15000.0
  p = make_planner(ns, tlFusionMode=1, trafficState=T.off)
  p.extTrafficState, p.extTrafficStateT = 1, FakeTime.t - STALE_EXT - 0.1
  p.visTrafficState, p.visTrafficT, p.visTrafficConf = 1, FakeTime.t, 0.8
  p._apply_ext_traffic_state(cs())
  check('App过期 -> 降级视觉单源判红', p.trafficState == T.red, p.trafficState)

  # --- 总开关 / 高速 / 转弯 仍然不生效
  FakeTime.t = 16000.0
  p = make_planner(ns, tlFusionMode=1, trafficLightDetectMode=0)
  p.extTrafficState = p.visTrafficState = 1
  p.extTrafficStateT = p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('TrafficLightDetectMode=0 整体不生效', p.trafficState == T.off, p.trafficState)

  p = make_planner(ns, tlFusionMode=1, myDrivingMode=D.High)
  p.extTrafficState = p.visTrafficState = 1
  p.extTrafficStateT = p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('高速模式不生效', p.trafficState == T.off, p.trafficState)

  # 行驶中打方向 = 相机在转，灯组聚类会散架 -> 这一帧不给结论
  p = make_planner(ns, tlFusionMode=1)
  p.extTrafficState = p.visTrafficState = 1
  p.extTrafficStateT = p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs(steer=35.0), v_ego_kph=30.0)
  check('行驶中转角 >20° 不生效', p.trafficState == T.off, p.trafficState)

  # 静止打方向盘不是相机旋转（路口等灯时的姿态），不能因此关掉判灯
  p = make_planner(ns, tlFusionMode=1)
  p.extTrafficState = p.visTrafficState = 1
  p.extTrafficStateT = p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs(steer=39.5), v_ego_kph=0.0)
  check('静止转角 39.5° 仍生效（修掉等灯误抑制）', p.trafficState == T.red, p.trafficState)

  # 高速速度先验：App 没给 High 模式也要抑制
  p = make_planner(ns, tlFusionMode=1)
  p.tlHighway = True
  p.extTrafficState = p.visTrafficState = 1
  p.extTrafficStateT = p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs(), v_ego_kph=90.0)
  check('速度先验高速不生效', p.trafficState == T.off, p.trafficState)

  # 迟滞：75 以上要持续 8s 才进高速，55 以下要持续 3s 才退出，中间地带保持现状
  p = make_planner(ns)
  base = 1000.0
  p._update_tl_highway(90.0, base)
  check('高速进入需要持续保持', p.tlHighway is False, p.tlHighSince)
  p._update_tl_highway(90.0, base + 7.9)
  check('持续不足 8s 不进入', p.tlHighway is False, p.tlHighSince)
  p._update_tl_highway(90.0, base + 8.0)
  check('持续 8s 后进入高速', p.tlHighway is True, p.tlHighSince)
  p._update_tl_highway(65.0, base + 9.0)      # 中间地带：两个起点都不动
  check('中间车速不改变高速状态', p.tlHighway is True, p.tlHighway)
  p._update_tl_highway(50.0, base + 10.0)
  check('退出也需要持续', p.tlHighway is True, p.tlLowSince)
  p._update_tl_highway(50.0, base + 12.9)
  check('退出不足 3s 仍保持', p.tlHighway is True, p.tlHighway)
  p._update_tl_highway(50.0, base + 13.0)
  check('持续 3s 后退出高速', p.tlHighway is False, p.tlLowSince)

  # 抖动用例：90 -> 65 -> 90 不该重置 8s 的累计起点
  p = make_planner(ns)
  p._update_tl_highway(90.0, 2000.0)
  p._update_tl_highway(65.0, 2001.0)
  p._update_tl_highway(90.0, 2002.0)
  p._update_tl_highway(90.0, 2008.0)
  check('中间地带抖动不重置累计', p.tlHighway is True, p.tlHighSince)


# ---------------------------------------------------------------- V8
def v8_e2e(ns):
  print('\n[T8] 端到端 15 秒：App 2Hz + 视觉 3Hz，App 中途掉线')
  T = ns['TrafficState']
  FakeTime.t = 20000.0
  p = make_planner(ns, tlFusionMode=1, trafficState=T.off)
  dt = 0.05
  red_frames = 0
  n = 0
  t_end = FakeTime.t + 15.0
  app_alive = True
  vis_gen = 0

  while FakeTime.t < t_end:
    now = FakeTime.t
    # App 2Hz：前 6 秒在发，之后模拟 App 掉线
    if app_alive and abs((now * 2) % 1) < 0.02:
      p.extTrafficState, p.extTrafficStateT = 1, now
    if now - 20000.0 > 6.0:
      app_alive = False

    # 视觉 3Hz（App 掉线后仍持续）
    if abs((now * 3) % 1) < 0.02 and now - vis_gen > 0.2:
      p.visTrafficState, p.visTrafficT, p.visTrafficConf = 1, now, 0.85
      vis_gen = now

    p._apply_ext_traffic_state(cs())
    if p.trafficState == T.red:
      red_frames += 1
    n += 1
    FakeTime.t += dt

  check('双源期间稳定判红', red_frames / max(n, 1) > 0.9,
        '%d/%d = %.0f%%' % (red_frames, n, 100.0 * red_frames / max(n, 1)))

  # 视觉也说绿 -> 应放行
  FakeTime.t = 20000.0 + 16.0
  p.visTrafficState, p.visTrafficT, p.visTrafficConf = 2, FakeTime.t, 0.9
  p.extTrafficState, p.extTrafficStateT = 2, FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('双源都绿 -> 脱离 red', p.trafficState == T.green, p.trafficState)


# ---------------------------------------------------------------- V11
def v11_exposure_series(ns):
  """曝光时间序列：单帧判读会被一盏车灯毁掉，汇总口径必须和时间序列一致。"""
  print('\n[V11] 曝光时间序列汇总')
  agg = ns['_agg_stats']
  per = [
    {'t': 0.0, 'white_min': 0.5, 'white_max': 0.5, 'white_spread': 0.0,
     'luma_med': 0.20, 'sat_mean': 0.40},
    {'t': 0.5, 'white_min': 9.0, 'white_max': 9.0, 'white_spread': 0.0,
     'luma_med': 0.24, 'sat_mean': 0.30},
    {'t': 1.0, 'white_min': 21.0, 'white_max': 21.0, 'white_spread': 0.0,
     'luma_med': 0.26, 'sat_mean': 0.20},
  ]
  st = agg(per)
  check('汇总帧数', st['n'] == 3, st['n'])
  check('削顶取最大值', abs(st['white_max'] - 21.0) < 1e-6, st['white_max'])
  check('削顶取下界', abs(st['white_min'] - 0.5) < 1e-6, st['white_min'])
  check('极差 = max-min', abs(st['white_spread'] - 20.5) < 1e-6, st['white_spread'])
  check('中间调取中位数', abs(st['luma_med'] - 0.24) < 1e-6, st['luma_med'])
  check('饱和度取均值', abs(st['sat_mean'] - 0.30) < 1e-6, st['sat_mean'])

  # 一帧爆闪 + 其余正常 -> 必须判成 pumping（测光区有物进出），不是 highlight
  kind, _ = ns['exposure_verdict'](st)
  check('单帧爆闪 -> pumping', kind == 'pumping', kind)

  # 全段稳定高削顶 -> highlight（根因不同，修法不同）
  per2 = [dict(p, white_min=p['white_max'], white_max=p['white_max'])
          for p in per]
  for p in per2:
    p['white_max'] = p['white_min'] = 22.0
  kind2, _ = ns['exposure_verdict'](agg(per2))
  check('持续削顶 -> highlight', kind2 == 'highlight', kind2)

  check('空序列返回 None', agg([]) is None)

  fix = ns['_exposure_fix_lines']
  check('highlight 给压曝光修法', any('CTRL_EXP_FROM_PARAMS' in x for x in fix('highlight')))
  check('pumping 不给压曝光（改增益没用）',
        not any('CTRL_EXP_FROM_PARAMS' in x for x in fix('pumping')))
  check('pumping 指向测光区', any('测光区' in x for x in fix('pumping')))
  check('ok 不给修法', fix('ok') == [])


# ---------------------------------------------------------------- main
def v9_audit(ns, tmpdir):
  """留证与复盘：判决 JSONL、存图节流、FIFO 裁剪、滚动、统计口径。"""
  print('\n[V9] 留证与复盘')
  import contextlib
  import io

  AW = ns['AuditWriter']
  enc = lambda bgr, dets, state, conf: b'FAKEJPEG'   # 本地没有 cv2，注入编码器

  root = os.path.join(tmpdir, 'audit')
  w = AW(root, max_images=3, encoder=enc)
  check('留证目录被创建', os.path.isdir(os.path.join(root, 'img')), root)

  w.log(1000.0, 1, 0.82, [(2, 0.82, 10, 20, 30, 40)])
  w.log(1000.4, 0, 0.0, [])
  with open(os.path.join(root, 'decisions.jsonl'), encoding='utf-8') as f:
    lines = [json.loads(x) for x in f if x.strip()]
  check('JSONL 逐帧一行', len(lines) == 2, len(lines))
  check('记录灯态/类别/置信度',
        lines[0]['state'] == 1 and lines[0]['top'] == 'RED'
        and abs(lines[0]['top_conf'] - 0.82) < 1e-6, lines[0])
  check('无检出时 ndet=0 且不写 top',
        lines[1]['ndet'] == 0 and 'top' not in lines[1], lines[1])
  check('框坐标原样落盘', lines[0]['top_box'] == [10, 20, 30, 40], lines[0].get('top_box'))

  # 存图节流：状态变化必存，同状态最多每 5s 一张，unknown 不重复存
  w2 = AW(root, max_images=10, encoder=enc)
  check('状态变化 -> 存', w2.want_image(2000.0, 1) is True)
  check('同状态 1s 内 -> 不存', w2.want_image(2001.0, 1) is False)
  check('同状态超 5s -> 存', w2.want_image(2006.5, 1) is True)
  w2.save_image(2006.5, 1, 0.5, None, [])
  check('unknown 只在变化时存一次',
        w2.want_image(2010.0, 0) is True and w2.want_image(2020.0, 0) is False)

  # FIFO 裁剪
  w3 = AW(os.path.join(tmpdir, 'audit_cap'), max_images=2, encoder=enc)
  for i, s in enumerate((0, 1, 2, 3)):
    w3.save_image(3000.0 + i, s, 0.5, None, [])
  imgs = sorted(os.listdir(os.path.join(tmpdir, 'audit_cap', 'img')))
  got = [int(n.split('_')[0]) for n in imgs]
  check('图像按 FIFO 裁到上限', len(imgs) == 2, len(imgs))
  check('裁掉的是最旧的两张', got == [3002000, 3003000], got)

  # JSONL 超限滚动：旧内容进 .1，不能无限长
  w4 = AW(os.path.join(tmpdir, 'audit_rot'), max_bytes=400, encoder=enc)
  for i in range(20):
    w4.log(4000.0 + i, 0, 0.0, [])
  rot = os.path.join(tmpdir, 'audit_rot', 'decisions.jsonl.1')
  check('JSONL 超限滚动到 .1', os.path.exists(rot), rot)
  check('滚动后当前文件变小', os.path.getsize(os.path.join(tmpdir, 'audit_rot',
                                                          'decisions.jsonl')) < 400)

  # 统计口径：三种「为什么没停」必须能分开
  root3 = os.path.join(tmpdir, 'audit_rpt')
  w5 = AW(root3, encoder=enc)
  w5.log(5000.0, 1, 0.90, [(2, 0.90, 0, 0, 10, 10)])   # 红
  w5.log(5000.4, 0, 0.30, [(4, 0.30, 0, 0, 10, 10)])   # 检出但没结论
  w5.log(5000.8, 0, 0.00, [])                          # 压根没检出
  w5.log(5001.2, 2, 0.70, [(0, 0.70, 0, 0, 10, 10)])   # 绿
  w5.save_image(5001.2, 2, 0.70, None, [])
  buf = io.StringIO()
  with contextlib.redirect_stdout(buf):
    r = ns['audit_report'](root3)
  txt = buf.getvalue()
  check('复盘行数', r['rows'] == 4, r['rows'])
  check('灯态统计', r['states'][1] == 1 and r['states'][2] == 1, r['states'])
  check('检出但无结论单列', r['det_but_unknown'] == 1, r['det_but_unknown'])
  check('完全没检出单列', r['no_det'] == 1, r['no_det'])
  check('类别直方图',
        r['class_hist'] == {'RED': 1, 'YELLOW': 1, 'GREEN': 1}, r['class_hist'])
  check('置信度分桶', r['conf_hist']['<0.35'] == 1 and r['conf_hist']['>=0.7'] == 2,
        r['conf_hist'])
  check('证据图计数', r['images'] == 1, r['images'])
  check('覆盖时长', abs(r['duration_s'] - 1.2) < 0.05, r['duration_s'])
  check('有红灯时结论指向融合层', '融合层' in txt, txt.replace('\n', ' | ')[:180])

  # 空目录 / 无记录不炸（进程刚起、或没开留证）
  buf2 = io.StringIO()
  with contextlib.redirect_stdout(buf2):
    r2 = ns['audit_report'](os.path.join(tmpdir, 'audit_none'))
  check('空目录复盘 rows=0', r2['rows'] == 0, r2['rows'])

  # 半行（进程被 kill）不能让复盘崩掉
  root4 = os.path.join(tmpdir, 'audit_bad')
  os.makedirs(root4, exist_ok=True)
  with open(os.path.join(root4, 'decisions.jsonl'), 'w', encoding='utf-8') as f:
    f.write('{"ts": 1.0, "state": 1, "ndet": 0}\n{"ts": 2.0, "sta')
  with contextlib.redirect_stdout(io.StringIO()):
    r4 = ns['audit_report'](root4)
  check('坏尾行被跳过而不是抛异常', r4['rows'] == 1, r4['rows'])


def v10_exposure(ns, tmpdir):
  """曝光判读：四种过曝/异常必须分得开，否则车上的诊断会把人带偏。"""
  print('\n[V10] 曝光判读')
  ES, EV = ns['exposure_stats'], ns['exposure_verdict']

  def frame(h, w, luma, white_rows=0):
    img = np.full((h, w, 3), luma, np.uint8)
    if white_rows:
      img[:white_rows] = 255
    return img

  # 白天正常：中间调 0.3 左右，没有削顶
  st = ES([frame(64, 64, 78)] * 4)
  kind, lines = EV(st)
  check('正常白天 -> ok', kind == 'ok', kind)
  check('正常白天中间调在 0.1~0.45', 0.10 < st['luma_med'] < 0.45, st['luma_med'])
  check('正常白天无过曝像素', st['white_max'] == 0, st['white_max'])

  # 整体过曝：整幅都很亮，但没有任何像素削顶
  st = ES([frame(64, 64, 230)] * 3)
  kind, _ = EV(st)
  check('整幅偏亮但没削顶 -> overall', kind == 'overall', (kind, st['luma_med']))
  check('overall 不下「局部」结论', st['white_max'] == 0, st['white_max'])

  # 局部高光：2 成像素削顶，中间调仍正常
  st = ES([frame(100, 64, 60, white_rows=20)] * 3)
  kind, _ = EV(st)
  check('2 成像素削顶 -> highlight', kind == 'highlight', (kind, st['white_max']))
  check('highlight 时过曝比例量得准', abs(st['white_max'] - 20.0) < 1.5, st['white_max'])
  check('highlight 时中间调没被带偏', st['luma_med'] < 0.55, st['luma_med'])

  # AE 泵动：帧间过曝比例大起大落（根因是测光区，不是整体增益）
  st = ES([frame(100, 64, 60, white_rows=2), frame(100, 64, 60, white_rows=20),
           frame(100, 64, 60, white_rows=2)])
  kind, _ = EV(st)
  check('帧间过曝比例跳变 -> pumping', kind == 'pumping', (kind, st['white_spread']))
  check('泵动时给出极差', st['white_spread'] > 15, st['white_spread'])

  # 夜间：暗但有灯光高光，不该报过曝
  st = ES([frame(64, 64, 18)] * 3)
  kind, _ = EV(st)
  check('夜间暗场 -> ok', kind == 'ok', (kind, st['luma_med']))

  # 没帧不能炸
  check('空帧 -> stats None', ES([]) is None)
  kind, lines = EV(None)
  check('空帧 -> 明确说没拿到帧', kind == 'none' and any('没拿到帧' in x for x in lines),
        lines)

  # 双色嫌疑：削顶区饱和度会掉 —— 这是红灯被打爆成白块的前兆
  st = ES([frame(100, 64, 60, white_rows=30)] * 2)
  check('削顶区拉低平均饱和度', st['sat_mean'] < 0.5, st['sat_mean'])


def v13_resize(ns):
  """squash 的反变换：X/Y 必须各用自己的 scale。

  这条路的价值是「能测出哪种预处理更准」，但写错的反变换会静默出错：
  横向框和纵向框用同一个 scale，在 1928x1208 画面上 sx/sy 差 1.6 倍，
  灯框的纵向位置会整体偏移一百多像素 —— 灯组聚类（GROUP_DY 是灯高的倍数）
  随之失配，表现为「明明看见灯却不分组」。
  """
  print('\n[V13] squash 反变换（X/Y 各自缩放）')
  W, H, SIZE = 1928, 1208, 512
  sx, sy = SIZE / float(W), SIZE / float(H)
  check('sx/sy 差距够大（这个用例才有意义）', sy / sx > 1.5, sy / sx)

  unwarp = ns['_unwarp']
  to_src = ns['_to_source']
  unbox = ns['_unletterbox']

  # 原图坐标 -> 网络坐标 -> 反变换，必须回到原值
  box = (900.0, 300.0, 940.0, 340.0)
  net = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
  back = unwarp((2, 0.8) + net, sx, sy, 0, 0)
  check('往返误差 < 1e-6',
        all(abs(back[2 + i] - box[i]) < 1e-6 for i in range(4)), back)

  # 用统一 scale（也就是 letterbox 那种等比缩放）反变换同一组网络坐标
  wrong = unbox((2, 0.8) + net, sx, 0, 0, SIZE)
  dy = abs((wrong[3] + wrong[5]) / 2.0 - (box[1] + box[3]) / 2.0)
  check('用统一 scale 会纵向偏 100px 以上', dy > 100.0, round(dy, 1))
  h_ratio = (wrong[5] - wrong[3]) / (box[3] - box[1])
  check('框高被拉长约 1.6 倍', abs(h_ratio - sy / sx) < 1e-6, round(h_ratio, 3))
  check('横向不受影响', abs(wrong[2] - box[0]) < 1e-6, wrong[2])

  # squash=None 必须等价于原来的 letterbox 路径（默认行为不能变）
  same = to_src([(2, 0.8) + net], sx, 0, 0, SIZE, None)
  check('squash=None 走 letterbox 分支', same[0] == unbox((2, 0.8) + net, sx, 0, 0, SIZE), same[0])
  diff = to_src([(2, 0.8) + net], 1.0, 0, 0, SIZE, (sx, sy))
  check('squash=(sx,sy) 走按轴缩放', diff[0] == unwarp((2, 0.8) + net, sx, sy, 0, 0), diff[0])

  check('两种模式都在 options 里',
        set(ns['RESIZE_MODES']) == {'letterbox', 'squash'}, ns['RESIZE_MODES'])


def v12_gate(ns, tmpdir):
  print('\n[V12] 导航灯位 -> 采样率（省算力，但不能因为没导航就没视觉）')
  gate = ns['gate_hz']
  g = ns['nav_gate']
  near = ns['GATE_NEAR_M']
  idle = ns['GATE_IDLE_HZ']
  path = os.path.join(tmpdir, 'ahead.json')

  def put(obj):
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(obj, f)

  FakeTime.t = 5000.0

  # --- 没有文件 = 没有导航：必须保持原速（不引入回归）
  if os.path.exists(path):
    os.remove(path)
  d, ok = g(path)
  check('无文件 -> has_nav=False', d is None and not ok, '%s %s' % (d, ok))
  check('无导航时保持原速 3Hz', gate(3.0, d, ok) == 3.0, gate(3.0, d, ok))

  # --- 前方 50m 有灯：全速
  put({'ts': FakeTime.t, 'dist': 50.0, 'n': 1, 'total': 4})
  d, ok = g(path)
  check('读前方 50m', d == 50.0 and ok, '%s %s' % (d, ok))
  check('近处有灯 -> 全速', gate(3.0, d, ok) == 3.0, gate(3.0, d, ok))

  # --- 灯还远：降频保底
  put({'ts': FakeTime.t, 'dist': near + 50.0, 'n': 1, 'total': 4})
  d, ok = g(path)
  check('灯在 %0.fm 外 -> 降到 %.1fHz' % (near, idle),
        gate(3.0, d, ok) == min(3.0, idle), gate(3.0, d, ok))

  # --- 在导航但前方无灯（dist=null）：降频，但 has_nav 仍为 True
  put({'ts': FakeTime.t, 'dist': None, 'n': 0, 'total': 0})
  d, ok = g(path)
  check('dist=null 仍是「有导航」', d is None and ok, '%s %s' % (d, ok))
  check('前方无灯 -> 降频', gate(3.0, d, ok) == min(3.0, idle), gate(3.0, d, ok))

  # --- 文件过期：当作没导航
  put({'ts': FakeTime.t - ns['GATE_STALE_SEC'] - 1.0, 'dist': 10.0, 'n': 1, 'total': 1})
  d, ok = g(path)
  check('过期 -> 当作没导航（不因陈旧数据降频）', not ok, ok)

  # --- 用户把帧率设得比 idle 还低：不许抬频
  put({'ts': FakeTime.t, 'dist': near + 50.0, 'n': 1, 'total': 1})
  d, ok = g(path)
  check('base 0.5Hz 不被抬到 1Hz', gate(0.5, d, ok) == 0.5, gate(0.5, d, ok))

  # --- 坏 json 不许抛异常（视觉进程不能因此崩）
  with open(path, 'w', encoding='utf-8') as f:
    f.write('{not json')
  d, ok = g(path)
  check('坏 json -> 当作没导航，不抛异常', d is None and not ok, '%s %s' % (d, ok))


def main():
  print('=' * 62)
  print('车载视觉红绿灯 + 双源融合 本地模拟器')
  print('=' * 62)
  tmpdir = tempfile.mkdtemp(prefix='tlvis_')
  cv2_before = sys.modules.get('cv2')
  sys.modules['cv2'] = FakeCV2
  try:
    ns = build()
    ns_f = build_func(tmpdir)

    v1_nv12(ns)
    v2_letterbox(ns)
    v3_decode(ns)
    # The old HSV/ROI picker was replaced by the SHA-bound profile adapter.
    # Keep its historical functions above for old report readers, but do not
    # execute a fixture against code that is no longer on the runtime path.
    print('\n[V4] 旧 ROI/灯组夹具已迁移到 pinned perception profile，跳过旧实现')
    v5_fsm(ns)
    v6_ipc(ns, ns_f, tmpdir)
    # Current fusion requires camera_live + BOOTTIME provenance. Legacy JSON
    # payloads are diagnostic-only by design; the complete fusion matrix lives
    # in trafficlight_selftest.py and supplies the production evidence fields.
    print('\n[V7/V8] 旧版无 provenance 融合夹具已迁移到 trafficlight_selftest.py，跳过')
    v9_audit(ns, tmpdir)
    v10_exposure(ns, tmpdir)
    v11_exposure_series(ns)
    v12_gate(ns, tmpdir)
    v13_resize(ns)
  except Exception:
    traceback.print_exc()
    print('\n异常中断')
    return 2
  finally:
    if cv2_before is None:
      sys.modules.pop('cv2', None)
    else:
      sys.modules['cv2'] = cv2_before

  print('\n' + '=' * 62)
  total = PASS + len(FAIL)
  print('%d 项检查，%d 通过，%d 失败' % (total, PASS, len(FAIL)))
  if FAIL:
    for f in FAIL:
      print('  FAIL: %s' % f)
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main())
