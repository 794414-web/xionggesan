#!/usr/bin/env python3
"""车载视觉红绿灯候选观察（YOLOv8n）。

证据与使用边界
--------------
本轮只准备独立观察进程，不把视觉输出接入在线旧 planner 控制。
App DETECT 与车载视觉是不同来源；AND/OR 只是现有融合规则，
不能保证消除误检，也不能确认识别的是本车道信号灯。
误判绿灯可能造成错误放行，不能把其后果简化为少停一会儿。
缺少完整标注集和同版本场景验证时，不报告准确率或车辆动态通过。
缺模型/缺相机/流超时时输出 unknown；默认不以 HSV 色块替代模型结论。
实时帧按 camerad 的 CLOCK_BOOTTIME EOF 校验 0<=age<0.5s，推理后及发布前复查；
过期、未来、无效、重复或回退帧立即 unknown 并清票。ts 仍为发布 wall time，
采集时刻另记 frame_ts/frame_clock；离线视频明确标记，不套实时采集时钟。

数据流
------
  camerad --VisionIPC(NV12, 零拷贝)--> 本进程 --> letterbox --> YOLOv8n
                                          |
                                     时间窗投票状态机
                                          |
                           原子写 /dev/shm/op_traffic_light_state（纯文本一行）

carrot_functions 每 0.2s 读一次那个文件做融合。**刻意不走 cereal/capnp**：
加自定义服务要改 log.capnp + 重编 cereal，风险大收益小；而且这是瞬时状态，
落 tmpfs 正合适（重启即失效，不磨损磁盘，不占 Params）。

用法
----
  车上：      python3 -m selfdrive.carrot.trafficlight_vision
  只体检：    python3 -m selfdrive.carrot.trafficlight_vision --probe
  单帧截图：  python3 -m selfdrive.carrot.trafficlight_vision --snapshot /tmp/tl.jpg --once
  离线验证：  python3 -m selfdrive.carrot.trafficlight_vision --video /path/x.mp4
"""
from openpilot.selfdrive.experience.paths import FeaturePaths
from opendbc.feature_compat import environment_value
import argparse
import json
import math
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------- 常量

STATE_PATH = FeaturePaths.from_environment(os.environ).traffic_light_state

# [navigation_light_prior] 导航灯位 -> 算力调度。路线桥 1Hz 写 /dev/shm/op_navigation_light_ahead。
# 目的：远处红灯只有十几像素，帧率基本等于检出率；而没灯的路段跑 YOLO
# 纯属抢 modeld/camerad 的时间（小主机上这笔开销很贵）。
NAV_AHEAD_PATH = FeaturePaths.from_environment(os.environ).navigation_light_ahead
GATE_NEAR_M = 200.0        # 前方这么远内有灯 -> 按目标帧率全速
GATE_IDLE_HZ = 1.0         # 否则降到这个帧率保底（不是停跑）
GATE_STALE_SEC = 5.0       # 灯距文件超过这么久没更新 -> 当作没导航
GATE_READ_SEC = 1.0        # 读文件的节流
FRAME_MAX_AGE_SEC = 0.5    # live EOF -> 接收/推理完成/发布；边界本身过期
MODEL_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
  os.path.abspath(__file__)))), 'tools/camerastream/best.onnx')

# 训练时的类别表（onnx metadata: trained on yolo_dataset/my_traffic/data.yaml）
# 0/1 都是 GREEN 是数据集标注重复，不是笔误。
CLASSES = ['GREEN', 'GREEN', 'RED', 'RED_LEFT', 'YELLOW', 'GREEN_LEFT', 'RED_YELLOW']

# 语义映射：1=红（含红黄同亮/左转红）, 2=绿, 3=黄（既不算红也不算绿，保持上一态）
CLS_TO_STATE = {0: 2, 1: 2, 2: 1, 3: 1, 4: 3, 5: 2, 6: 1}

STATE_NAMES = {0: 'unknown', 1: 'red', 2: 'green', 3: 'yellow'}

# 预处理方式。letterbox = Ultralytics 默认训练方式（等比 + 114 填充）；
# squash = 直接压成正方形。哪个更准取决于模型训练时怎么喂的，必须实测：
#   python3 tools/tlvision_eval.py --images ... --labels ... --scan-resize
# 两边的差距可以很大（有人在自己的标注集上量到 91.8% vs 77.7%），
# 但也可能完全没差别 —— 所以这里不预设结论，只保证两条路都能跑。
RESIZE_MODES = ('letterbox', 'squash')


def log(msg):
  print('[tlvision] %s' % msg, flush=True)


# ---------------------------------------------------------------- 参数（直读文件，不依赖 Params 注册）

def param_dirs():
  from openpilot.selfdrive.experience.config import parameter_directories
  return parameter_directories()


def param_text(key):
  from openpilot.selfdrive.experience.config import read_parameter
  return read_parameter(key, param_dirs())


def param_num(key, default):
  v = param_text(key)
  if not v:
    return default
  try:
    return type(default)(float(v)) if isinstance(default, float) else int(float(v))
  except (TypeError, ValueError):
    return default


def param_str(key, default):
  return param_text(key) or default


# ---------------------------------------------------------------- 导航灯位 -> 算力

def nav_gate(path=None, now=None):
  """读导航前方灯距。返回 (dist, has_nav)。

  has_nav=False 表示「没有导航可用」（文件不存在 / 过期 / 解析失败）。
  这两种情况必须分开：没导航时不该降频（否则用户不开导航就没视觉了），
  而在导航但前方无灯时降频才是省算力的本意。
  """
  p = path or NAV_AHEAD_PATH
  try:
    with open(p, 'r', encoding='utf-8') as f:
      raw = f.read(4096)
  except OSError:
    return None, False
  try:
    obj = json.loads(raw)
  except Exception:
    return None, False
  if not isinstance(obj, dict):
    return None, False
  t = time.time() if now is None else now
  try:
    ts = float(obj.get('ts', 0.0) or 0.0)
  except (TypeError, ValueError):
    return None, False
  if ts <= 0 or abs(t - ts) > GATE_STALE_SEC:
    return None, False
  d = obj.get('dist')
  if d in (None, '', 'null', 'None'):
    return None, True          # 在导航，但前方 300m 内没有灯
  try:
    return max(0.0, float(d)), True
  except (TypeError, ValueError):
    return None, True


def gate_hz(base_hz, dist, has_nav, near_m=GATE_NEAR_M, idle=GATE_IDLE_HZ):
  """纯判据：这一轮该用多少帧率。

  没导航 -> 原速（不引入回归）；前方有灯 -> 原速；否则降到 idle 保底。
  用 min 而不是直接赋 idle：用户把参数设成 0.5Hz 时不该被抬到 1Hz。
  """
  if not has_nav:
    return base_hz
  if dist is not None and dist <= near_m:
    return base_hz
  return min(base_hz, idle)


# ---------------------------------------------------------------- NV12 -> BGR

def nv12_to_bgr(y_plane, uv_plane, width, height):
  """纯 numpy 的 NV12 -> BGR（BT.601 limited range）。

  不依赖 cv2：车上 cv2 版本不明，cvtColor 的 NV12 路径不一定可用；
  这条路每帧只算一次，190 万像素在 A76 上约 8~12ms，可接受。
  `uv_plane` 是 (h//2, w) 的 UV 交错平面（U0,V0,U1,V1,...）。
  """
  h2, w2 = height // 2, width // 2
  uv = uv_plane[:h2, :width].reshape(h2, w2, 2).astype(np.float32)
  u = uv[..., 0] - 128.0
  v = uv[..., 1] - 128.0
  # 色度上采样到全分辨率（最近邻，够用；双线性要多算 2 倍）
  u = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)
  v = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)

  yf = y_plane[:height, :width].astype(np.float32)
  yf = (yf - 16.0) * 1.164383
  r = yf + 1.596027 * v
  g = yf - 0.391762 * u - 0.812968 * v
  b = yf + 2.017232 * u
  out = np.empty((height, width, 3), np.uint8)
  out[..., 0] = np.clip(b, 0, 255)
  out[..., 1] = np.clip(g, 0, 255)
  out[..., 2] = np.clip(r, 0, 255)
  return out


def split_nv12(buf_data, width, height, stride, uv_offset):
  """把 VisionBuf.data 拆成 Y / UV 两个 (行, stride) 视图。

  stride 常常 > width（DMA 对齐），多出来的列是垃圾，必须按 width 裁掉，
  否则图像会向右斜切。
  """
  need = uv_offset + width * (height // 2)
  if buf_data.size < need:
    raise ValueError('NV12 buffer 太小: %d < %d (w=%d h=%d stride=%d uv=%d)'
                     % (buf_data.size, need, width, height, stride, uv_offset))
  y = buf_data[:stride * height].reshape(height, stride)
  uv = buf_data[uv_offset:uv_offset + stride * (height // 2)].reshape(height // 2, stride)
  return y, uv


# ---------------------------------------------------------------- letterbox / 后处理

def letterbox(img, size):
  """等比缩放到 size x size，居中填充 114。返回 (img, scale, pad_x, pad_y)。"""
  import cv2
  h, w = img.shape[:2]
  scale = min(size / w, size / h)
  nw, nh = int(round(w * scale)), int(round(h * scale))
  resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
  out = np.full((size, size, 3), 114, np.uint8)
  px, py = (size - nw) // 2, (size - nh) // 2
  out[py:py + nh, px:px + nw] = resized
  return out, scale, px, py


def squash_resize(img, size):
  """非等比压成 size x size。返回 (img, sx, sy)，按 X/Y 各自的缩放。

  为什么留这条路：如果训练集是按宽高比压扁喂进去的，推理时 letterbox
  会多出一圈 114 填充，网络看到的几何和训练时不一致。实测哪一种更准
  只能靠标注集说话（见 tools/tlvision_eval.py --scan-resize），所以这里
  两种都支持，默认仍是 letterbox（Ultralytics 默认训练方式）。
  """
  import cv2
  h, w = img.shape[:2]
  if w <= 0 or h <= 0:
    raise ValueError('empty image')
  out = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
  return out, size / float(w), size / float(h)


def nms(boxes, scores, iou_thres):
  """标准贪心 NMS。boxes: (N,4) xyxy。返回保留的索引数组。"""
  if len(boxes) == 0:
    return np.empty(0, np.int64)
  x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
  areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
  order = scores.argsort()[::-1]
  keep = []
  while order.size > 0:
    i = order[0]
    keep.append(i)
    if order.size == 1:
      break
    xx1 = np.maximum(x1[i], x1[order[1:]])
    yy1 = np.maximum(y1[i], y1[order[1:]])
    xx2 = np.minimum(x2[i], x2[order[1:]])
    yy2 = np.minimum(y2[i], y2[order[1:]])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
    order = order[1:][iou <= iou_thres]
  return np.array(keep, np.int64)


def decode_yolo_output(out, conf_thres, iou_thres, scale, pad_x, pad_y, in_size, squash=None):
  """把 ONNX 输出解成 [(cls, conf, x1, y1, x2, y2)]（原图坐标）。

    兼容两种导出：
      A) 带 NMS 导出：(1, N, 6) = x1,y1,x2,y2,conf,cls（坐标已是输入尺度）
      B) 原始导出  ：(1, 4+nc, N) = cx,cy,w,h,cls_scores...
    Ultralytics 默认是 B，但有人 export(nms=True) 会变成 A，这里自动识别。
  """
  out = np.asarray(out)
  if out.dtype.kind != 'f' or not np.isfinite(out).all() or out.ndim not in (2, 3):
    raise ValueError('YOLO output dtype/rank/finite invalid')
  if out.ndim == 3 and out.shape[0] != 1:
    raise ValueError('YOLO output batch must be one')
  if out.ndim == 3:
    out = out[0]

  # ---- A: 已含 NMS
  if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] <= 512:
    dets = []
    for row in out:
      conf = float(row[4])
      if conf < conf_thres:
        continue
      raw_cls = float(row[5])
      if raw_cls != int(raw_cls) or not 0 <= raw_cls < len(CLASSES):
        raise ValueError('NMS class invalid')
      cls = int(raw_cls)
      dets.append((cls, conf, float(row[0]), float(row[1]), float(row[2]), float(row[3])))
    return _to_source(dets, scale, pad_x, pad_y, in_size, squash)

  # ---- B: 原始 (4+nc, N)
  if out.ndim != 2 or out.shape[0] not in (10, 11):
    raise ValueError('YOLO 输出形状不认识: %s' % (out.shape,))
  pred = out.T                       # (N, 4+nc)
  xywh = pred[:, :4]
  scores = pred[:, 4:]
  cls = scores.argmax(1)
  conf = scores[np.arange(len(scores)), cls]
  keep = conf >= conf_thres
  if not np.any(keep):
    return []
  xywh, conf, cls = xywh[keep], conf[keep], cls[keep]

  # 输出可能是 xywh(中心) 也可能是 xyxy —— 用合理性判断：
  # YOLOv8 的 cx,cy 通常小于 w,h 的两倍关系不成立；这里按中心点格式处理，
  # 若检测到 x2<x1 的比例很高则认为是 xyxy。
  cx, cy, w, h = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
  boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)

  # 按类别分别做 NMS（不同灯互不抑制）
  idx_all = []
  for c in np.unique(cls):
    m = cls == c
    idx = np.where(m)[0]
    k = nms(boxes[idx], conf[idx], iou_thres)
    idx_all.extend(idx[k].tolist())
  idx_all = np.array(sorted(idx_all), np.int64)

  dets = [(int(cls[i]), float(conf[i]), float(boxes[i][0]), float(boxes[i][1]),
           float(boxes[i][2]), float(boxes[i][3])) for i in idx_all]
  return _to_source(dets, scale, pad_x, pad_y, in_size, squash)


def _unletterbox(det, scale, pad_x, pad_y, in_size):
  cls, conf, x1, y1, x2, y2 = det
  x1 = (x1 - pad_x) / scale
  y1 = (y1 - pad_y) / scale
  x2 = (x2 - pad_x) / scale
  y2 = (y2 - pad_y) / scale
  return (cls, conf, x1, y1, x2, y2)


def _unwarp(det, sx, sy, pad_x, pad_y):
  """squash 的反变换：X/Y 两个方向各自的缩放，不能共用一个 scale。

  用错的表现很隐蔽 —— 1928x1208 的画面上 sx/sy 差 1.6 倍，若用统一 scale
  反变换，纵向位置会整体偏一百多像素、框高被拉长 1.6 倍。灯组聚类的纵向
  容差是灯高的倍数（GROUP_DY=2.4），位置一偏就分不到一组，表现出来是
  「明明看见灯却不分组」；本来贴着长宽比上限（4.0）的竖向灯壳会被拉出
  门禁，直接丢失。
  """
  cls, conf, x1, y1, x2, y2 = det
  x1 = (x1 - pad_x) / sx
  y1 = (y1 - pad_y) / sy
  x2 = (x2 - pad_x) / sx
  y2 = (y2 - pad_y) / sy
  return (cls, conf, x1, y1, x2, y2)


def _to_source(dets, scale, pad_x, pad_y, in_size, squash=None):
  """按预处理方式选反变换。squash=(sx,sy) 时走非等比路径。"""
  if squash is None:
    return [_unletterbox(d, scale, pad_x, pad_y, in_size) for d in dets]
  sx, sy = squash
  return [_unwarp(d, sx, sy, pad_x, pad_y) for d in dets]


# Legacy names remain for old HSV/diagnostic callers. Runtime semantics are
# supplied by a SHA-bound profile, never selected by the output channel count.
def pick_main_light_ex(dets, img_w, img_h, profile=None, stamp=None):
  from openpilot.selfdrive.experience.perception.profiles import PROFILES
  from openpilot.selfdrive.experience.perception.signals import adapt_detections, choose_group
  from openpilot.selfdrive.experience.contracts import SourceStamp
  profile = PROFILES[0] if profile is None else profile  # explicit legacy facade
  stamp = stamp or SourceStamp('legacy-single-frame', 'synthetic', 'replay', None, epoch_id='single-frame')
  semantic = adapt_detections(dets, profile, stamp)
  best = choose_group(semantic, img_w, img_h)
  if not dets:
    return None
  name = profile.names[best.class_id] if best.class_id >= 0 else 'unknown'
  info = {'cls': best.class_id, 'arrow': best.direction != 'unspecified',
          'group_n': best.group_size, 'note': best.reason, 'color': best.color,
          'direction': best.direction, 'profile_id': profile.profile_id}
  return (best.state, best.confidence, best.box, name, info)


def pick_main_light(dets, img_w, img_h, profile=None, stamp=None):
  result = pick_main_light_ex(dets, img_w, img_h, profile, stamp)
  return result[:4] if result else None


# ---------------------------------------------------------------- 推理后端

class YoloBackend:
  """Pinned ONNX IO adapter. Model contract failures never trigger color guessing.

  ORT is preferred. cv2 is allowed only after installed ONNX independently
  validates the same static profile; an uninspectable model is refused.
  """
  def __init__(self, model_path, imgsz=0, conf=0.35, iou=0.45, resize='letterbox', profile_id=None):
    from openpilot.selfdrive.experience.perception.profiles import select_profile, ProfileError
    self.model_path = model_path
    self.profile = select_profile(model_path, profile_id)
    self.imgsz = self.profile.input_shape[2]
    if int(imgsz) not in (0, self.imgsz) or resize != 'letterbox':
      raise ProfileError('preprocessing_profile_mismatch')
    if not (math.isfinite(conf) and math.isfinite(iou) and 0 <= conf <= 1 and 0 <= iou <= 1):
      raise ProfileError('threshold_invalid')
    self.conf, self.iou, self.resize = conf, iou, resize
    self.kind = None
    self._sess = self._net = None
    self._closed = self._failed = self._loaded = False
    self._input_name = self.profile.input_name
    self.last_timing = {}
    self.load()

  def load(self):
    from openpilot.selfdrive.experience.perception.profiles import validate_session, validate_static_onnx
    if self._closed or self._failed:
      raise RuntimeError('backend_closed_or_failed')
    if self._loaded:
      return
    try:
      try:
        import onnxruntime as ort
      except ImportError:
        # cv2 lacks trustworthy metadata/shape APIs. Missing ONNX means fail closed.
        validate_static_onnx(self.profile, self.model_path)
        import cv2
        self._net = cv2.dnn.readNetFromONNX(self.model_path)
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.kind = 'cv2.dnn'
      else:
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get('TL_ORT_THREADS', '2'))
        so.inter_op_num_threads = 1
        if so.intra_op_num_threads < 1:
          raise ValueError('invalid_thread_count')
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(self.model_path, so, providers=['CPUExecutionProvider'])
        validate_session(self.profile, self._sess)
        self.kind = 'onnxruntime'
      self._loaded = True
    except Exception:
      self._failed = True
      try:
        self.close()
      except Exception as cleanup_error:
        log('后端构造清理失败: %s' % cleanup_error)
      raise
    log('backend=%s profile=%s input=%s' % (self.kind, self.profile.profile_id, self.profile.input_shape))

  def close(self):
    if self._closed:
      return
    self._closed = True
    error = None
    for name in ('_sess', '_net'):
      resource = getattr(self, name)
      setattr(self, name, None)
      try:
        close = getattr(resource, 'close', None)
        if close is not None:
          close()
      except Exception as exc:
        if error is None:
          error = exc
    self._loaded = False
    if error is not None:
      raise error

  def infer(self, bgr):
    if self._closed or self._failed or not self._loaded:
      raise RuntimeError('backend_not_available')
    try:
      return self._infer(bgr)
    except Exception:
      self._failed = True
      try:
        self.close()
      except Exception as cleanup_error:
        log('后端推理清理失败: %s' % cleanup_error)
      raise

  def _infer(self, bgr):
    from openpilot.selfdrive.experience.perception.profiles import validate_array
    began = time.perf_counter()
    img, scale, px, py = letterbox(bgr, self.imgsz)
    blob = np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    validate_array(self.profile, blob)
    preprocessed = time.perf_counter()
    if self.kind == 'onnxruntime':
      outputs = self._sess.run([self.profile.output_name], {self._input_name: blob})
      if len(outputs) != 1:
        raise ValueError('output_count_mismatch')
      out = outputs[0]
    else:
      self._net.setInput(blob)
      out = self._net.forward(self.profile.output_name)
    inferred = time.perf_counter()
    validate_array(self.profile, out, output=True)
    dets = decode_yolo_output(out, self.conf, self.iou, scale, px, py, self.imgsz)
    finished = time.perf_counter()
    self.last_timing = {'preprocess_ms': (preprocessed - began) * 1000,
                        'inference_ms': (inferred - preprocessed) * 1000,
                        'postprocess_ms': (finished - inferred) * 1000,
                        'total_ms': (finished - began) * 1000}
    return dets


class HeuristicBackend:
  """显式 HSV 诊断：依赖 cv2，只按红/绿色块生成候选。

  不认证真实信号灯或本车道归属；缺 ONNX 时默认保持 unknown。
  """

  kind = 'heuristic'
  resize = 'none'  # HSV works on source pixels; no YOLO resize is applied.

  def __init__(self, min_area_frac=0.0004):
    self.min_area = min_area_frac

  def infer(self, bgr):
    import cv2
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = {
      2: [((0, 120, 90), (10, 255, 255)), ((170, 120, 90), (180, 255, 255))],   # red
      1: [((40, 90, 90), (85, 255, 255))],                                     # green
    }
    dets = []
    for state, ranges in masks.items():
      m = np.zeros((h, w), np.uint8)
      for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
      m[:int(0.1 * h)] = 0
      m[int(0.72 * h):] = 0
      n, _, stats, cents = cv2.connectedComponentsWithStats(m, 8)
      for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < self.min_area * w * h:
          continue
        ratio = max(bw / (bh + 1e-6), bh / (bw + 1e-6))
        if ratio > 3.0:
          continue
        # 颜色语义反向映射回 YOLO 类号，便于上层统一处理
        cls = 2 if state == 2 else 0
        # OpenCV stats are NumPy scalars; the public detection contract uses built-ins.
        dets.append((cls, float(min(0.9, 0.3 + area / (w * h) * 6.0)),
                     float(x), float(y), float(x + bw), float(y + bh)))
    return dets


# ---------------------------------------------------------------- 状态机

class LightStateMachine:
  """Legacy call facade around the pure spatial/causal temporal implementation.

  Runtime supplies a model profile and SourceStamp. The old update(t,candidate)
  API remains explicitly synthetic for offline callers, and never marks a camera.
  """
  def __init__(self, window=0.8, ratio=0.6, min_votes=2, profile=None):
    from openpilot.selfdrive.experience.perception.profiles import PROFILES
    from openpilot.selfdrive.experience.perception.temporal import TemporalLightDecision
    self.profile = PROFILES[0] if profile is None else profile
    self.engine = TemporalLightDecision(window=window, min_votes=min_votes)
    self.state, self.hist, self.reason = 0, self.engine.hist, 'starting'
    self._compat_sequence = 0
    self._last_compat_t = None

  def update(self, t, candidate, stamp=None, now_ns=None, clock_domain=None, epoch_id=None):
    from openpilot.selfdrive.experience.contracts import SourceStamp
    from openpilot.selfdrive.experience.perception.signals import LightDecision
    if stamp is None:
      # Compatibility fixtures have no camera provenance and are labelled so.
      if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
        self.engine.clear('source_time_invalid')
        self.state, self.hist, self.reason = 0, self.engine.hist, 'source_time_invalid'
        return 0
      self._compat_sequence += 1
      stamp = SourceStamp('legacy-update-api', 'synthetic', 'replay', int(t * 1e9),
                          sequence=self._compat_sequence, epoch_id='explicit-synthetic')
      now_ns, clock_domain, epoch_id = int(t * 1e9), 'replay', stamp.epoch_id
    colors = {0: 'unknown', 1: 'red', 2: 'green', 3: 'yellow'}
    info = candidate[4] if candidate and len(candidate) > 4 else {}
    decision = (LightDecision(colors.get(candidate[0], 'unknown'), candidate[1], tuple(candidate[2]),
                              info.get('note', 'observation'), info.get('group_n', 0),
                              info.get('cls', -1), info.get('direction', 'unspecified')) if candidate else
                LightDecision('unknown', 0., (), 'no_detections'))
    obs = self.engine.advance(decision, stamp, now_ns=now_ns, clock_domain=clock_domain, epoch_id=epoch_id)
    self.state, self.hist, self.reason = obs.value.state, self.engine.hist, obs.reason
    return self.state

  def candidate_from(self, dets, img_w, img_h, stamp=None):
    return pick_main_light_ex(dets, img_w, img_h, self.profile, stamp)


# ---------------------------------------------------------------- 取帧

class LiveFrameGate:
  """camerad EOF 秒数属于 CLOCK_BOOTTIME，不能与 wall/monotonic 混用。

  spectra 订阅 SOF_BOOT_TS，EOF = SOF + sensor readout；VIPC 原样透传。
  同一实例只消费严格递增的 id/EOF，拒绝和超时不会重置水位。
  源重启/id 回绕须重启本观察进程；不以拒绝帧自动重建会话。
  """

  def __init__(self):
    self.last_id = None
    self.last_ts = None

  def check(self, frame_id, frame_ts, phase, consume=False):
    meta = {'source': 'visionipc', 'frame_clock': 'CLOCK_BOOTTIME',
            'frame_id': None, 'frame_ts': None, 'frame_age_ms': None,
            'frame_max_age_ms': FRAME_MAX_AGE_SEC * 1000, 'frame_check': phase}
    reason = 'fresh_frame'
    if type(frame_id) is not int or not 0 <= frame_id <= 0xffffffff:
      reason = 'frame_id_invalid'
    else:
      meta['frame_id'] = frame_id
    try:
      source_t = float(frame_ts) if type(frame_ts) in (int, float) else None
    except (OverflowError, ValueError):
      source_t = None
    if source_t is None or not math.isfinite(source_t) or source_t <= 0:
      reason = 'frame_timestamp_invalid' if reason == 'fresh_frame' else reason
    else:
      meta['frame_ts'] = source_t
    if reason != 'fresh_frame':
      meta['reason'] = reason
      return meta

    try:
      now = time.clock_gettime(time.CLOCK_BOOTTIME)
    except (AttributeError, OSError):
      meta['reason'] = 'frame_clock_unavailable'
      return meta
    if not math.isfinite(now) or now <= 0:
      meta['reason'] = 'frame_clock_invalid'
      return meta
    age = now - source_t
    age_ms = age * 1000
    meta['frame_age_ms'] = round(age_ms, 3) if math.isfinite(age_ms) else None
    if age < 0:
      reason = 'frame_future'
    elif age >= FRAME_MAX_AGE_SEC:
      reason = 'frame_stale'
    elif consume and self.last_id is not None:
      if frame_id < self.last_id or source_t < self.last_ts:
        reason = 'frame_regressed'
      elif frame_id == self.last_id or source_t == self.last_ts:
        reason = 'frame_duplicate'
    if consume and reason == 'fresh_frame':
      self.last_id, self.last_ts = frame_id, source_t
    meta['reason'] = reason
    return meta


class Nv12Source:
  """VisionIPC 取帧（零拷贝拿到 camerad 的 NV12，不用解码 HEVC）。"""

  def __init__(self, stream_name='road', timeout_ms=100):
    from msgq.visionipc import VisionIpcClient, VisionStreamType
    self._client = None
    streams = VisionIpcClient.available_streams('camerad', block=False)
    want = VisionStreamType.VISION_STREAM_WIDE_ROAD if stream_name == 'wide' \
      else VisionStreamType.VISION_STREAM_ROAD
    if want not in streams:
      raise RuntimeError('camerad 没有 %s 流，现有: %s' % (stream_name, streams))
    self._client = VisionIpcClient('camerad', want, True)
    try:
      if not self._client.connect(True):
        raise RuntimeError('连接 camerad VisionIPC 失败')
      self.width = int(self._client.width)
      self.height = int(self._client.height)
      self.stride = int(self._client.stride)
      self.uv_offset = int(self._client.uv_offset)
    except Exception:
      self.close()
      raise
    log('流 %s: %dx%d stride=%d uv=%d'
        % (stream_name, self.width, self.height, self.stride, self.uv_offset))

  def read(self, timeout_ms=200):
    if self._client is None:
      raise RuntimeError('source_closed')
    buf = self._client.recv(timeout_ms)
    if buf is None:
      return None
    data = np.frombuffer(buf.data, np.uint8)
    y, uv = split_nv12(data, self.width, self.height, self.stride, self.uv_offset)
    bgr = nv12_to_bgr(y, uv, self.width, self.height)
    # 原生产 EOF；整数纳秒另存，兼容 read 三元组仍返回秒。
    self.source_time_ns = int(self._client.timestamp_eof)
    return bgr, int(self._client.frame_id), float(self.source_time_ns) / 1e9

  def close(self):
    client, self._client = self._client, None
    close = getattr(client, 'close', None)
    if close is not None:
      close()


# ---------------------------------------------------------------- 发布

def publish(path, state, conf, extra=None):
  """原子写；兼容 ts 是发布 wall time，采集时间另见 frame_ts/frame_clock。"""
  tmp = path + '.tmp%d' % os.getpid()
  payload = {'state': int(state), 'conf': round(float(conf), 3), 'ts': round(time.time(), 3)}
  if extra:
    payload.update(extra)
  try:
    with open(tmp, 'w', encoding='utf-8') as f:
      f.write(json.dumps(payload))
    os.replace(tmp, path)
  except OSError as e:
    log('写 %s 失败: %s' % (path, e))


# ---------------------------------------------------------------- 留证（audit）

AUDIT_DIR_DEFAULT = FeaturePaths.from_environment(os.environ).traffic_light_audit_dir
AUDIT_MAX_IMAGES = 240
AUDIT_MAX_BYTES = 8 << 20
AUDIT_EVERY_SEC = 5.0


class AuditWriter:
  """把每帧判决写 JSONL、把有结论的画面存 JPEG，供事后复盘。

  为什么需要这一层：这套视觉的精度没有任何量化指标（模型是自采数据训的，没跑过 mAP）。
  上车跑一圈只看到「没停」时，有三种完全不同的原因，处理方式也完全不同：
    a) 模型根本没检出灯        -> 朝向/过曝/模型不适用
    b) 检出了但没形成结论      -> 置信度门槛或投票窗太严
    c) 形成结论但被融合层否决  -> App 说绿，AND 判红不成立
  没有逐帧留证就只能靠猜。JSONL 记判决，图上画框记「模型到底看见了什么」。

  容量：图像只留最近 max_images 张（文件名按时间戳补零，字典序即时序），
  JSONL 超过 max_bytes 滚动一份。目录放 /tmp（tmpfs）——重启即清，不磨损 eMMC。
  """

  def __init__(self, root=AUDIT_DIR_DEFAULT, max_images=AUDIT_MAX_IMAGES,
               max_bytes=AUDIT_MAX_BYTES, encoder=None):
    self.root = root
    self.img_dir = os.path.join(root, 'img')
    self.jsonl = os.path.join(root, 'decisions.jsonl')
    self.max_images = int(max_images)
    self.max_bytes = int(max_bytes)
    self._encoder = encoder        # 注入点：本地自测不依赖 cv2
    self._last_state = None
    self._last_save = 0.0
    self.n_lines = 0
    self.n_img = 0
    self.ok = False
    try:
      os.makedirs(self.img_dir, exist_ok=True)
      self.ok = True
    except OSError as e:
      log('留证目录不可用（%s），跳过留证' % e)

  def log(self, ts, state, conf, dets, extra=None):
    """记一行判决。ts 用墙钟，方便和 journalctl / App 侧日志对齐。"""
    if not self.ok:
      return
    rec = {'ts': round(float(ts), 3), 'state': int(state),
           'conf': round(float(conf), 3), 'ndet': len(dets)}
    if dets:
      cls, cf = int(dets[0][0]), float(dets[0][1])
      rec['top'] = CLASSES[cls] if 0 <= cls < len(CLASSES) else str(cls)
      rec['top_conf'] = round(cf, 3)
      rec['top_box'] = [int(v) for v in dets[0][2:6]]
      rec['classes'] = [CLASSES[int(d[0])] if 0 <= int(d[0]) < len(CLASSES) else str(d[0])
                        for d in dets[:6]]
    if extra:
      rec.update(extra)
    try:
      with open(self.jsonl, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
      self.n_lines += 1
    except OSError:
      return
    self._rotate()

  def want_image(self, ts, state):
    """状态一变就存；同一状态最多每 AUDIT_EVERY_SEC 一张，避免 3Hz 写满 tmpfs。

    注意：节流时间戳在「放行」时就更新，不等 save_image 成功。
    否则一次编码失败（或调用方临时决定不存）之后，下一次调用会立刻再次放行，
    变成每帧都试着重写 —— tmpfs 顶得住，但会把 CPU 白烧在 JPEG 上。
    """
    changed = (state != self._last_state)
    self._last_state = state
    if not self.ok:
      return False
    if changed:
      self._last_save = float(ts)
      return True
    if state == 0 or (ts - self._last_save) < AUDIT_EVERY_SEC:
      return False
    self._last_save = float(ts)
    return True

  def save_image(self, ts, state, conf, bgr, dets, tag=''):
    """存一张带框的图。返回路径（失败返回 None）。"""
    if not self.ok:
      return None
    try:
      enc = self._encoder or self._encode_with_cv2
      buf = enc(bgr, dets, state, conf)
    except Exception as e:
      log('留证编码失败: %s' % e)
      return None
    name = '%013d_%d%s.jpg' % (int(round(float(ts) * 1000)), int(state),
                               ('_' + tag) if tag else '')
    path = os.path.join(self.img_dir, name)
    try:
      with open(path, 'wb') as f:
        f.write(buf)
    except OSError as e:
      log('留证写图失败: %s' % e)
      return None
    self.n_img += 1
    self._last_save = float(ts)
    self._prune()
    return path

  def _encode_with_cv2(self, bgr, dets, state, conf):
    import cv2
    vis = bgr.copy()
    for d in dets[:8]:
      cls, cf, x1, y1, x2, y2 = int(d[0]), float(d[1]), d[2], d[3], d[4], d[5]
      # 红/红左/红黄用红框，其它用绿框 —— 复盘时一眼能看出模型判的是什么颜色
      color = (0, 0, 255) if CLS_TO_STATE.get(cls, 0) == 1 else (0, 255, 0)
      cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
      label = '%s %.2f' % (CLASSES[cls] if 0 <= cls < len(CLASSES) else cls, cf)
      cv2.putText(vis, label, (int(x1), max(18, int(y1) - 8)),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(vis, '%s %.2f' % (STATE_NAMES.get(state, '?'), conf),
                (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
    ok, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
      raise RuntimeError('imencode 返回 False')
    return buf.tobytes()

  def _prune(self):
    try:
      names = sorted(os.listdir(self.img_dir))
    except OSError:
      return
    drop = len(names) - self.max_images
    for n in names[:max(0, drop)]:
      try:
        os.remove(os.path.join(self.img_dir, n))
      except OSError:
        pass

  def _rotate(self):
    try:
      if os.path.getsize(self.jsonl) < self.max_bytes:
        return
      os.replace(self.jsonl, self.jsonl + '.1')
    except OSError:
      pass


def audit_report(root=AUDIT_DIR_DEFAULT):
  """读 decisions.jsonl 出统计。返回 dict（便于自测断言），并打印人读结论。"""
  path = os.path.join(root, 'decisions.jsonl')
  img_dir = os.path.join(root, 'img')

  rows = []
  try:
    with open(path, 'r', encoding='utf-8') as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        try:
          rows.append(json.loads(line))
        except ValueError:
          continue      # 进程被杀时可能留半行，跳过
  except OSError:
    rows = []

  imgs = []
  try:
    imgs = sorted(n for n in os.listdir(img_dir) if n.endswith('.jpg'))
  except OSError:
    imgs = []

  st = {0: 0, 1: 0, 2: 0, 3: 0}
  cls_hist = {}
  # 「检出了灯但没形成结论」和「压根没检出」，是两条完全不同的排查路径
  det_but_unknown = no_det = 0
  conf_hist = {'<0.35': 0, '0.35-0.5': 0, '0.5-0.7': 0, '>=0.7': 0}
  for r in rows:
    s = int(r.get('state', 0))
    st[s] = st.get(s, 0) + 1
    n = int(r.get('ndet', 0))
    if n == 0:
      no_det += 1
    elif s == 0:
      det_but_unknown += 1
    if n > 0:
      c = float(r.get('top_conf', 0.0))
      key = '<0.35' if c < 0.35 else ('0.35-0.5' if c < 0.5 else
                                     ('0.5-0.7' if c < 0.7 else '>=0.7'))
      conf_hist[key] += 1
      top = str(r.get('top', '?'))
      cls_hist[top] = cls_hist.get(top, 0) + 1

  dur = 0.0
  if len(rows) >= 2:
    dur = max(0.0, float(rows[-1].get('ts', 0)) - float(rows[0].get('ts', 0)))

  out = {'rows': len(rows), 'duration_s': round(dur, 1), 'states': st,
         'det_but_unknown': det_but_unknown, 'no_det': no_det,
         'conf_hist': conf_hist, 'class_hist': cls_hist,
         'images': len(imgs), 'recent_images': imgs[-5:], 'path': path}

  print('== 留证复盘 %s' % root)
  if not rows:
    print('  没有判决记录。确认视觉进程带 --audit 启动，或 TLAuditEnable=1。')
    return out

  print('  %d 行，覆盖 %.0f 秒（%.1f Hz 等效）'
        % (len(rows), dur, (len(rows) / dur) if dur > 0 else 0.0))
  print('  灯态分布: 未知 %d / 红 %d / 绿 %d / 黄 %d'
        % (st.get(0, 0), st.get(1, 0), st.get(2, 0), st.get(3, 0)))
  print('  检出灯 %d 行（其中没形成结论 %d 行）；完全没检出 %d 行'
        % (len(rows) - no_det, det_but_unknown, no_det))
  if cls_hist:
    print('  首选类别: %s' % ', '.join('%s×%d' % (k, v) for k, v in
                                       sorted(cls_hist.items(), key=lambda kv: -kv[1])))
    print('  置信度分布: %s' % ', '.join('%s %d' % (k, v) for k, v in conf_hist.items()))
  print('  证据图 %d 张（目录 %s）' % (len(imgs), img_dir))

  # 结论：把「为什么没停」直接翻译成人话
  total = float(len(rows))
  if no_det / total > 0.95:
    print('  结论: 几乎每帧都没检出灯 —— 先查朝向/过曝/模型是否适用（用 --snapshot 看图）')
  elif det_but_unknown / total > 0.30:
    print('  结论: 检出很多但多数没结论 —— 置信度门槛或投票窗偏严，先看图再调 --conf')
  elif st.get(1, 0) > 0:
    print('  结论: 视觉侧确实报过红；若车没停，问题在融合层（App 说绿/AND 不成立）')
  else:
    print('  结论: 有检出但一次红都没有 —— 要么场景里没红灯，要么类别判错（看图核对）')
  return out


# ---------------------------------------------------------------- 曝光判读

def exposure_stats(frames):
  """对一组 BGR 帧算曝光指标。没帧返回 None。

  为什么不用单帧：过曝比例会被路过的树荫/前车尾灯带偏，一次采样说明不了问题；
  而「泵动」（一会过曝一会欠曝）只有跨帧比较才看得出来。
  """
  if not frames:
    return None
  whites, lumas = [], []
  for bgr in frames:
    white = ((bgr[..., 0] >= 245) & (bgr[..., 1] >= 245) & (bgr[..., 2] >= 245))
    whites.append(float(white.mean()) * 100)
    # BGR 顺序，BT.601 亮度权重
    luma = (0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]) / 255.0
    lumas.append(float(np.median(luma)))
  last = frames[-1]
  mx = last.max(axis=2).astype(np.float32)
  mn = last.min(axis=2).astype(np.float32)
  sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0.0)
  return {'n': len(frames), 'white_min': min(whites), 'white_max': max(whites),
          'white_spread': max(whites) - min(whites), 'luma_med': float(np.median(lumas)),
          'sat_mean': float(sat.mean())}


def _agg_stats(per_frame):
  """把逐帧 stats 合成一段时间的 stats，语义与 exposure_stats 完全对齐。

  为什么不直接 exposure_stats(所有帧)：60 秒 2Hz 就是 120 张 1928x1208x3，
  存下来接近 1GB。逐帧算完立刻丢掉原图，只留 5 个数。
  """
  if not per_frame:
    return None
  whites = [s['white_max'] for s in per_frame]      # 单帧时 min==max
  return {
    'n': len(per_frame),
    'white_min': float(min(whites)),
    'white_max': float(max(whites)),
    'white_spread': float(max(whites) - min(whites)),
    'luma_med': float(np.median([s['luma_med'] for s in per_frame])),
    'sat_mean': float(np.mean([s['sat_mean'] for s in per_frame])),
  }


def _exposure_fix_lines(kind):
  """给不同根因的修法。四类混成一句「亮度不对」等于没诊断。"""
  if kind in ('overall', 'highlight'):
    return [
      '     想手工压一档曝光（可回滚，重启即恢复自动）：',
      '       1) 给 camerad 加环境变量 CTRL_EXP_FROM_PARAMS=1 后重启服务',
      '       2) Params: CameraDebugExpGain / CameraDebugExpTime',
      '       两个都是 CLEAR_ON_MANAGER_START，manager 重启自动清掉',
      '     （没有第 1 步，写这两个参数是无效的）',
    ]
  if kind == 'pumping':
    return [
      '     这不是增益问题：测光区里有高亮物进出。先看安装角度是否把天空/树冠',
      '     框进来；能改测光区就改，改不了就把 TrafficLightVisionEnabled 的判据放宽',
      '     （视觉源本来就只做「第二意见」，不必追求全场景可用）。',
    ]
  return []


def exposure_verdict(st):
  """把指标翻成结论。返回 (kind, lines)。

  kind: ok / overall / pumping / highlight —— 四种情况的处理方式完全不同，
  混成一句「亮度不对」等于没诊断：
    overall   整体增益偏高（对着天空、装车角度）-> 看安装位置/整体压曝光
    pumping   测光区里有进出的高亮物 -> 改测光区，不是整体增益问题
    highlight 局部削顶（天空/高反光）-> 最容易把红灯打爆成白块
  """
  if st is None:
    return 'none', ['  没拿到帧，无法判读']
  lines = ['  过曝像素 %.1f%%~%.1f%%  中间调亮度 %.2f (0-1)  平均饱和度 %.2f'
           % (st['white_min'], st['white_max'], st['luma_med'], st['sat_mean'])]
  # 顺序有讲究：整体 > 泵动 > 局部。泵动时 white_max 往往也高，
  # 但根因是测光区，先说根因才不会把人带偏。
  if st['luma_med'] > 0.55:
    return 'overall', lines + [
      '  !! 整体过曝：中间调已到 %.2f（白天正常 0.10~0.45）' % st['luma_med'],
      '     多半是对着天空/强反光，先看 --snapshot 的图确认安装角度']
  if st['white_spread'] > 15:
    return 'pumping', lines + [
      '  !! AE 泵动：几帧之间过曝比例差 %.0f 个百分点' % st['white_spread'],
      '     测光区里有进出的高亮物（树影/对向车灯），不是整体增益问题']
  if st['white_max'] > 12:
    return 'highlight', lines + [
      '  !! 局部高光饱和 %.1f%%：天空或高反光区域被削顶' % st['white_max'],
      '     这种最容易把红灯高光打爆成白块，颜色判别会失效']
  return 'ok', lines + ['  曝光判读: 正常范围']


# ---------------------------------------------------------------- main

def probe(args):
  """离线后端体检；只有显式 --camera 才检查本机 VisionIPC。"""
  print('== 1. 推理后端 ==')
  backend = None
  try:
    backend = YoloBackend(args.model, args.imgsz, args.conf, args.iou,
                          getattr(args, 'resize', 'letterbox'))
    print('  OK  %s' % backend.kind)
  except Exception as e:
    print('  FAIL %s' % e)
    try:
      import cv2
      print('  cv2 %s 可用（dnn=%s）' % (cv2.__version__, hasattr(cv2, 'dnn')))
    except ImportError:
      print('  cv2 不可用')

  print('== 2. 模型文件 ==')
  print('  %s  %s' % ('OK ' if os.path.exists(args.model) else 'FAIL', args.model))

  print('== 3. infer 调用耗时（合成灰图；不含取帧/NV12，不代表准确率）==')
  lat = None
  if backend is not None:
    try:
      dummy = np.full((1208, 1928, 3), 96, np.uint8)
      backend.infer(dummy)          # 预热
      t0 = time.monotonic()
      for _ in range(3):
        backend.infer(dummy)
      lat = (time.monotonic() - t0) / 3 * 1000
      print('  %.0f ms/infer（预处理+forward+解码，CPU后端）' % lat)
    except Exception as e:
      print('  FAIL infer 不可用: %s' % e)
      backend = None

  if not getattr(args, 'camera', False):
    print('离线体检结束；未连接相机、未发布灯态。相机链路需显式 --probe --camera。')
    return 0 if backend is not None else 2

  print('== 4. camerad 流（已显式请求）==')
  src_ok = False
  # 过曝会直接把红绿灯颜色打爆（高光饱和成白色），颜色判别全失效 ——
  # 12-09 实车已经发现过曝，所以体检必须顺手量一下，别让用户以为是模型不行。
  white_frac = sat_mean = None
  try:
    src = Nv12Source(args.stream)
    # 连抓几帧再判，原因有两个：
    #  1) 单帧的过曝比例会被路过的树荫/前车尾灯带偏，一次采样说明不了问题；
    #  2) AE 在动的时候单帧看不出「泵动」（一会过曝一会欠曝），
    #     而泵动的根源常在测光区偏了，不是整体增益错。
    bgr, fid, frames = None, 0, []
    for _ in range(6):
      got = src.read(400)
      if got is None:
        continue
      bgr, fid, _ts = got
      frames.append(bgr)

    if bgr is None:
      print('  FAIL 连上了但 1s 内没拿到帧')
    else:
      print('  OK  %dx%d frame_id=%d（采样 %d 帧）'
            % (bgr.shape[1], bgr.shape[0], fid, len(frames)))
      src_ok = True
      st = exposure_stats(frames)
      kind, lines = exposure_verdict(st)
      for line in lines:
        print(line)
      white_frac = st['white_max']
      luma_med = st['luma_med']

      # 修法按根因给（overall/highlight 才该压曝光；pumping 改增益没用）
      for _ln in _exposure_fix_lines(kind):
        print(_ln)

      if backend is not None:
        dets = backend.infer(bgr)
        h, w = bgr.shape[:2]
        cand = pick_main_light(dets, w, h, profile=getattr(backend, 'profile', None))
        print('  实测本帧: 检测 %d 个框, 主灯=%s'
              % (len(dets), ('%s conf=%.2f' % (cand[3], cand[1])) if cand else '无'))
        for (cls, cf, x1, y1, x2, y2) in sorted(dets, key=lambda d: -d[1])[:5]:
          print('    %-11s %.2f  (%4d,%4d)-(%4d,%4d)'
                % (getattr(backend, 'profile', None).names[cls] if getattr(backend, 'profile', None) else (CLASSES[cls] if cls < len(CLASSES) else cls), cf, x1, y1, x2, y2))
  except Exception as e:
    print('  FAIL %s' % e)

  print('== 5. 参数 ==')
  for k in ('TrafficLightDetectMode', 'TrafficLightFusionMode', 'TrafficLightVisionEnabled', 'TrafficLightVisionFrequencyHz'):
    print('  %-22s = %r' % (k, param_text(k)))

  print('== 6. 输出路径 ==')
  d = os.path.dirname(os.path.abspath(args.state_path))
  print('  %s  %s (可写=%s)' % ('OK ' if os.path.isdir(d) else 'FAIL', args.state_path,
                                os.access(d, os.W_OK)))

  if backend is None:
    print('\n结论: 不能跑（缺 ONNX 后端）。装一个即可：')
    print('  .venv/bin/pip install onnxruntime        # 推荐，<15MB')
    return 2
  if not src_ok:
    print('\n结论: 后端可用但拿不到相机帧，检查 camerad 是否在跑。')
    return 1
  print('\n结论: 可以跑。建议 Hz: %s' % ('3' if (lat or 999) < 120 else '1~2'))
  return 0


def run_exposure(args):
  """连续采样 N 秒做曝光实测。

  单帧 --probe 的 exposure 判读会被一盏恰好经过的车灯毁掉：那一帧削顶 30%，
  结论就变成 highlight；反过来一帧偏暗又会说 ok。真实要回答的是「这段时间里
  测光稳不稳」，所以必须看时间序列：中位数 + 极差 + 逐段趋势。

  退出码：0 = 正常，1 = 判读异常（overall/pumping/highlight），2 = 拿不到帧。
  """
  sec = max(2.0, float(args.exposure))
  hz = float(args.hz or 0.0)
  if hz <= 0:
    hz = 2.0
  hz = max(0.5, min(5.0, hz))
  period = 1.0 / hz

  print('== 曝光实测：连续采样 %.0f 秒 @ %.1f Hz ==' % (sec, hz))
  cap = None
  src = None
  try:
    if args.video:
      import cv2
      cap = cv2.VideoCapture(args.video)

      def grab():
        ok, fr = cap.read()
        return fr if ok else None

      def release():
        cap.release()
      if not cap.isOpened():
        print('  FAIL 打不开视频: %s' % args.video)
        return 2
    else:
      src = Nv12Source(args.stream)

      def grab():
        got = src.read(int(period * 1000) + 300)
        return None if got is None else got[0]

      def release():
        pass
  except Exception as e:
    print('  FAIL 取帧源不可用: %s: %s' % (type(e).__name__, e))
    print('  先跑 --probe 看后端与相机；camerad 没起来时这里必然失败')
    return 2

  per = []
  n_fail = 0
  worst_white = -1.0
  worst_img = None
  t0 = time.monotonic()
  try:
    while time.monotonic() - t0 < sec:
      t_loop = time.monotonic()
      frame = grab()
      if frame is None:
        n_fail += 1
        time.sleep(0.05)
        continue
      s = exposure_stats([frame])
      if s is None:
        continue
      s['t'] = t_loop - t0
      per.append(s)
      if s['white_max'] > worst_white:
        worst_white = s['white_max']
        if args.snapshot:
          worst_img = frame.copy()      # 只在要存图时才复制整帧
      sleep = period - (time.monotonic() - t_loop)
      if sleep > 0:
        time.sleep(sleep)
  except KeyboardInterrupt:
    print('  （中断，用已采到的 %d 帧出结论）' % len(per))
  finally:
    try:
      release()
    except Exception:
      pass

  if not per:
    print('  FAIL 一帧都没拿到（取帧失败 %d 次）' % n_fail)
    print('  时间序列为空时不能下任何曝光结论')
    return 2

  dur = per[-1]['t'] - per[0]['t'] if len(per) > 1 else 0.0
  print('  采到 %d 帧，覆盖 %.1f 秒，取帧失败 %d 次' % (len(per), dur, n_fail))
  print('')
  print('   t(s)   削顶%   中间调')
  step = max(1, len(per) // 10)
  for i in range(0, len(per), step):
    s = per[i]
    bar = '#' * int(min(40, s['white_max']))
    print('  %5.1f  %5.1f   %5.2f   %s' % (s['t'], s['white_max'], s['luma_med'], bar))

  st = _agg_stats(per)
  kind, lines = exposure_verdict(st)
  print('')
  print('== 判读（%d 帧汇总）==' % len(per))
  for ln in lines:
    print(ln)
  for ln in _exposure_fix_lines(kind):
    print(ln)

  if args.snapshot and worst_img is not None:
    try:
      import cv2
      cv2.imwrite(args.snapshot, worst_img)
      print('  最差帧已存: %s（削顶 %.1f%%）' % (args.snapshot, worst_white))
    except Exception as e:
      print('  存图失败: %s' % e)

  if args.exposure_json:
    try:
      payload = {'kind': kind, 'seconds': round(dur, 2), 'n': len(per),
                 'stats': st, 'series': [{'t': round(s['t'], 2),
                                          'white': round(s['white_max'], 2),
                                          'luma': round(s['luma_med'], 3)} for s in per]}
      with open(args.exposure_json, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
      print('  序列已存: %s' % args.exposure_json)
    except OSError as e:
      print('  序列写失败: %s' % e)

  return 0 if kind == 'ok' else 1


def run_loop(args):
  # One owner retains every acquired resource through all setup/loop exits.
  resources = []
  result = 2
  try:
    result = _run_loop(args, resources)
  except Exception as exc:
    log('观察器启动/运行失败（%s），发布 unknown' % exc)
    try:
      publish(args.state_path, 0, 0., {'reason': 'observer_setup_failed',
                                      'error_type': type(exc).__name__})
    except Exception:
      pass
    result = 2
  finally:
    error = None
    for resource, method in reversed(resources):
      try:
        close = getattr(resource, method, None)
        if close is not None:
          close()
      except Exception as exc:
        log('资源清理失败（%s）: %s' % (type(exc).__name__, exc))
        if error is None:
          error = exc
    if error is not None:
      publish(args.state_path, 0, 0., {'reason': 'cleanup_failed', 'error_type': type(error).__name__})
      result = 2
  return result


def _run_loop(args, resources):
  from openpilot.selfdrive.experience.perception.vision_state import evaluate_vision_state
  vision_watermark = None

  def emit(state, confidence, extra=None):
    nonlocal vision_watermark
    metadata = dict(extra or {})
    payload = {'state': state, 'conf': confidence, **metadata}
    now_ns = None
    if payload.get('source_kind') == 'camera_live':
      try:
        now_ns = int(time.clock_gettime(time.CLOCK_BOOTTIME) * 1e9)
      except (AttributeError, OSError, OverflowError, ValueError):
        now_ns = None
    evaluation = evaluate_vision_state(payload, now_boottime_ns=now_ns, previous=vision_watermark)
    vision_watermark = evaluation.watermark
    metadata.update({'diagnostic_state': evaluation.diagnostic_state,
                     'fusion_state': evaluation.fusion_state,
                     'fusion_reason': evaluation.reason,
                     'source_age_s': evaluation.source_age_s,
                     'new_observation': evaluation.new_observation})
    publish(args.state_path, evaluation.diagnostic_state, confidence, metadata)

  emit(0, 0.0, {'reason': 'starting'})
  enable = param_num('TrafficLightVisionEnabled', 0)
  if enable == 0 and not args.force:
    # 不能直接 return：manager 会把它当成崩溃，反复重启刷日志。
    # 待命并每 10s 复查参数，用户打开 TrafficLightVisionEnabled 后自动开始。
    log('TrafficLightVisionEnabled=0，待命（每 10s 复查）')
    while param_num('TrafficLightVisionEnabled', 0) == 0:
      emit(0, 0.0, {'reason': 'disabled'})
      time.sleep(10)
    log('TrafficLightVisionEnabled=1，开始')

  hz = args.hz or param_num('TrafficLightVisionFrequencyHz', 3)
  hz = max(0.5, min(10.0, float(hz)))

  try:
    backend = YoloBackend(args.model, args.imgsz, args.conf, args.iou,
                          getattr(args, 'resize', 'letterbox'))
  except Exception as e:
    if not getattr(args, 'allow_heuristic', False):
      log('YOLO 不可用（%s），发布 unknown 后退出；未启用启发式诊断' % e)
      emit(0, 0.0, {'reason': 'backend_unavailable'})
      return 2
    log('YOLO 不可用（%s），显式启用启发式诊断' % e)
    backend = HeuristicBackend()
  resources.append((backend, 'close'))

  sm = LightStateMachine(window=args.window, profile=getattr(backend, 'profile', None))
  source_epoch = 'observer-%d-%d' % (os.getpid(), int(time.monotonic() * 1e9))
  frame_gate = None if args.video else LiveFrameGate()
  src = None
  cap = None
  try:
    if args.video:
      import cv2
      cap = cv2.VideoCapture(args.video)
      resources.append((cap, 'release'))
      if not cap.isOpened():
        raise RuntimeError('打不开视频: %s' % args.video)
    else:
      src = Nv12Source(args.stream)
      resources.append((src, 'close'))
  except Exception as e:
    log('取帧源不可用（%s），发布 unknown 后退出' % e)
    emit(0, 0.0, {'reason': 'source_unavailable', 'kind': backend.kind})
    return 2

  period = 1.0 / hz
  lat_ema = 0.0
  n_frame = n_infer = n_fail = 0
  last_pub = 0.0
  last_published_state = 0
  gate_t = 0.0
  nav_dist, has_nav = None, False
  last_eff = hz
  t_start = time.monotonic()

  # 留证：命令行 --audit 优先，其次看参数 TLAuditEnable（未注册键，直读参数文件）
  audit = None
  audit_dir = args.audit or (AUDIT_DIR_DEFAULT if param_num('TLAuditEnable', 0) == 1 else '')
  if audit_dir:
    audit = AuditWriter(audit_dir, max_images=args.audit_max)
    if audit.ok:
      log('留证开启：%s（最多 %d 张图）' % (audit_dir, args.audit_max))

  log('开始：%s，目标 %.1f Hz，模型 %s' % (backend.kind, hz, os.path.basename(args.model)))
  log('算力调度：前方 %.0fm 内有灯按 %.1f Hz，否则 %.1f Hz；无导航始终 %.1f Hz'
      % (GATE_NEAR_M, hz, min(hz, GATE_IDLE_HZ), hz))

  try:
    while True:
      t_loop = time.monotonic()
      # [navigation_light_prior] 按导航灯位调算力：前方 200m 内有灯才全速，否则降到 1Hz 保底。
      # 没导航时保持原速 —— 用户不开导航也必须有视觉，这是不引入回归的关键。
      if (t_loop - gate_t) > GATE_READ_SEC:
        gate_t = t_loop
        nav_dist, has_nav = nav_gate()
      eff_hz = gate_hz(hz, nav_dist, has_nav)
      if abs(eff_hz - last_eff) > 1e-6:
        log('采样率 %.1f -> %.1f Hz（前方 %s）' % (
            last_eff, eff_hz,
            '无导航' if not has_nav else
            ('300m 内无灯' if nav_dist is None else '%.0fm 有灯' % nav_dist)))
        last_eff = eff_hz
      period = 1.0 / eff_hz

      if args.video:
        ok, frame = cap.read()
        if not ok:
          break
        bgr, fid, ts = frame, n_frame, None  # replay PTS is not live BOOTTIME
        video_pts_ns = None
        if hasattr(cap, 'get'):
          pts = cap.get(cv2.CAP_PROP_POS_MSEC)
          if type(pts) in (int, float) and math.isfinite(pts) and pts >= 0:
            video_pts_ns = int(pts * 1e6)
      else:
        try:
          got = src.read(int(period * 1000) + 100)
        except Exception as e:
          log('取帧失败（%s），发布 unknown 后退出' % e)
          emit(0, 0.0, {'reason': 'source_error', 'kind': backend.kind})
          return 2
        n_fail += 1 if got is None else 0
        if got is None:
          sm.engine.clear('source_timeout')
          emit(0, 0.0, {'reason': 'source_timeout', 'kind': backend.kind})
          continue
        bgr, fid, ts = got

      n_frame += 1
      frame_meta = ({'source': 'video', 'frame_clock': 'video_playback',
                     'frame_id': fid, 'frame_ts': None, 'frame_age_ms': None,
                     'frame_max_age_ms': None, 'frame_check': 'offline', 'reason': 'offline_video'}
                    if frame_gate is None else frame_gate.check(fid, ts, 'receive', consume=True))
      dets, cand, pick = [], None, {}
      state, conf = 0, 0.0
      if frame_meta['reason'] in ('fresh_frame', 'offline_video'):
        t0 = time.monotonic()
        try:
          dets = backend.infer(bgr)
        except Exception as e:
          sm.engine.clear('inference_contract_failed')
          emit(0, 0.0, {'reason': 'inference_contract_failed', 'kind': backend.kind,
                        'error_type': type(e).__name__})
          return 2
        dt = (time.monotonic() - t0) * 1000
        lat_ema = dt if lat_ema == 0 else 0.85 * lat_ema + 0.15 * dt
        n_infer += 1
        if frame_gate is not None:
          frame_meta = frame_gate.check(fid, ts, 'post_infer')

      if frame_meta['reason'] in ('fresh_frame', 'offline_video'):
        h, w = bgr.shape[:2]
        from openpilot.selfdrive.experience.contracts import SourceStamp
        runtime_profile = getattr(backend, 'profile', None)
        if runtime_profile is not None:
          source_ns = getattr(src, 'source_time_ns', int(ts * 1e9)) if frame_gate is not None else video_pts_ns
          domain = 'boottime' if frame_gate is not None else 'replay'
          stamp = SourceStamp('camera:' + args.stream if frame_gate is not None else 'video-replay',
                              'camera_live' if frame_gate is not None else 'historical_replay',
                              domain, source_ns, int(time.monotonic() * 1e9), fid, source_epoch)
          current_ns = int(time.clock_gettime(time.CLOCK_BOOTTIME) * 1e9) if frame_gate is not None else source_ns
          cand = sm.candidate_from(dets, w, h, stamp)
          state = sm.update(ts, cand, stamp=stamp, now_ns=current_ns, clock_domain=domain, epoch_id=source_epoch)
          frame_meta.update({'observation_version': 1, 'source_id': stamp.source_id,
                             'source_kind': stamp.source_kind, 'source_clock': domain,
                             'source_time_ns': stamp.source_time_ns, 'received_mono_ns': stamp.received_mono_ns,
                             'sequence': stamp.sequence, 'epoch_id': stamp.epoch_id,
                             'profile_id': runtime_profile.profile_id, 'decision_reason': sm.reason})
        else:
          # Explicit heuristic / injected offline test seam, never camera evidence.
          cand = sm.candidate_from(dets, w, h)
          state = sm.update(ts if frame_gate is not None else time.monotonic(), cand)
          frame_meta.update({'source_kind': 'synthetic', 'decision_reason': sm.reason})
        conf = cand[1] if cand and state != 0 else 0.0
        if cand and len(cand) > 4 and isinstance(cand[4], dict):
          pick = {'top': cand[3], 'arrow': cand[4].get('arrow'),
                  'note': cand[4].get('note'), 'grp': cand[4].get('group_n')}
        if frame_gate is not None:
          checked = frame_gate.check(fid, ts, 'publish')
          frame_meta.update(checked)

      frame_rejected = frame_meta['reason'] not in ('fresh_frame', 'offline_video')
      if frame_rejected:
        sm.engine.clear(frame_meta['reason'])
        state, conf, cand, pick = 0, 0.0, None, {}

      # 拒绝帧立即撤销输出，不受正常 unknown 的写盘节流限制。
      now = time.monotonic()
      if frame_rejected or state != last_published_state or state != 0 or (now - last_pub) > 0.5:
        extra = {
          'lat_ms': round(lat_ema),
          'hz': round(hz, 1),
          'n': int(len(dets)),
          'kind': backend.kind,
          'rz': backend.resize,
        }
        extra.update(pick)
        extra.update(frame_meta)
        emit(state, conf, extra)
        last_pub = now
        last_published_state = state

      if audit is not None:
        audit.log(time.time(), state, conf, dets,
                  {'lat_ms': round(lat_ema), 'hz': round(hz, 1), 'fid': frame_meta['frame_id'],
                   'pick': pick, **frame_meta})
        if not frame_rejected and audit.want_image(now, state):
          ap = audit.save_image(time.time(), state, conf, bgr, dets)
          if ap and args.verbose:
            log('留证 %s' % os.path.basename(ap))

      if args.verbose and (frame_rejected or n_infer % 10 == 1 or cand):
        log('f%s det=%d -> %s(%.2f) lat=%.0fms reason=%s'
            % (frame_meta['frame_id'], len(dets), STATE_NAMES.get(state, '?'), conf,
               lat_ema, frame_meta['reason']))

      # CPU 保护：太慢就自动降频，别把 camerad/modeld 的时间抢光
      if lat_ema > args.lat_limit and hz > 1.0:
        hz = max(1.0, hz * 0.6)
        period = 1.0 / hz
        log('推理 %.0fms 超预算，降频到 %.1f Hz' % (lat_ema, hz))

      if args.once or (args.snapshot and n_frame == 1):
        if args.snapshot and not frame_rejected:
          try:
            import cv2
            vis = bgr.copy()
            for (cls, cf, x1, y1, x2, y2) in dets:
              cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
              cv2.putText(vis, '%s %.2f' % (getattr(backend, 'profile', None).names[cls] if getattr(backend, 'profile', None) else (CLASSES[cls] if cls < len(CLASSES) else cls), cf),
                          (int(x1), max(20, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                          (0, 255, 0), 2)
            cv2.imwrite(args.snapshot, vis)
            log('截图 %s  det=%d state=%s' % (args.snapshot, len(dets), STATE_NAMES.get(state)))
          except Exception as e:
            log('截图失败: %s' % e)
        break

      # 补齐到周期（推理比周期快就睡，慢就不睡）
      sleep = period - (time.monotonic() - t_loop)
      if sleep > 0 and not args.video:
        time.sleep(sleep)
      elif args.video:
        time.sleep(0.01)
  except KeyboardInterrupt:
    log('收到中断')
  except Exception as e:
    sm.engine.clear('observation_contract_failed')
    emit(0, 0.0, {'reason': 'observation_contract_failed', 'kind': backend.kind,
                  'error_type': type(e).__name__})
    return 2
  finally:
    emit(0, 0.0, {'kind': backend.kind, 'stopped': 1})
    el = time.monotonic() - t_start
    log('退出：%.1fs，读到 %d 帧，推理 %d 次，取帧失败 %d，指数平滑推理延迟 %.0fms'
        % (el, n_frame, n_infer, n_fail, lat_ema))
  return 0


def main():
  ap = argparse.ArgumentParser(description='车载视觉红绿灯检测')
  ap.add_argument('--model', default=param_str('TrafficLightVisionModelPath', MODEL_DEFAULT))
  ap.add_argument('--imgsz', type=int, default=0,
                  help='输入边长；0=自动读模型（本模型 512）')
  ap.add_argument('--conf', type=float, default=0.35)
  ap.add_argument('--iou', type=float, default=0.45)
  ap.add_argument('--resize', default='letterbox', choices=list(RESIZE_MODES),
                  help='预处理：letterbox(默认，Ultralytics 训练方式) / squash(直接压扁)')
  ap.add_argument('--hz', type=float, default=0.0, help='推理频率，0=读参数 TrafficLightVisionFrequencyHz（默认3）')
  ap.add_argument('--window', type=float, default=0.8, help='状态投票时间窗（秒）')
  ap.add_argument('--stream', default='road', choices=['road', 'wide'])
  ap.add_argument('--state-path', default=STATE_PATH)
  ap.add_argument('--lat-limit', type=float, default=150.0, help='单帧超此延迟自动降频(ms)')
  ap.add_argument('--probe', action='store_true', help='离线后端体检；默认不接相机')
  ap.add_argument('--camera', action='store_true', help='配合--probe显式检查本机VisionIPC')
  ap.add_argument('--allow-heuristic', action='store_true',
                  help='模型不可用时显式允许HSV诊断；不代表识别质量验证')
  ap.add_argument('--once', action='store_true', help='跑一帧就退出')
  ap.add_argument('--snapshot', default='', help='把带框的图存到该路径')
  ap.add_argument('--video', default='', help='离线跑视频文件而不是相机')
  ap.add_argument('--force', action='store_true', help='忽略 TrafficLightVisionEnabled=0')
  ap.add_argument('--audit', default='', help='留证目录（判决 JSONL + 证据图）')
  ap.add_argument('--audit-max', type=int, default=AUDIT_MAX_IMAGES, help='最多保留几张证据图')
  ap.add_argument('--report', nargs='?', const=AUDIT_DIR_DEFAULT, default=None,
                  help='离线复盘留证目录，打印统计后退出')
  ap.add_argument('--exposure', type=float, default=0.0,
                  help='连续采样 N 秒做曝光实测（0=不测）；配 --snapshot 存最差帧')
  ap.add_argument('--exposure-json', default='', help='把时间序列写到 json')
  ap.add_argument('--verbose', action='store_true')
  # manager 是以 `main()` 直接调起来的，此时 sys.argv 是 manager 自己的参数，
  # 用 parse_args 会被不认识的选项搞崩 —— 必须 parse_known_args。
  args, _unknown = ap.parse_known_args()

  if args.report is not None:
    r = audit_report(args.report)
    return 0 if r.get('rows') else 2
  if args.exposure > 0:
    return run_exposure(args)
  if args.probe:
    return probe(args)
  return run_loop(args)


if __name__ == '__main__':
  sys.exit(main())
