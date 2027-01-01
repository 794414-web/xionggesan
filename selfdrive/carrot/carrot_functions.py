from openpilot.selfdrive.experience.paths import FeaturePaths
from opendbc.feature_compat import environment_value
import os
import stat
import time
from enum import Enum

from cereal import log
from openpilot.common.params import Params
import numpy as np
from openpilot.common.realtime import DT_MDL
from openpilot.common.conversions import Conversions as CV
from openpilot.common.filter_simple import MyMovingAverage
from openpilot.selfdrive.selfdrived.events import Events
from openpilot.selfdrive.experience.perception.vision_state import evaluate_vision_state

EventName = log.OnroadEvent.EventName
LaneChangeState = log.LaneChangeState

class XState(Enum):
  lead = 0
  cruise = 1
  e2eCruise = 2
  e2eStop = 3
  e2ePrepare = 4
  e2eStopped = 5

  def __str__(self):
    return self.name

class DrivingMode(Enum):
  Eco = 1
  Safe = 2
  Normal = 3
  High = 4

  def __str__(self):
    return self.name

class TrafficState(Enum):
  off = 0
  red = 1
  green = 2

  def __str__(self):
    return self.name

A_CRUISE_MAX_BP_CARROT = [0., 10 * CV.KPH_TO_MS, 40 * CV.KPH_TO_MS, 60 * CV.KPH_TO_MS, 80 * CV.KPH_TO_MS, 110 * CV.KPH_TO_MS, 140 * CV.KPH_TO_MS]

# 视觉 stopSign 判红的确认时间（秒）。
# 原逻辑是 `stopSignCount * DT_MDL > 0.0`，也就是「一帧即红」（DT_MDL=0.05，即 50ms）。
# 模型在路口/邻车道停止线误判时，单帧红会让车毫无征兆地急刹（12-09 实车：转向遇车多次直接刹停）。
# 改成 0.5s 确认：真红灯只是晚 0.5 秒进减速（此时车距还远，不影响停车位置），
# 而单帧/双帧的误判被完全滤掉。
TL_RED_CONFIRM_SEC = 0.5
# 外部红绿灯（App/手机视觉 DETECT）状态的保鲜时间（秒）。
# 20Hz carrotMan 重发只保持通信；灯色按每个新 DETECT 首次发布的时间保鲜。
TL_EXT_STALE_SEC = 1.0

# 双源融合（App DETECT × 车载 YOLO 视觉）
# 融合模式（参数 TrafficLightFusionMode，直读文件，未注册也能用）：
#   0 = 仅 App；1/2 = 两路；3 = 仅车载视觉。
#   所有外部颜色、变色事件和自动放行都只接受当前模式授权的来源。
#   参与来源出现红/绿冲突时保持红灯，不自动放行。
TL_FUSION_DEFAULT = 1
# 视觉状态文件（由 trafficlight_vision.py 原子写）
TL_VIS_STATE_PATH = FeaturePaths.from_environment(os.environ).traffic_light_state
# Live-camera EOF freshness is frozen at <0.5s by the shared source contract.
# This display constant is not the authority; evaluate_vision_state rechecks the
# producer EOF on every fusion tick, including while the file read is cached.
TL_VIS_STALE_SEC = 0.5
# 视觉结论的最低可信置信度。低于这个值一律当「视觉没说话」，退回单源，
# 否则一个 0.3 置信度的「绿」就能否决 App 的红灯 —— 那是闯红灯。
TL_VIS_MIN_CONF = 0.45
# 读盘节流：20Hz 循环里每 0.2s 才读一次文件
TL_VIS_READ_INTERVAL = 0.2

# [navigation_light_prior] 导航灯位先验 —— 第三源，但**只做位置，不做颜色**。
#
# 为什么不做颜色（三条都是实测/文档确认的，不是保守说法）：
#   1) 高德 Web 服务不返回实时灯色，只给「这个坐标有红绿灯」。灯色是 App 端
#      私有能力，HTTP 拿不到。也就是说导航根本没有颜色可给。
#   2) 就算拿到，导航的灯态是「路口级」的，不分直行/左转。左转保护相位时
#      路口整体放绿、本车道左转仍红 —— 拿它放行就是闯红灯，
#      而这恰好是 灯组判决专门修掉的问题。
#   3) 只有部分城市/路口有实时灯色，其余为空。把「空」当绿 = 闯红灯。
#
# 所以这里只用它做三件事，全都不产生 TrafficState.red：
#   a) 绿灯护栏：近处有灯而只有一路说绿时，要求连续确认（更保守）；
#   b) 盲区诊断：导航说有灯、视觉几秒看不见 -> 相机被挡/过曝/漏检；
#   c) 给视觉调配算力（由 trafficlight_vision 读同一个文件降频）。
TL_NAV_AHEAD_PATH = FeaturePaths.from_environment(os.environ).navigation_light_ahead
TL_NAV_STALE_SEC = 3.0        # 路线桥 1Hz 写，3s 不更新当作没导航
TL_NAV_READ_INTERVAL = 0.5
TL_NAV_GUARD_M = 60.0         # 「近处有灯」的界，护栏只在此范围内生效
TL_NAV_BLIND_M = 80.0         # 「导航说有灯却看不见」的距离判据
TL_NAV_GREEN_CONFIRM_SEC = 0.6  # 单源说绿时要多确认这么久才放行
TL_NAV_BLIND_SEC = 3.0        # 连续这么久没看见才报盲区
TL_NAV_BLIND_LOG_SEC = 30.0   # 盲区日志限流

# 交通灯提前处理。导航灯位只提供沿路线的距离；颜色/倒计时来自视觉
# 或 App。距离足够远时先限速，把减速度摊开，接近停止线才进入 e2eStop。
TL_PRESTOP_TRIGGER_M = 100.0
TL_STOPLINE_BUFFER_M = 3.0
TL_COUNTDOWN_MARGIN_SEC = 1.5

# 判灯前置门控 —— 两道，都是「这一帧根本不该给结论」，不改任何判据本身。
#
# 1) 高速：>75km/h 持续 8s 视作高速。理由与 zoompilot 的 signal_road_policy 同源：
#    高速上「红灯停车」在物理上不存在（真红灯前早就减速了），此时任何 red 判定
#    都只能是误刹，而龙门架/收费亭/路边广告屏恰好都长在这种路上。
#    原逻辑只认导航 App 的 myDrivingMode==High，App 没连、模式判错时没有兜底，
#    这里用速度独立再兜一层。退出走 55km/h / 3s 迟滞，避免 75 上下抖动反复开关。
#
# 2) 转弯：方向盘 >20° **且车速 >2km/h** 才抑制。原判据只要 >20° 就抑制，
#    于是路口等灯时打方向盘（实测有过静止 39.5°）被当成「转弯中」，
#    正好在最该判灯的时刻把判灯关掉。zoompilot 在 signal_motion_gate 里踩过同一个
#    坑，他们的结论是「静止时打方向盘不是相机旋转」。
#    真正要抑制的是**行驶中**的相机旋转：那时画面整体转动，灯组聚类会散架。
TL_HW_ENTER_KPH = 75.0
TL_HW_EXIT_KPH = 55.0
TL_HW_HOLD_SEC = 8.0
TL_HW_EXIT_SEC = 3.0
TL_TURN_MIN_SPEED_KPH = 2.0
TL_TURN_ANGLE_DEG = 20.0

# 门控刚恢复（高速下来 / 转弯结束）时的绿灯冷启动时间。
# 被抑制的那一段没有可信结论，恢复后不能拿抑制前残留的投票直接放行 ——
# 否则「高速上看到的绿」会延续到匝道上，或者「转弯中画面左侧的绿」延续到直行。
# 从恢复后各来源自己的首条绿灯观测计时，不能用无观测的规划帧抵扣。
TL_GATE_WARMUP_SEC = 1.5


def _read_kv_file(path):
  """读 `key: value` / json 一行格式，失败返回 {}。不抛异常。"""
  try:
    with open(path, 'r', encoding='utf-8') as f:
      raw = f.read().strip()
  except (OSError, UnicodeDecodeError):
    return {}
  if not raw:
    return {}
  try:
    import json
    obj = json.loads(raw)
    return obj if isinstance(obj, dict) else {}
  except Exception:
    out = {}
    for part in raw.replace(',', ' ').split():
      if '=' in part or ':' in part:
        k, _, v = part.replace(':', '=').partition('=')
        out[k.strip()] = v.strip()
    return out


def _param_file_int(key, default):
  """Shared public parameter reader; keep existing numeric conversion and default."""
  from openpilot.selfdrive.experience.config import read_parameter
  try:
    return int(float(read_parameter(key) or default))
  except (ValueError, TypeError, OverflowError):
    return default


def traffic_light_should_stop(v_ego_mps, distance_m, state, countdown_s=None):
  """Return whether the current signal should become a stop obligation.

  A red countdown is treated as remaining red time.  If the vehicle would
  arrive after that interval, the current red is not converted into a late
  emergency stop.  A short green countdown is treated conservatively: if the
  vehicle cannot reach the line before the phase ends, it becomes a stop
  obligation.  Invalid countdowns are ignored.
  """
  try:
    v = float(v_ego_mps)
    d = float(distance_m)
  except (TypeError, ValueError):
    return False
  if not np.isfinite(v) or not np.isfinite(d) or d < 0.0:
    return False
  state_name = getattr(state, 'name', state)
  if state_name not in ('red', 'green'):
    return False
  if state_name == 'red':
    if countdown_s is not None:
      try:
        c = float(countdown_s)
      except (TypeError, ValueError):
        c = -1.0
      if np.isfinite(c) and 0.0 <= c <= 180.0:
        eta = d / max(v, 0.1)
        if eta > c + TL_COUNTDOWN_MARGIN_SEC:
          return False
    return True
  if countdown_s is None:
    return False
  try:
    c = float(countdown_s)
  except (TypeError, ValueError):
    return False
  if not np.isfinite(c) or c < 0.0 or c > 180.0:
    return False
  return d / max(v, 0.1) > c + TL_COUNTDOWN_MARGIN_SEC


def traffic_light_approach_speed(v_ego_mps, distance_m, state, countdown_s=None,
                                 comfort_brake=2.4):
  """Return a smooth approach speed cap, or None when no cap is needed."""
  try:
    v = float(v_ego_mps)
    d = float(distance_m)
    b = float(comfort_brake)
  except (TypeError, ValueError):
    return None
  if not np.isfinite(v) or not np.isfinite(d) or not np.isfinite(b):
    return None
  if d < 0.0 or b <= 0.0:
    return None
  if not traffic_light_should_stop(v, d, state, countdown_s):
    return None
  usable = max(0.0, d - TL_STOPLINE_BUFFER_M)
  return float(np.sqrt(2.0 * b * usable))


class CarrotPlanner:
  def __init__(self):
    self.params = Params()
    self.params_count = 0
    self.frame = 0

    #self.log = ""

    #self.aChangeCost = 200
    #self.aChangeCostStart = 40
    #self.tFollowSpeedAdd = 0.0
    #self.tFollowSpeedAddM = 0.0
    #self.tFollowLeadCarSpeed = 0.0
    #self.tFollowLeadCarAccel = 0.0
    #self.lo_timer = 0
    #self.v_ego_prev = 0.0

    self.trafficState = TrafficState.off
    # 高速速度先验（带迟滞）与最近一次门控原因，供调试行输出
    self.tlHighway = False
    self.tlHighSince = None
    self.tlLowSince = None
    self.tlGateReason = ''
    self.tlGateOpenPrev = True
    self._tlWarmupPending = False
    self.xStopFilter = MyMovingAverage(3)
    self.xStopFilter2 = MyMovingAverage(15)
    self.vFilter = MyMovingAverage(10)
    #self.t_follow_prev = self.get_T_FOLLOW()
    self.stop_distance = 6.0
    self.fakeCruiseDistance = 0.0
    self.xState = XState.cruise
    self.xStop = 0.0
    self.actual_stop_distance = 0.0
    #self.debugLongText = ""
    self.stopping_count = 0
    self.traffic_starting_count = 0
    self.user_stop_distance = -1

    self.t_follow_last = 1.5

    self.startSignCount = 0
    self.stopSignCount = 0

    self.stop_distance = 6.0
    self.trafficStopDistanceAdjust = 2.5 #params.get_float("TrafficStopDistanceAdjust") / 100.
    self.comfortBrake = 2.4
    self.comfort_brake = self.comfortBrake

    self.soft_hold_active = 0
    self.events = Events()
    self.myDrivingMode = DrivingMode(self.params.get_int("MyDrivingMode"))
    self.myDrivingMode_last = self.myDrivingMode
    self.myDrivingMode_disable_auto = False
    self.myEcoModeFactor = 0.9
    self.mySafeModeFactor = 0.8
    self.myHighModeFactor = 1.2
    self.drivingModeDetector = DrivingModeDetector()
    self.mySafeFactor = 1.0

    self.tFollowGap1 = 1.1
    self.tFollowGap2 = 1.3
    self.tFollowGap3 = 1.45
    self.tFollowGap4 = 1.6

    self.dynamicTFollow = 0.0
    self.dynamicTFollowLC = 0.0
    self.enableSpeedTF = 0
    self.personality = 1

    self.cruiseMaxVals0 = 1.6
    self.cruiseMaxVals1 = 1.6
    self.cruiseMaxVals2 = 1.2
    self.cruiseMaxVals3 = 1.0
    self.cruiseMaxVals4 = 0.8
    self.cruiseMaxVals5 = 0.7
    self.cruiseMaxVals6 = 0.6

    self.aChangeCostStarting = 10.0

    self.trafficLightDetectMode = 2 # 0: None, 1:Stop, 2:Stop&Go
    self.trafficState_carrot = 0
    # 外部红绿灯（App 视觉 DETECT）最近一次状态：0 无 / 1 红 / 2 绿 / 3 左转。
    # 与视觉 stopSign 并行，互不覆盖；用时间戳保鲜，carrot_man 掉线后自动失效。
    self.extTrafficState = 0
    self.extTrafficStateT = 0.0
    # 车载 YOLO 视觉源（trafficlight_vision.py 写 /dev/shm/op_traffic_light_state）。
    # 0 无 / 1 红 / 2 绿；conf 是视觉置信度，用于冲突时判断该信谁。
    self.visTrafficState = 0
    self.visTrafficConf = 0.0
    self.visTrafficT = 0.0
    self.visTrafficReadT = 0.0
    self.visTrafficSeen = False
    self._visionPayloadCache = {}
    self._visionFileSignature = None
    self._visionWatermark = None
    self._visionEvaluation = None
    self.visTrafficAge = None
    self.visTrafficSourceKind = 'unknown'
    self.tlFusionMode = TL_FUSION_DEFAULT
    # carrotMan 消息时间不是 DETECT 身份；视觉 EOF 则属于独立的 BOOTTIME 时钟。
    self._tlAppFreshAfter = 0.0
    self._tlAppLastDetectIndex = None
    self._tlAppNeedsBaseline = False
    self._tlAppConsumedT = 0.0
    self._tlAppGreenFirstSourceT = None
    self._tlVisionFreshAfterNs = 0
    self._tlAppStart = None       # 本帧 App 1->2/1->3 候选；由融合阶段一次消费
    self._tlFrameConflict = False
    self._tlAuthorizedVisionPayload = None
    self._tlVisionGreenFirstSourceNs = None
    # [navigation_light_prior] 导航灯位先验（路线桥 1Hz 写 /dev/shm/op_navigation_light_ahead）。
    # None = 没有导航或前方 300m 内无灯 -> 所有基于它的判断都不生效。
    self.navTlDist = None
    self.navTlN = 0
    self.navTlReadT = 0.0
    self.trafficLightCountdownSec = None
    self.trafficLightSpeedCap = None
    self.navBlindT = 0.0       # 连续「导航说有灯但视觉没看见」的时长
    self.navBlindLogT = 0.0
    self.carrot_stay_stop = False

    self.eco_over_speed = 2
    self.eco_target_speed = 0
    
    self.autoNaviSpeedDecelRate = 1.5

    self.desireState = 0.0
    self.desireStateCount = 0
    self.jerk_factor = 1.0
    self.jerk_factor_apply = 1.0

    self.j_lead_factor = 0.0

    self.activeCarrot = 0
    self.xDistToTurn = 0
    self.atcType = ""
    self.atc_active = False

    self._stop_x_rl = None


  def _params_update(self):
    self.frame += 1
    self.params_count += 1
    if self.params_count % 10 == 0:
      myDrivingMode = DrivingMode(self.params.get_int("MyDrivingMode"))
      if myDrivingMode != self.myDrivingMode_last:
        self.myDrivingMode_disable_auto = True
      self.myDrivingMode_last = myDrivingMode
      
      self.myDrivingModeAuto = self.params.get_int("MyDrivingModeAuto")
      if self.myDrivingModeAuto > 0 and not self.myDrivingMode_disable_auto:
        self.myDrivingMode = self.drivingModeDetector.get_mode()
      else:
        self.myDrivingMode = myDrivingMode

    if self.params_count == 10:
      self.myHighModeFactor = 1.2 #float(self.params.get_int("MyHighModeFactor")) / 100.
      detect_mode = self.params.get_int("TrafficLightDetectMode")  # 0: None, 1: Stop, 2: Stop & Go
      # 保留文件读取方式，兼容尚未注册 TrafficLightFusionMode 的旧版 Params。
      new_tl_mode = _param_file_int('TrafficLightFusionMode', TL_FUSION_DEFAULT)
      if new_tl_mode != self.tlFusionMode or detect_mode != self.trafficLightDetectMode:
        self.trafficLightDetectMode = detect_mode
        self.tlFusionMode = new_tl_mode
        self._tlAppFreshAfter = time.monotonic()
        self._tlAppNeedsBaseline = True
        self._tlVisionFreshAfterNs = None
        self._tlAppStart = None
        self._tlAuthorizedVisionPayload = None
        self.trafficState_carrot = 0
        self.extTrafficState = 0
        self.extTrafficStateT = 0.0
        self.carrot_stay_stop = False
        self._reset_green_confirmation()
        self.tlGateOpenPrev = False
        self._tlWarmupPending = True
    elif self.params_count == 20:
      self.tFollowGap1 = self.params.get_float("TFollowGap1") / 100.
      self.tFollowGap2 = self.params.get_float("TFollowGap2") / 100.
      self.tFollowGap3 = self.params.get_float("TFollowGap3") / 100.
      self.tFollowGap4 = self.params.get_float("TFollowGap4") / 100.
      self.dynamicTFollow = self.params.get_float("DynamicTFollow") / 100.
      self.dynamicTFollowLC = self.params.get_float("DynamicTFollowLC") / 100.
      self.enableSpeedTF = self.params.get_int("EnableSpeedTF")
    elif self.params_count == 30:
      self.cruiseMaxVals0 = self.params.get_float("CruiseMaxVals0") / 100.
      self.cruiseMaxVals1 = self.params.get_float("CruiseMaxVals1") / 100.
      self.cruiseMaxVals2 = self.params.get_float("CruiseMaxVals2") / 100.
      self.cruiseMaxVals3 = self.params.get_float("CruiseMaxVals3") / 100.
      self.cruiseMaxVals4 = self.params.get_float("CruiseMaxVals4") / 100.
      self.cruiseMaxVals5 = self.params.get_float("CruiseMaxVals5") / 100.
      self.cruiseMaxVals6 = self.params.get_float("CruiseMaxVals6") / 100.
    elif self.params_count == 40:
      self.stop_distance = self.params.get_float("StopDistanceCarrot") / 100.
      self.j_lead_factor = self.params.get_float("JLeadFactor3") / 100.
      self.eco_over_speed = self.params.get_int("CruiseEcoControl")
      self.autoNaviSpeedDecelRate = float(self.params.get_int("AutoNaviSpeedDecelRate")) * 0.01
      self.aChangeCostStarting = self.params.get_float("AChangeCostStarting")
      self.trafficStopDistanceAdjust = self.params.get_float("TrafficStopDistanceAdjust") / 100.
    elif self.params_count >= 100:

      self.params_count = 0

  def get_carrot_accel(self, v_ego):
    cruiseMaxVals = [self.cruiseMaxVals0, self.cruiseMaxVals1, self.cruiseMaxVals2, self.cruiseMaxVals3, self.cruiseMaxVals4, self.cruiseMaxVals5, self.cruiseMaxVals6]
    factor = self.myHighModeFactor if self.myDrivingMode == DrivingMode.High else self.mySafeFactor
    return np.interp(v_ego, A_CRUISE_MAX_BP_CARROT, cruiseMaxVals) * factor

  def get_T_FOLLOW(self, personality=log.LongitudinalPersonality.standard, v_ego=0.0, a_ego=0.0):
    # ------------------------------------------------------------
    # 1) Compute tf_target (your existing logic, unchanged behavior)
    # ------------------------------------------------------------
    if self.enableSpeedTF < 0:
      TF_SPEED_BPS = {
        -1: [0, 30, 60, 90],
        -2: [0, 40, 80, 120],
        -3: [0, 50, 100, 150],
      }
      v_kph = v_ego * CV.MS_TO_KPH
      bp = TF_SPEED_BPS.get(self.enableSpeedTF, [0, 30, 60, 90])

      tf_target = float(np.interp(v_kph, bp,
                                  [self.tFollowGap1, self.tFollowGap2, self.tFollowGap3, self.tFollowGap4]))

      self.jerk_factor = float(np.interp(v_kph, bp, [1.0, 0.7, 0.5, 0.5]))
      """
      personality = int(np.clip(np.digitize(v_kph, bp[1:], right=False), 0, 3))
      if self.params_count % 100 == 0:
        self.params.put_int_nonblocking("LongitudinalPersonality", personality)
        self.personality = personality
      """
      if personality == log.LongitudinalPersonality.moreRelaxed:
        tf_target *= 2.0
      elif personality == log.LongitudinalPersonality.relaxed:
        tf_target *= 1.6
      elif personality == log.LongitudinalPersonality.standard:
        tf_target *= 1.3
      elif personality == log.LongitudinalPersonality.aggressive:
        tf_target *= 1.0

    else:
      tf_target = 1.0
      if personality == log.LongitudinalPersonality.moreRelaxed:
        self.jerk_factor = 1.0
        tf_target = self.tFollowGap4
      elif personality == log.LongitudinalPersonality.relaxed:
        self.jerk_factor = 1.0
        tf_target = self.tFollowGap3
      elif personality == log.LongitudinalPersonality.standard:
        self.jerk_factor = 1.0 if self.myDrivingMode == DrivingMode.Safe else 0.7
        tf_target = self.tFollowGap2
      elif personality == log.LongitudinalPersonality.aggressive:
        self.jerk_factor = 1.0 if self.myDrivingMode == DrivingMode.Safe else 0.5
        tf_target = self.tFollowGap1
      else:
        raise NotImplementedError("Longitudinal personality not supported")

      if self.enableSpeedTF > 0:
        reduce = self.enableSpeedTF * 0.01
        s = float(np.clip(v_ego * CV.MS_TO_KPH / 100.0, 0.0, 1.0))
        scale = (1.0 - reduce) + reduce * s
        tf_target *= scale
      else:
        return tf_target

    # ------------------------------------------------------------
    # 2) Decel-hold only (no smoothing constants)
    # ------------------------------------------------------------
    if not hasattr(self, "_tf_applied") or self._tf_applied <= 0.0:
      self._tf_applied = float(tf_target)

    DECEL_HOLD_A = -0.2  # m/s^2

    # Only block TF shrink while decelerating strongly
    if a_ego <= DECEL_HOLD_A and tf_target < self._tf_applied:
      tf_applied = self._tf_applied
    else:
      tf_applied = tf_target

    # clamp to sensible range (using your configured gaps)
    tf_min = float(min(self.tFollowGap1, self.tFollowGap2, self.tFollowGap3, self.tFollowGap4))
    tf_max = float(max(self.tFollowGap1, self.tFollowGap2, self.tFollowGap3, self.tFollowGap4))
    tf_applied = float(np.clip(tf_applied, tf_min, tf_max))

    self._tf_applied = tf_applied
    return tf_applied

  def _update_model_desire(self, sm):
    meta = sm['modelV2'].meta
    carState = sm['carState']
    if meta.laneChangeState == LaneChangeState.laneChangeStarting: # laneChangig
      self.desireState = meta.desireState[3] if carState.leftBlinker else meta.desireState[4]
      self.desireStateCount += 1
    else:
      self.desireState = 0.0
      self.desireStateCount = 0

  def dynamic_t_follow(self, t_follow, lead, desired_follow_distance, prev_a):

    self.jerk_factor_apply = self.jerk_factor
    if self.desireState > 0.9 and self.desireStateCount < int(1.5 / DT_MDL):  # lane change state, 1.5초동안만.
      dynamicTFollowLC = max(0.2, self.dynamicTFollowLC)
      t_follow *= dynamicTFollowLC   # 차선변경시 t_follow를 줄임.
      self.jerk_factor_apply = self.jerk_factor * dynamicTFollowLC   # 차선변경시 jerk factor를 줄여 aggresive하게
    elif lead.status:
      t_follow += np.interp(prev_a[0], [-2.0, -0.5], [0.1, 0.0])
      if self.dynamicTFollow > 0.0:
        gap_dist_adjust = np.clip((desired_follow_distance - lead.dRel) * self.dynamicTFollow, - 0.1, 1.0) * 0.1
        t_follow += gap_dist_adjust
        if gap_dist_adjust < 0:
          self.jerk_factor_apply = self.jerk_factor * 0.5 # 전방차량을 따라갈때는 aggressive하게.
        #self.jerk_factor_apply = np.interp(abs(lead.jLead), [0, 2], [self.jerk_factor, self.jerk_factor * self.j_lead_factor])

    if t_follow > self.t_follow_last:
      t_follow = min(t_follow, self.t_follow_last + 0.1 * DT_MDL)
      pass
    self.t_follow_last = t_follow
    return t_follow

  def update_stop_dist(self, stop_x):
    stop_x = self.xStopFilter.process(stop_x, median = True)
    stop_x = self.xStopFilter2.process(stop_x)
    return stop_x

  def check_model_stopping(self, v_cruise, v, v_ego, a_ego, model_x, y, d_rel):
    v_ego_kph = v_ego * CV.MS_TO_KPH
    model_v = self.vFilter.process(v[-1])
    startSign = model_v > 5.0 or model_v > (v[0] + 2)

    if v_ego_kph < 1.0:
      stopSign = model_x < 20.0 and model_v < 10.0
    elif v_ego_kph < 82.0:
      stopSign = (model_x < d_rel - 3.0 and
                  model_x < np.interp(v[0] * 3.6, [60, 80], [120.0, 150]) and
                  ((model_v < 3.0) or (model_v < v[0] * 0.7)) and
                  abs(y[-1]) < 5.0)
      # 정상주행중 감속하는 경우(카메라 감속등), 오감지가 많음. 
      # 회생감속시:v_cruise=0에는 신호호감지하도록함.
      if v_cruise != 0 and (self.xState == XState.e2eCruise and a_ego < -1.0):
        stopSign = False
    else:
      stopSign = False

    # self.stopSignCount = (
    #   self.stopSignCount + 1
    #   if (
    #     stopSign
    #     and (
    #       model_x > get_safe_obstacle_distance(
    #         v_ego,
    #         t_follow=0,
    #         comfort_brake=COMFORT_BRAKE,
    #         stop_distance=-1.0,
    #       )
    #     )
    #   )
    #   else 0
    # )
    self.stopSignCount = self.stopSignCount + 1 if stopSign else 0
    self.startSignCount = self.startSignCount + 1 if startSign and not stopSign else 0

    # 原来是 `> 0.0`（一帧即红）。改为 TL_RED_CONFIRM_SEC 确认，滤掉单帧误判。
    if self.stopSignCount * DT_MDL > TL_RED_CONFIRM_SEC:
      self.trafficState = TrafficState.red
    elif self.startSignCount * DT_MDL > 0.2:
      self.trafficState = TrafficState.green
    else:
      self.trafficState = TrafficState.off

  def _read_vision_state(self, now_boottime_ns=None):
    """Read at the existing 200ms cadence, but validate source EOF every tick.

    Producer wall ``ts`` remains publication diagnostics only. The pure I2
    evaluator is the sole owner of live/legacy/replay/synthetic semantics,
    confirmation, age, sequence and epoch watermarks.
    """
    now_mono = time.monotonic()
    try:
      st = os.stat(TL_VIS_STATE_PATH, follow_symlinks=False)
      signature = ((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
                   if stat.S_ISREG(st.st_mode) else None)
    except OSError:
      signature = None

    # Keep the ordinary 200ms content-read cadence, but stat every consumer tick.
    # Atomic producer replacements and in-place empty/malformed writes therefore
    # trigger a reread immediately instead of preserving stale cached evidence.
    if ((now_mono - self.visTrafficReadT) >= TL_VIS_READ_INTERVAL or
        signature != self._visionFileSignature):
      self.visTrafficReadT = now_mono
      self._visionPayloadCache = (_read_kv_file(TL_VIS_STATE_PATH) or {}
                                  if signature is not None else {})
      self._visionFileSignature = signature

    if now_boottime_ns is None:
      try:
        clock_id = getattr(time, 'CLOCK_BOOTTIME')
        now_boottime_ns = time.clock_gettime_ns(clock_id)
      except (AttributeError, OSError, OverflowError):
        now_boottime_ns = None
    if type(now_boottime_ns) is not int or now_boottime_ns <= 0:
      now_boottime_ns = None
    if self._tlVisionFreshAfterNs is None:
      # 切换后第一次读取只建立同钟域下界，不能让旧文件换发布时刻重新参与。
      self._tlVisionFreshAfterNs = now_boottime_ns

    evaluation = evaluate_vision_state(
      self._visionPayloadCache,
      now_boottime_ns=now_boottime_ns,
      previous=self._visionWatermark,
    )
    self._visionEvaluation = evaluation
    self._visionWatermark = evaluation.watermark
    # Preserve the historical diagnostic fields, but never use diagnostic_state
    # as a control/fusion vote. Legacy/replay/synthetic stay diagnostic-only.
    self.visTrafficState = (evaluation.diagnostic_state
                            if type(evaluation.diagnostic_state) is int else 0)
    self.visTrafficConf = (evaluation.confidence
                           if isinstance(evaluation.confidence, (int, float)) and
                           np.isfinite(evaluation.confidence) else 0.0)
    self.visTrafficAge = evaluation.source_age_s
    self.visTrafficSourceKind = evaluation.source_kind
    self.visTrafficSeen = self.visTrafficState in (1, 2)
    return evaluation

  def _read_nav_tl(self):
    """[navigation_light_prior] 读导航灯位先验：前方多少米有灯（只有距离，没有颜色）。

    取不到 / 过期 一律置 None。调用方不需要区分「没导航」和「前方 300m 无灯」，
    这两种情况的行为完全一样：不护栏、不诊断。
    """
    now = time.monotonic()
    if (now - self.navTlReadT) < TL_NAV_READ_INTERVAL:
      return
    self.navTlReadT = now

    kv = _read_kv_file(TL_NAV_AHEAD_PATH)
    if not kv:
      self.navTlDist = None
      self.navTlN = 0
      return
    try:
      ts = float(kv.get('ts', 0.0) or 0.0)
      raw = kv.get('dist')
      dist = None if raw in (None, '', 'null', 'None') else float(raw)
      n = int(float(kv.get('n', 0) or 0))
    except (TypeError, ValueError):
      self.navTlDist = None
      self.navTlN = 0
      return
    age = time.time() - ts
    if ts <= 0 or age < -0.5 or age > TL_NAV_STALE_SEC:
      self.navTlDist = None        # 路线桥挂了 / 导航结束 -> 退回「无先验」
      self.navTlN = 0
      return
    self.navTlDist = dist
    self.navTlN = n

  def _read_traffic_light_countdown(self):
    """Read countdown only from this frame's authorized visual evidence.

    Do not reread the shared file here: a second or unauthorized payload must
    not alter the approach speed cap after fusion has already decided the vote.
    """
    kv = self._tlAuthorizedVisionPayload
    if not isinstance(kv, dict) or not kv:
      self.trafficLightCountdownSec = None
      return
    raw = None
    for key in ('countdown_s', 'countdown', 'remaining_s', 'remaining', 'seconds'):
      if key in kv:
        raw = kv.get(key)
        break
    if raw in (None, '', 'null', 'None'):
      self.trafficLightCountdownSec = None
      return
    try:
      value = float(raw)
    except (TypeError, ValueError):
      value = -1.0
    self.trafficLightCountdownSec = value if 0.0 <= value <= 180.0 else None

  def _update_traffic_light_approach(self, v_ego_mps):
    self._read_traffic_light_countdown()
    state = self.trafficState
    self.trafficLightSpeedCap = None
    if self.navTlDist is None or state not in (TrafficState.red, TrafficState.green):
      return
    self.trafficLightSpeedCap = traffic_light_approach_speed(
      v_ego_mps, self.navTlDist, state, self.trafficLightCountdownSec,
      comfort_brake=max(0.5, float(self.comfort_brake)))

  def _update_tl_highway(self, v_ego_kph, now=None):
    """速度先验的高速判定，每帧调用一次，带迟滞。

    用「首次超过阈值的时刻」而不是逐帧累加计时：DT_MDL 累加会漂
    （实测 160 帧 × 0.05 只到 7.99999999999998），阈值恰好卡在边界上。
    只在 75 以上累计「进入」、55 以下累计「退出」，中间地带两个起点都不动、
    保持现状 —— 否则车速在阈值附近抖动会反复开关门控，等于随机丢帧判灯。
    """
    now = time.monotonic() if now is None else now
    try:
      v = float(v_ego_kph)
      now = float(now)
    except (TypeError, ValueError):
      return
    if v > TL_HW_ENTER_KPH:
      self.tlLowSince = None
      if self.tlHighSince is None:
        self.tlHighSince = now
      elif now - self.tlHighSince >= TL_HW_HOLD_SEC:
        self.tlHighway = True
    elif v < TL_HW_EXIT_KPH:
      self.tlHighSince = None
      if self.tlLowSince is None:
        self.tlLowSince = now
      elif now - self.tlLowSince >= TL_HW_EXIT_SEC:
        self.tlHighway = False

  def _tl_gate(self, carstate, v_ego_kph=0.0):
    """这一帧能不能给红绿灯结论。返回 (ok, reason)。

    ok=False 表示「本帧不该判」，不是「判绿了」也不是「判红了」：
    调用方只会把 trafficState 压回 off，不会新增任何 red。
    """
    if self.trafficLightDetectMode == 0:
      return False, 'off'
    if self.tlHighway or self.myDrivingMode == DrivingMode.High:
      return False, 'highway'
    try:
      v = float(v_ego_kph)
    except (TypeError, ValueError):
      v = 0.0
    try:
      steer = abs(float(getattr(carstate, 'steeringAngleDeg', 0.0)))
    except (TypeError, ValueError):
      steer = 0.0
    # 静止时打方向盘不是相机旋转（路口等灯时正是这个姿态），必须放行判灯。
    if v > TL_TURN_MIN_SPEED_KPH and steer > TL_TURN_ANGLE_DEG:
      return False, 'turning'
    return True, ''

  def _reset_green_confirmation(self):
    self._tlAppGreenFirstSourceT = None
    self._tlVisionGreenFirstSourceNs = None

  def _apply_ext_traffic_state(self, carstate, v_ego_kph=0.0, *, now_boottime_ns=None):
    """红绿灯双源融合 -> self.trafficState。

    两个独立源：
      A) App / 手机视觉 DETECT -> carrotMan.trafficState -> self.extTrafficState（1 红 / 2 绿 / 3 左转）
      B) 车载 YOLO          -> /dev/shm/op_traffic_light_state -> self.visTrafficState（1 红 / 2 绿）

    「红绿灯不停车」的根因是 A 只驱动「别起步」，从不产生 TrafficState.red；补上了。
    但单靠 A 有两个硬伤：2Hz 有空档、误报时无人反驳。所以这里做融合，且**判据不对称**：

      - TrafficLightFusionMode=0 仅 App、=3 仅车载视觉；=1/2 使用两路融合。
      - 绿灯确认、变色事件和自动放行沿用同一来源授权，不能被未选来源带动。
      - 参与来源一红一绿时保持 red；失效/切换会清空旧票并重新确认。

    不生效：TrafficLightDetectMode=0、门控关闭、高速（导航模式或速度先验）、
    **行驶中**转弯（方向盘>20°）。
    静止时打方向盘不抑制 —— 那正是路口等灯的姿态。详见 _tl_gate。
    Returns:
        bool: 本次是否改写了 trafficState
    """
    # Consume the App candidate exactly once; gate/conflict failures cannot revive it.
    app_start = self._tlAppStart
    self._tlAppStart = None
    self._tlFrameConflict = False
    self._tlAuthorizedVisionPayload = None
    tl_ok, self.tlGateReason = self._tl_gate(carstate, v_ego_kph)
    # 即使门控/冲突挡住这一拍，也不能随后把同一份绿灯当作新观测。
    app_new = self.extTrafficStateT > self._tlAppConsumedT
    if app_new:
      self._tlAppConsumedT = self.extTrafficStateT
    if not tl_ok or not self.tlGateOpenPrev:
      self._reset_green_confirmation()
      self._tlWarmupPending = True
      self._tlVisionFreshAfterNs = None
    self.tlGateOpenPrev = tl_ok
    if not tl_ok:
      return False
    previous_vision = self._visionWatermark
    vision = self._read_vision_state(now_boottime_ns=now_boottime_ns)
    self._read_nav_tl()          # [navigation_light_prior] 位置先验（只影响下面两处，不产生 red）
    now = time.monotonic()

    app_ok = (self.extTrafficStateT > self._tlAppFreshAfter and
              0.0 <= now - self.extTrafficStateT < TL_EXT_STALE_SEC and self.extTrafficState in (1, 2, 3))
    vis_state = vision.fusion_state
    watermark = vision.watermark
    vis_confirmed = watermark is not None and watermark.confirmed
    vis_ok = (vision.source_kind == 'camera_live' and vis_confirmed and
              self._tlVisionFreshAfterNs is not None and watermark.source_time_ns > self._tlVisionFreshAfterNs and
              type(vis_state) is int and vis_state in (1, 2))

    mode = self.tlFusionMode
    app_authorized = mode in (0, 1, 2)
    vis_authorized = mode in (1, 2, 3)
    app_red = app_authorized and app_ok and self.extTrafficState == 1
    vis_red = vis_authorized and vis_ok and vis_state == 1 and self.visTrafficConf >= TL_VIS_MIN_CONF
    app_green = app_authorized and app_ok and self.extTrafficState in (2, 3)
    vis_green = vis_authorized and vis_ok and vis_state == 2 and self.visTrafficConf >= TL_VIS_MIN_CONF
    # 视觉「给出了可信结论」才算一路有效源。置信度不够的视觉等于没说话，
    # 不能让它参与 AND 否决，否则低置信绿会把 App 的红灯一起否决掉。
    vis_valid = vis_red or vis_green
    if mode == 0:
      red = app_red
    elif mode == 3:
      red = vis_red
    elif mode == 2:
      red = app_red or vis_red
    elif mode == 1:                         # AND，单源可用时降级
      if app_ok and vis_valid:
        red = app_red and vis_red
      elif app_ok:
        red = app_red
      elif vis_valid:
        red = vis_red
      else:
        red = False
    else:                                   # 无效模式不采用任何外部票
      red = False

    # 参与来源一红一绿时宁停勿放；冲突只以本拍事实为准。
    source_conflict = ((app_red and vis_green) or (app_green and vis_red))
    self._tlFrameConflict = source_conflict
    if source_conflict:
      self._reset_green_confirmation()
      self.trafficState = TrafficState.red
      return True

    # [navigation_light_prior] 盲区诊断：导航说前方 80m 内有灯，视觉却连着几秒没给可信结论。
    # 「没检出」和「没有灯」在数据上长得一样，只有导航先验能把两者分开 ——
    # 这是相机被挡 / 过曝 / 模型漏检的早期信号，此前完全观测不到。
    nav_near = self.navTlDist is not None and self.navTlDist < TL_NAV_BLIND_M
    if nav_near and not vis_valid:
      self.navBlindT += DT_MDL
      if (self.navBlindT > TL_NAV_BLIND_SEC
          and (now - self.navBlindLogT) > TL_NAV_BLIND_LOG_SEC):
        self.navBlindLogT = now
        print('[navigation_light_prior] 导航前方 %.0fm 有灯，视觉 %.1fs 没给可信结论'
              '（相机被挡/过曝/漏检？）' % (self.navTlDist, self.navBlindT), flush=True)
    else:
      self.navBlindT = 0.0

    if red:
      self._reset_green_confirmation()
      if vis_red:
        self._tlAuthorizedVisionPayload = self._visionPayloadCache
      self.trafficState = TrafficState.red
      return True

    # 近灯单源护栏和恢复期均按连续源时间跨度确认；门槛在本轮确认内不倒计时。
    green_src = int(app_green) + int(vis_green)
    guard = (mode in (1, 2) and self.navTlDist is not None
             and self.navTlDist < TL_NAV_GUARD_M and green_src < 2)

    need_sec = max(TL_NAV_GREEN_CONFIRM_SEC if guard else 0.0,
                   TL_GATE_WARMUP_SEC if self._tlWarmupPending else 0.0)
    app_green_ready = False
    if not app_green:
      self._tlAppGreenFirstSourceT = None
    elif app_new:
      if self._tlAppGreenFirstSourceT is None:
        self._tlAppGreenFirstSourceT = self.extTrafficStateT
      app_green_ready = self.extTrafficStateT >= self._tlAppGreenFirstSourceT + need_sec

    vision_green_ready = False
    if not vis_green:
      self._tlVisionGreenFirstSourceNs = None
    elif vision.new_observation:
      source_ns = watermark.source_time_ns
      if (self._tlVisionGreenFirstSourceNs is None or previous_vision is None or
          source_ns - previous_vision.source_time_ns >= int(TL_VIS_STALE_SEC * 1e9)):
        self._tlVisionGreenFirstSourceNs = source_ns
      vision_green_ready = source_ns - self._tlVisionGreenFirstSourceNs >= int(need_sec * 1e9)

    green_ready = app_green_ready or vision_green_ready
    if green_ready:
      self._tlWarmupPending = False
    # Never apply a green countdown to a red approach while confirmation is pending.
    if vis_green and (self.trafficState == TrafficState.green or
                      (self.trafficState == TrafficState.red and green_ready)):
      self._tlAuthorizedVisionPayload = self._visionPayloadCache

    if self.trafficState == TrafficState.red and green_src and green_ready:
      self._reset_green_confirmation()
      self.trafficState = TrafficState.green
      # The regular soft-hold branch in update() owns the change notification.
      if (app_start == self.extTrafficState and app_green_ready and
          self.trafficLightDetectMode == 2 and self.stopping_count == 0 and
          not self.soft_hold_active and self.xState in (XState.e2eStop, XState.e2eStopped)):
        self.xState = XState.e2eCruise
        self.traffic_starting_count = 10.0 / DT_MDL
      return True
    return False

  def _update_carrot_man(self, sm, v_ego_kph, v_cruise_kph):
    atc_active = False
    # This is a per-frame candidate only; fusion consumes it once after one visual read.
    self._tlAppStart = None
    # logMonoTime 只证明 carrotMan 这一包还活着，不能给反复广播的灯色续期。
    try:
      source_t = sm.logMonoTime['carrotMan'] / 1e9
      now = time.monotonic()
      source_fresh = (sm.alive['carrotMan'] and sm.valid['carrotMan']
                      and source_t > 0 and 0.0 <= now - source_t < TL_EXT_STALE_SEC)
    except (AttributeError, KeyError, TypeError, ValueError):
      source_fresh = False
    app_authorized = self.trafficLightDetectMode in (1, 2) and self.tlFusionMode in (0, 1, 2)
    if source_fresh:
      carrot_man = sm['carrotMan']
      atc_turn_left = carrot_man.atcType in ["turn left", "atc left"]
      state = int(carrot_man.trafficState)
      detect = carrot_man.carrotCmd == "DETECT"
      new_detect = detect and carrot_man.carrotCmdIndex != self._tlAppLastDetectIndex
      baseline = self._tlAppNeedsBaseline
      if detect:
        # 未授权时也跟踪序号；切换当拍只建立基线，不从旧的重发包取灯色。
        self._tlAppLastDetectIndex = carrot_man.carrotCmdIndex
        self._tlAppNeedsBaseline = False
      eligible = (app_authorized and not baseline and source_t > self._tlAppFreshAfter and state in (1, 2, 3))
      previous_fresh = (self._tlAppFreshAfter < self.extTrafficStateT <= source_t and
                        0.0 <= now - self.extTrafficStateT < TL_EXT_STALE_SEC)
      turn_left = atc_turn_left or sm['carState'].leftBlinker
      if eligible and new_detect and source_t > self.extTrafficStateT:
        if not previous_fresh or state != self.extTrafficState:
          self._tlAppGreenFirstSourceT = None
        if (previous_fresh and self.trafficState_carrot == 1 and self.trafficLightDetectMode == 2 and
            state == (3 if turn_left else 2)):
          self._tlAppStart = state
        self.trafficState_carrot = self.extTrafficState = state
        self.extTrafficStateT = source_t
      elif not (eligible and not new_detect and previous_fresh and state == self.extTrafficState):
        self.trafficState_carrot = self.extTrafficState = 0
        self.extTrafficStateT = 0.0
        self._tlAppGreenFirstSourceT = None
      self.carrot_stay_stop = turn_left and self.extTrafficState in (1, 2)

      self.activeCarrot = carrot_man.activeCarrot
      self.xDistToTurn = carrot_man.xDistToTurn
      atc_active = self.activeCarrot > 1 and 0 < self.xDistToTurn < 100
      self.atcType = carrot_man.atcType

      v_cruise_kph = min(v_cruise_kph, carrot_man.desiredSpeed)
    else:
      self.trafficState_carrot = 0
      self.extTrafficState = 0
      self.extTrafficStateT = 0.0
      self._tlAppGreenFirstSourceT = None
      self.carrot_stay_stop = False
      self.activeCarrot = 0
      self.xDistToTurn = 0
      self.atcType = ''

    return v_cruise_kph, atc_active

  def cruise_eco_control(self, v_ego_kph, v_cruise_kph):
    v_cruise_kph_apply = v_cruise_kph
    if self.eco_over_speed > 0:
      if self.eco_target_speed > 0:
        if self.eco_target_speed < v_cruise_kph:
          self.eco_target_speed = v_cruise_kph
        elif self.eco_target_speed > v_cruise_kph:
          self.eco_target_speed = 0
      elif self.eco_target_speed == 0 and v_ego_kph + 3 < v_cruise_kph and v_cruise_kph > 20.0:  # 주행중 속도가 떨어지면 다시 크루즈연비제어 시작.
        self.eco_target_speed = v_cruise_kph

      if self.eco_target_speed != 0:  ## 크루즈 연비 제어모드 작동중일때: 연비제어 종료지점
        if v_ego_kph > self.eco_target_speed: # 설정속도를 초과하면..
          self.eco_target_speed = 0
        else:
          v_cruise_kph_apply = self.eco_target_speed + self.eco_over_speed  # + 설정 속도로 설정함.
    else:
      self.eco_target_speed = 0

    return v_cruise_kph_apply

  def update(self, sm, v_cruise_kph, mode, radar_state=None):
    self._params_update()
    self._update_model_desire(sm)

    self.events = Events()
    carstate = sm['carState']
    vCluRatio = carstate.vCluRatio
    #controlsState = sm['controlsState']
    radarstate = radar_state if radar_state is not None else sm['radarState']
    model = sm['modelV2']

    #self.soft_hold_active = sm['carControl'].hudControl.softHoldActive # carrot 1
    self.soft_hold_active = sm['carState'].softHoldActive # carrot 2

    self.comfort_brake = self.comfortBrake

    v_ego = carstate.vEgo
    a_ego = carstate.aEgo
    v_ego_kph = v_ego * CV.MS_TO_KPH
    v_ego_cluster = carstate.vEgoCluster
    v_ego_cluster_kph = v_ego_cluster * CV.MS_TO_KPH

    leadOne = radarstate.leadOne
    self.mySafeFactor = 1.0
    if self.myDrivingMode == DrivingMode.Eco: # eco
      self.mySafeFactor = self.myEcoModeFactor
    elif self.myDrivingMode == DrivingMode.Safe: #safe
      self.mySafeFactor = self.mySafeModeFactor


    self.drivingModeDetector.update_data(carstate, leadOne)

    v_cruise_kph = self.cruise_eco_control(v_ego_cluster_kph, v_cruise_kph)
    v_cruise_kph, atc_active = self._update_carrot_man(sm, v_ego_kph, v_cruise_kph)
    
    #if atc_active and not self.atc_active and self.xState not in [XState.e2eStop, XState.e2eStopped, XState.lead]:
    #  if self.atcType in ["turn left", "turn right", "atc left", "atc right"]:
    #    self.xState = XState.e2ePrepare
    self.atc_active = atc_active

    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    if vCluRatio > 0.5:
      v_cruise *= vCluRatio

    x = model.position.x
    y = model.position.y
    v = model.velocity.x

    self.fakeCruiseDistance = 0.0
    lead_detected = radarstate.leadOne.status # & radarstate.leadOne.radar

    self.xStop = self.update_stop_dist(x[31])
    stop_model_x_raw = self.xStop
    if self._stop_x_rl is None:
      self._stop_x_rl = stop_model_x_raw
    else:
      max_close = v_ego * DT_MDL + 0.5
      if stop_model_x_raw > self._stop_x_rl:
        self._stop_x_rl = stop_model_x_raw
      else:
        self._stop_x_rl = max(self._stop_x_rl - max_close, stop_model_x_raw)

    stop_model_x = self._stop_x_rl
    stop_model_x_rl = self._stop_x_rl

    trafficState_last = self.trafficState
    #self.check_model_stopping(v, v_ego, self.xStop, y)
    self.check_model_stopping(v_cruise, v, v_ego, a_ego, x[-1], y, radarstate.leadOne.dRel if lead_detected else 1000)

    # 门控统一走 _tl_gate：高速（导航模式 + 速度先验）与行驶中转弯。
    # 原先是两条独立 if，转弯那条只要方向盘 >20° 就抑制，静止打方向也被算进去。
    self._update_tl_highway(v_ego_kph)
    tl_ok, self.tlGateReason = self._tl_gate(carstate, v_ego_kph)
    if not tl_ok:
      self.trafficState = TrafficState.off
    # >>> mode 0 (traffic light detection off): never stay in e2eStop/e2eStopped
    # legacy exit condition only accepts trafficState==green, off can never leave
    if self.trafficLightDetectMode == 0 and self.xState in [XState.e2eStop, XState.e2eStopped]:
      self.xState = XState.e2eCruise
      self.stopping_count = 0
      self.user_stop_distance = -1
    # <<< feature history

    # >>> 外部红绿灯（App / 手机视觉 DETECT）→ TrafficState
    # App 仅在 _update_carrot_man 记录本拍变色候选；统一授权、冲突和绿灯确认在此方法完成。
    # 判据抽成方法，便于本地模拟器直接跑真代码。
    self._apply_ext_traffic_state(carstate, v_ego_kph)
    self._update_traffic_light_approach(v_ego)
    # <<< feature history

    #self.update_user_control()
    if carstate.gasPressed or carstate.brakePressed:
      self.user_stop_distance = -1

    if self.soft_hold_active > 0:
      self.xState = XState.e2eStopped
      if trafficState_last in [TrafficState.off, TrafficState.red] and self.trafficState == TrafficState.green:
        self.events.add(EventName.trafficSignChanged)
    elif self.xState == XState.e2eStopped:
      if carstate.gasPressed:
        self.xState = XState.e2eCruise #XState.e2ePrepare
      elif (lead_detected and not self._tlFrameConflict
            and (radarstate.leadOne.dRel - stop_model_x_raw) < 2.0):
        self.xState = XState.lead
      elif self.stopping_count == 0:
        if self.trafficState == TrafficState.green and not self.carrot_stay_stop and not carstate.leftBlinker and self.trafficLightDetectMode != 1:
          #self.xState = XState.e2ePrepare
          self.xState = XState.e2eCruise  # 실험모드를 거치지 않고 바로 출발.
          self.events.add(EventName.trafficSignGreen)
      self.stopping_count = max(0, self.stopping_count - 1)
      v_cruise = 0
    elif self.xState == XState.e2eStop:
      self.stopping_count = 0
      if carstate.gasPressed:  # Stop detecting traffic signal for 10 seconds
        #self.xState = XState.e2ePrepare
        self.xState = XState.e2eCruise
        self.traffic_starting_count = 10.0 / DT_MDL
      elif (lead_detected and not self._tlFrameConflict
            and (radarstate.leadOne.dRel - stop_model_x_raw) < 2.0):
        self.xState = XState.lead
      else:
        if self.trafficState == TrafficState.green:
          self.events.add(EventName.trafficSignGreen)
          self.xState = XState.e2eCruise
        else:
          self.comfort_brake = self.comfortBrake * 0.9
          #self.comfort_brake = COMFORT_BRAKE
          self.trafficStopAdjustRatio = np.interp(v_ego_kph, [0, 100], [1.0, 0.7])
          stop_dist = stop_model_x_rl * np.interp(stop_model_x_rl, [0, 50], [1.0, self.trafficStopAdjustRatio])  ##�����Ÿ��� ���� �����Ÿ� ��������
          if stop_dist > 10.0: ### 10M�̻��϶���, self.actual_stop_distance�� ������Ʈ��.
            self.actual_stop_distance = stop_dist
          stop_model_x = 0
          self.fakeCruiseDistance = 0 if self.actual_stop_distance > 10.0 else 10.0
          if v_ego < 0.3:
            self.stopping_count = 0.5 / DT_MDL
            self.xState = XState.e2eStopped
    elif self.xState == XState.e2ePrepare:
      if lead_detected:
        self.xState = XState.lead
      elif self.atc_active:
        if carstate.gasPressed:
          self.xState = XState.e2eCruise
      elif v_ego_kph < 5.0 and self.trafficState != TrafficState.green:
        self.xState = XState.e2eStop
        self.actual_stop_distance = 5.0 #2.0
      elif v_ego_kph > 5.0: # and stop_model_x > 30.0:
        self.xState = XState.e2eCruise
    else: #XState.lead, XState.cruise, XState.e2eCruise
      self.traffic_starting_count = max(0, self.traffic_starting_count - 1)
      if lead_detected:
        self.xState = XState.lead
      elif (self.trafficState == TrafficState.red
            and abs(carstate.steeringAngleDeg) < 30
            and self.traffic_starting_count == 0
            and (self.navTlDist is None or self.navTlDist <= TL_PRESTOP_TRIGGER_M
                 or stop_model_x_rl <= TL_PRESTOP_TRIGGER_M)):
        self.events.add(EventName.trafficStopping)
        self.xState = XState.e2eStop
        if self.navTlDist is not None:
          self.actual_stop_distance = max(stop_model_x_rl, self.navTlDist)
        else:
          self.actual_stop_distance = stop_model_x_rl
      else:
        self.xState = XState.e2eCruise

    if self.trafficState in [TrafficState.off, TrafficState.green] or self.xState not in [XState.e2eStop, XState.e2eStopped]:
      stop_model_x = 1000.0

    if self.user_stop_distance >= 0:
      self.user_stop_distance = max(0, self.user_stop_distance - v_ego * DT_MDL)
      self.actual_stop_distance = self.user_stop_distance
      self.xState = XState.e2eStop if self.user_stop_distance > 0 else XState.e2eStopped

    if mode == 'acc':
      mode = 'blended' if self.xState in [XState.e2ePrepare] else 'acc'

    self.comfort_brake *= self.mySafeFactor
    self.actual_stop_distance = max(0, self.actual_stop_distance - (v_ego * DT_MDL))

    if stop_model_x == 1000.0: ##  e2eCruise, lead�ΰ��
      self.actual_stop_distance = 0.0
    elif self.actual_stop_distance > 0: ## e2eStop, e2eStopped�ΰ��..
      stop_model_x = 0.0

    stopping_active = self.xState not in [XState.e2eStop, XState.e2eStopped]
    if not stopping_active:
      self._stop_x_rl = stop_model_x_raw

    # self.debugLongText = (
    #   f"XState({str(self.xState)})," +
    #   f"stop_x={stop_x:.1f}," +
    #   f"stopDist={self.actual_stop_distance:.1f}," +
    #   f"Traffic={str(self.trafficState)}"
    # )
    #��ȣ�� �������� self.xState.value

    stop_dist =  stop_model_x + self.actual_stop_distance
    stop_dist = max(stop_dist, 0.0)

    stopping_active = (self.xState in [XState.e2eStop, XState.e2eStopped])
    if stopping_active and stop_dist < 300.0:
      stop_dist_soft = max(stop_dist - 1.0, 0.0)
      v_soft = float(np.sqrt(max(0.0, 2.0 * self.comfort_brake * stop_dist_soft)))
      v_cruise = min(v_cruise, v_soft)
    if self.trafficLightSpeedCap is not None:
      v_cruise = min(v_cruise, self.trafficLightSpeedCap)

    # >>> CARROT_XS_DEBUG_BEGIN
    if not hasattr(self, '_dbg_last'):
      self._dbg_last = None
    _dbg_now = (self.xState, self.trafficState)
    if _dbg_now != self._dbg_last:
      # tl= 后面带上三源的可信度：复盘时不用猜「当时到底谁在说话」。
      # nav 是导航灯位（None=前方 300m 内无灯或没导航），只做位置先验。
      print('CARROT_XS %s->%s trf=%s soft=%s ustop=%.1f vK=%.1f cnt=%.1f stopcnt=%d act=%.1f'
            ' tl[app=%d(%.1fs) vis=%d(%.2f,%s) nav=%s]' % (
        self._dbg_last, _dbg_now, self.trafficState, self.soft_hold_active,
        self.user_stop_distance, v_ego * CV.MS_TO_KPH, self.stopping_count,
        self.stopSignCount, self.actual_stop_distance,
        self.extTrafficState, time.monotonic() - self.extTrafficStateT,
        self.visTrafficState, self.visTrafficConf,
        'unknown' if self.visTrafficAge is None else '%.3fs' % self.visTrafficAge,
        '无' if self.navTlDist is None else '%.0fm' % self.navTlDist), flush=True)
      self._dbg_last = _dbg_now
    # <<< CARROT_XS_DEBUG_END
    self.v_cruise = v_cruise
    self.stop_dist = stop_dist
    self.mode = mode
    #return v_cruise, stop_dist, mode

    return v_cruise_kph

class DrivingModeDetector:
    def __init__(self):
        self.congested = False

        self.counter = 0
        self.enter_needed = 5
        self.exit_needed = 5

        self.distance_threshold = 12
        self.speed_threshold = 2
        self.accel_threshold = 1.5
        self.lead_speed_exit_threshold = 35

    def update_data(self, carstate, leadOne):
      my_speed = carstate.vEgo * CV.MS_TO_KPH
      my_accel = carstate.aEgo
      lead_speed = 0
      lead_accel = 0
      distance = 200
      if leadOne.status:
        lead_speed = leadOne.vLead * CV.MS_TO_KPH
        lead_accel = leadOne.aLead
        distance = leadOne.dRel

      # ---- 진입 조건(OR로 묶기) ----
      enter = (
          (distance <= self.distance_threshold and lead_speed <= self.speed_threshold) or
          (lead_speed < 5 and lead_accel < 0.2 and my_speed > 1.0 and distance < 200)
      )

      # ---- 탈출 조건(더 보수적으로) ----
      exit_ = (
          (lead_accel > self.accel_threshold) or
          (my_speed > self.lead_speed_exit_threshold) or
          (distance >= 200)
      )

      # ---- 디바운스 로직 ----
      if enter:
        self.counter += 1  
      elif exit_:
        self.counter -= 1

      if self.counter >= self.enter_needed:
        self.congested = True
        self.counter = self.enter_needed
      elif self.counter <= - self.exit_needed:
        self.congested = False
        self.counter = - self.exit_needed

    def get_mode(self):
        return DrivingMode.Safe if self.congested else DrivingMode.Normal
