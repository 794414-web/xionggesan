import fcntl
import json
import math
import os
import re
import socket
import struct
import subprocess
import threading
import time
import numpy as np
from datetime import datetime
from typing import NamedTuple

from ftplib import FTP
from cereal import log
import cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.filter_simple import MyMovingAverage
from openpilot.system.hardware import PC, TICI
from openpilot.selfdrive.navd.helpers import Coordinate
from opendbc.car.common.conversions import Conversions as CV
from openpilot.common.gps import get_gps_location_service
from openpilot.selfdrive.carrot.goal_bridge import GoalPublisher
from openpilot.selfdrive.experience.assistant.status import LAYER_TTL_NS
from openpilot.selfdrive.experience.assistant.protocol import finite
from openpilot.selfdrive.experience.navigation.tbt import POSITION_KEYS, TURN_KEYS, position_state

try:
  from openpilot.selfdrive.experience.assistant import command_audit as cmd_audit
except ImportError:      # 以 selfdrive/carrot 为 cwd 直接跑时
  import cmd_audit

# ---------------------------------------------------------------------------
# 时间同步的输入校验
#
# 导航 App 每 60 帧发一次 {"epochTime": ..., "timezone": ...}，这两个值都来自
# 网络对端，历史上直接进了 `sudo timedatectl set-timezone {tz}` 和
# `date -s "{...}"`。同网段伪造一个包即可在车机上以 root 执行任意命令。
# 下面只接受「白名单字符 + zoneinfo 下真实存在 + realpath 不出根」的时区名，
# 以及 2000..2100 之间的时间戳；其余一律丢弃并记日志。
# ---------------------------------------------------------------------------
_TZ_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_+\-]*(?:/[A-Za-z0-9_+\-]+)*$')
_TZ_ROOT = '/usr/share/zoneinfo'
_MIN_EPOCH = 946684800     # 2000-01-01
_MAX_EPOCH = 4102444800    # 2100-01-01


def _safe_timezone(name):
  """zoneinfo 路径，非法/不存在/穿越时返回 None。"""
  if not isinstance(name, str):
    return None
  name = name.strip()
  if not name or len(name) > 64 or not _TZ_RE.match(name):
    return None
  root = os.path.realpath(_TZ_ROOT)
  path = os.path.realpath(os.path.join(root, name))
  if not path.startswith(root + os.sep) or not os.path.isfile(path):
    return None
  return path


def _safe_epoch(value):
  """合理范围内的时间戳，否则 None。"""
  try:
    epoch = int(value)
  except (TypeError, ValueError):
    return None
  return epoch if _MIN_EPOCH <= epoch <= _MAX_EPOCH else None

nav_type_mapping = {
  12: ("turn", "left", 1),
  16: ("turn", "sharp left", 1),
  1000: ("turn", "slight left", 1),
  1001: ("turn", "slight right", 2),
  1002: ("fork", "slight left", 3),
  1003: ("fork", "slight right", 4),
  1006: ("off ramp", "left", 3),
  1007: ("off ramp", "right", 4),
  13: ("turn", "right", 2),
  19: ("turn", "sharp right", 2),
  102: ("off ramp", "slight left", 3),
  105: ("off ramp", "slight left", 3),
  112: ("off ramp", "slight left", 3),
  115: ("off ramp", "slight left", 3),
  101: ("off ramp", "slight right", 4),
  104: ("off ramp", "slight right", 4),
  111: ("off ramp", "slight right", 4),
  114: ("off ramp", "slight right", 4),
  7: ("fork", "left", 3),
  44: ("fork", "left", 3),
  17: ("fork", "left", 3),
  75: ("fork", "left", 3),
  76: ("fork", "left", 3),
  118: ("fork", "left", 3),
  6: ("fork", "right", 4),
  43: ("fork", "right", 4),
  73: ("fork", "right", 4),
  74: ("fork", "right", 4),
  123: ("fork", "right", 4),
  124: ("fork", "right", 4),
  117: ("fork", "right", 4),
  131: ("rotary", "slight right", 5),
  132: ("rotary", "slight right", 5),
  140: ("rotary", "slight left", 5),
  141: ("rotary", "slight left", 5),
  133: ("rotary", "right", 5),
  134: ("rotary", "sharp right", 5),
  135: ("rotary", "sharp right", 5),
  136: ("rotary", "sharp left", 5),
  137: ("rotary", "sharp left", 5),
  138: ("rotary", "sharp left", 5),
  139: ("rotary", "left", 5),
  142: ("rotary", "straight", 5),
  14: ("turn", "uturn", 5),
  201: ("arrive", "straight", 5),
  51: ("notification", "straight", None),
  52: ("notification", "straight", None),
  53: ("notification", "straight", None),
  54: ("notification", "straight", None),
  55: ("notification", "straight", None),
  153: ("", "", 6),  #TG
  154: ("", "", 6),  #TG
  249: ("", "", 6)   #TG
}


def apply_navigation_speed_cap(desired_speed, road_limit_kph, navigation_active):
  """Apply a valid navigation road limit as a hard upper bound."""
  try:
    desired = float(desired_speed)
    limit = float(road_limit_kph)
  except (TypeError, ValueError):
    return desired_speed
  if navigation_active and math.isfinite(limit) and 20.0 <= limit <= 200.0:
    return min(desired, limit)
  return desired

import collections

# DETECT 的颜色串规范化。
# App 不同版本/不同语言会发 "Red Light" / "red light" / "RED LIGHT" / "red"，
# 而 traffic_light() 内部是按 "Red Light"/"Green Light"/"Left turn" 精确比较的，
# 不归一化就永远匹配不上（历史实现就是这么"收到但不起作用"的）。
_TL_COLOR_CANON = {
  "red light": "Red Light", "red": "Red Light", "红灯": "Red Light",
  "yellow light": "Yellow Light", "yellow": "Yellow Light", "黄灯": "Yellow Light",
  "green light": "Green Light", "green": "Green Light", "绿灯": "Green Light",
  "left turn": "Left turn", "left": "Left turn", "左转": "Left turn",
}


def normalize_traffic_color(c):
  s = str(c).strip()
  return _TL_COLOR_CANON.get(s.lower(), s)


# DETECT 状态保鲜时长（秒）。App 通常 2Hz 发，
# 原实现用「帧计数 5 帧」失效（20Hz 下只有 0.25 秒），两包之间必然掉回 0，
# 表现就是「红灯闪一下、车不停」。改成时间戳，与帧率无关。
TL_HOLD_SEC = 1.5


NAV_HZ = 20
APP_TICKS = 80
KISA_TICKS = 100
DISPLAY_TTL_S = LAYER_TTL_NS['navigation'] / 1e9


class _AppTurn(NamedTuple):
  received_at: float
  current: tuple
  distance: int
  following: tuple
  next_distance: int
  width: int
  text: str
  display: tuple | None


def turn_integer(value, default=-1):
  return value if type(value) is int and 0 <= value <= 10_000_000 else default



class CarrotServ:
  def __init__(self):
    self.params = Params()
    self.params_memory = Params("/dev/shm/params")

    self.nRoadLimitSpeed = 30
    self.nRoadLimitSpeed_last = 30
    self.nRoadLimitSpeed_counter = 0

    self.active_carrot = 0     ## 1: CarrotMan Active, 2: sdi active , 3: speed decel active, 4: section active, 5: bump active, 6: speed limit active
    self.active_count = 0
    self.active_sdi_count = 0
    self.active_sdi_count_max = 200  # 10 s at 20 Hz

    self.active_kisa_count = 0
    self._app_until = self._sdi_until = self._kisa_until = 0.
    self._app_turn = self._applied_turn = self._superseded_turn = None
    self._app_turn_width = 0
    self._app_turn_text = ""
    self._last_nav_state = None

    self.nSdiType = -1
    self.nSdiSpeedLimit = 0
    self.nSdiSection = 0
    self.nSdiDist = 0
    self.nSdiBlockType = -1
    self.nSdiBlockSpeed = 0
    self.nSdiBlockDist = 0

    self.nTBTDist = 0
    self.nTBTTurnType = -1
    self.szTBTMainText = ""
    self.szNearDirName = ""
    self.szFarDirName = ""
    self.nTBTNextRoadWidth = 0

    self.nTBTDistNext = 0
    self.nTBTTurnTypeNext = -1
    self.szTBTMainTextNext = ""

    self.nGoPosDist = 0
    self.nGoPosTime = 0
    self.szPosRoadName = ""
    self.nSdiPlusType = -1
    self.nSdiPlusSpeedLimit = 0
    self.nSdiPlusDist = 0
    self.nSdiPlusBlockType = -1
    self.nSdiPlusBlockSpeed = 0
    self.nSdiPlusBlockDist = 0

    self.goalPosX = 0.0
    self.goalPosY = 0.0
    self.szGoalName = ""
    self._goal_publisher = GoalPublisher()
    self._external_fix = self._device_fix = None
    self.position_source, self.position_estimated, self.position_has_heading = "none", False, False
    self.vpPosPointLat = 0.0
    self.vpPosPointLon = 0.0
    self.roadcate = 8

    self.nPosAngle = 0.0
    self.last_calculate_gps_time = 0
    self.last_update_gps_time_phone = 0
    self.last_update_gps_time_navi = 0
    self.bearing = 0.0
    self.gps_valid = False

    self.phone_gps_frame = 0

    self.totalDistance = 0
    self.xSpdLimit = 0
    self.xSpdDist = 0
    self.xSpdType = -1

    self.xTurnInfo = -1
    self.xDistToTurn = 0
    self.xTurnInfoNext = -1
    self.xDistToTurnNext = 0

    self.navType, self.navModifier = "invalid", ""
    self.navTypeNext, self.navModifierNext = "invalid", ""

    self.carrotIndex = 0
    self.carrotCmdIndex = 0
    self.carrotCmd = ""
    self.carrotArg = ""
    self.carrotCmdIndex_last = 0

    # 实际 append 频率是 20Hz，maxlen=20 只覆盖 1.0 秒（原注释"2 seconds"是错的）。
    # 这个窗口只负责「前后帧比较」，不需要放大：放大会让历史红点累积更多 cnf，
    # 绿灯 trig 更难超过 red，反而起步更慢。保鲜交给 traffic_light_until。
    self.traffic_light_q = collections.deque(maxlen=int(2.0/0.1))
    self.traffic_light_count = -1
    self.traffic_light_until = 0.0   # 见 TL_HOLD_SEC
    self.traffic_state = 0

    self.left_spd_sec = 0
    self.left_tbt_sec = 0
    self.left_sec = 100
    self.max_left_sec = 100
    self.carrot_left_sec = 100
    self.sdi_inform = False


    self.atc_paused = False
    self.atc_activate_count = 0
    self.gas_override_speed = 0
    self.gas_pressed_state = False
    self.source_last = "none"

    self.debugText = ""
    # ==== 商家版 ATC-BSD / 分叉调速字段 ====
    self.autoTurnDistOffset = 0
    self.autoForkDistOffsetH = 1000
    self.autoDoForkDecalDistH = 50
    self.autoDoForkDecalDist = 20
    self.autoForkDistOffset = 30
    self.autoDoForkBlinkerDist = 15
    self.autoDoForkNavDist = 15
    self.autoDoForkBlinkerDistH = 30
    self.autoDoForkNavDistH = 50
    self.autoUpRoadLimit = 0
    self.autoUpRoadLimit40KMH = 15
    self.autoUpHighwayRoadLimit = 0
    self.autoUpHighwayRoadLimit40KMH = 15
    self.roadType = -1
    self.autoForkDecalRateH = 0.80
    self.autoForkSpeedMinH = 60
    self.autoKeepForkSpeedH = 5
    self.autoForkDecalRate = 0.80
    self.autoForkSpeedMin = 45
    self.autoKeepForkSpeed = 5
    self.atc_speed_decal = 0
    self.fork_speed_keep_time = -1
    self.atc_speed_delta = None
    self.atc_speed_delta_new = None
    self.bsd_v_ego_kph = None
    self.bsd_speed_keep_time = -1
    self.xDistToTurnMax = 0
    self.xDistToTurnMaxCnt = 0
    self.sameSpiCamFilter = 0

    # ==== 哪吒 OP 助手（amap_navi 桥接）====
    self.showDebugLog = 0
    self.ext_blinker = 0  # BLINKER_NONE
    self.ext_state = 0
    self.left_lane = False
    self.right_lane = False
    self.left_blind = False
    self.right_blind = False
    self.lidar_lblind = False
    self.lidar_rblind = False
    self.lidar_car_lblind = False
    self.lidar_car_rblind = False
    self.lidar_lvalid = False
    self.lidar_rvalid = False
    self.lf_drel = None
    self.lb_drel = None
    self.rf_drel = None
    self.rb_drel = None
    self.lf_vrel = None
    self.lb_vrel = None
    self.rf_vrel = None
    self.rb_vrel = None

    # 默认语言，稍后在 update_params 中从 Params 读取覆盖，
    # 规则：main_ko -> 韩语；main_zh-CHS -> 中文；其他 -> 英文
    self.lang = "en"

    self.update_params()

  def update_params(self):
    self.autoNaviSpeedBumpSpeed = float(self.params.get_int("AutoNaviSpeedBumpSpeed"))
    self.autoNaviSpeedBumpTime = float(self.params.get_int("AutoNaviSpeedBumpTime"))
    self.autoNaviSpeedCtrlEnd = float(self.params.get_int("AutoNaviSpeedCtrlEnd"))
    self.autoNaviSpeedCtrlMode = self.params.get_int("AutoNaviSpeedCtrlMode")
    self.autoNaviSpeedSafetyFactor = float(self.params.get_int("AutoNaviSpeedSafetyFactor")) * 0.01
    self.autoNaviSpeedDecelRate = float(self.params.get_int("AutoNaviSpeedDecelRate")) * 0.01
    self.autoNaviCountDownMode = self.params.get_int("AutoNaviCountDownMode")
    self.turnSpeedControlMode= self.params.get_int("TurnSpeedControlMode")
    self.mapTurnSpeedFactor= self.params.get_float("MapTurnSpeedFactor") * 0.01

    self.autoTurnControlSpeedTurn = self.params.get_int("AutoTurnControlSpeedTurn")
    self.autoTurnMapChange = self.params.get_int("AutoTurnMapChange")
    self.autoTurnControl = self.params.get_int("AutoTurnControl")
    self.autoTurnControlTurnEnd = self.params.get_int("AutoTurnControlTurnEnd")
    #self.autoNaviSpeedDecelRate = float(self.params.get_int("AutoNaviSpeedDecelRate")) * 0.01
    self.autoCurveSpeedLowerLimit = int(self.params.get("AutoCurveSpeedLowerLimit"))
    self.is_metric = self.params.get_bool("IsMetric")
    self.autoRoadSpeedLimitOffset = self.params.get_int("AutoRoadSpeedLimitOffset")
    # ==== 商家版 ATC-BSD / 分叉调速参数 ====
    self.sameSpiCamFilter = self.params.get_int("SameSpiCamFilter")
    self.autoTurnDistOffset = self.params.get_int("AutoTurnDistOffset")
    self.autoForkDistOffset = self.params.get_int("AutoForkDistOffset")
    self.autoDoForkBlinkerDist = self.params.get_int("AutoDoForkBlinkerDist")
    self.autoDoForkNavDist = self.params.get_int("AutoDoForkNavDist")
    self.autoForkDistOffsetH = self.params.get_int("AutoForkDistOffsetH")
    self.autoDoForkDecalDistH = self.params.get_int("AutoDoForkDecalDistH")
    self.autoDoForkDecalDist = self.params.get_int("AutoDoForkDecalDist")
    self.autoDoForkBlinkerDistH = self.params.get_int("AutoDoForkBlinkerDistH")
    self.autoDoForkNavDistH = self.params.get_int("AutoDoForkNavDistH")
    self.autoUpRoadLimit = self.params.get_int("AutoUpRoadLimit")
    self.autoUpRoadLimit40KMH = self.params.get_int("AutoUpRoadLimit40KMH")
    self.autoUpHighwayRoadLimit = self.params.get_int("AutoUpHighwayRoadLimit")
    self.autoUpHighwayRoadLimit40KMH = self.params.get_int("AutoUpHighwayRoadLimit40KMH")
    self.roadType = self.params.get_int("RoadType")
    self.autoForkDecalRateH = float(self.params.get_int("AutoForkDecalRateH")) * 0.01
    self.autoForkSpeedMinH = self.params.get_int("AutoForkSpeedMinH")
    self.autoKeepForkSpeedH = self.params.get_int("AutoKeepForkSpeedH")
    self.autoForkDecalRate = float(self.params.get_int("AutoForkDecalRate")) * 0.01
    self.autoForkSpeedMin = self.params.get_int("AutoForkSpeedMin")
    self.autoKeepForkSpeed = self.params.get_int("AutoKeepForkSpeed")


    # 读取语言设置：优先使用 LanguageSetting，与 UI 保持一致；回退读取可能存在的 "lang"
    try:
      lang_val = self.params.get('LanguageSetting') or self.params.get('lang')
    except Exception:
      lang_val = None
    if isinstance(lang_val, bytes):
      try:
        lang_val = lang_val
      except Exception:
        lang_val = None
    if lang_val == "main_ko":
      self.lang = "ko"
    elif lang_val == "main_zh-CHS":
      self.lang = "zh"
    else:
      self.lang = "en"


  def _update_cmd(self):
    if self.carrotCmdIndex != self.carrotCmdIndex_last:
      self.carrotCmdIndex_last = self.carrotCmdIndex
      command_handlers = {
        "DETECT": self._handle_detect_command,
      }

      handler = command_handlers.get(self.carrotCmd)
      if handler:
        handler(self.carrotArg)

    self.traffic_light_q.append((-1, -1, "none", 0.0))
    # 失效判据改成时间戳（原来 -1 到 0 的帧计数在 20Hz 下只有 0.25 秒）
    if time.monotonic() > self.traffic_light_until:
      self.traffic_light_count = -1
      self.traffic_state = 0

  def _handle_detect_command(self, xArg):
    elements = [e.strip() for e in xArg.split(',')]
    if len(elements) >= 4:
      try:
        state = normalize_traffic_color(elements[0])
        value1 = float(elements[1])
        value2 = float(elements[2])
        value3 = float(elements[3])
        self.traffic_light(value1, value2, state, value3)
        # 时间戳保鲜，替代原来的 int(0.5/0.1)=5 帧（20Hz → 0.25 秒）
        self.traffic_light_until = time.monotonic() + TL_HOLD_SEC
        self.traffic_light_count = int(TL_HOLD_SEC / 0.05)
      except ValueError:
        pass

  def traffic_light(self, x, y, color, cnf):
    color = normalize_traffic_color(color)
    traffic_red = 0
    traffic_green = 0
    traffic_left = 0
    traffic_red_trig = 0
    traffic_green_trig = 0
    traffic_left_trig = 0
    for pdata in self.traffic_light_q:
      px, py, pcolor,pcnf = pdata
      if abs(x - px) < 0.2 and abs(y - py) < 0.2:
        if pcolor in ["Green Light", "Left turn"]:
          if color in ["Red Light", "Yellow Light"]:
            traffic_red_trig += cnf
            traffic_red += cnf
          elif color in ["Green Light", "Left turn"]:
            traffic_green += cnf
        elif pcolor in ["Red Light", "Yellow Light"]:
          if color in ["Green Light"]: #, "Left turn"]:
            traffic_green_trig += cnf
            traffic_green += cnf
          elif color in ["Left turn"]:
            traffic_left_trig += cnf
            traffic_left += cnf
          elif color in ["Red Light", "Yellow Light"]:
            traffic_red += cnf

    #print(self.traffic_light_q)
    if traffic_red_trig > 0:
      self.traffic_state = 1
      #self._add_log("Red light triggered")
      #print("Red light triggered")
    elif traffic_green_trig > 0 and traffic_green > traffic_red:  #주변에 red light의 cnf보다 더 크면 출발... 감지오류로 출발하는경우가 생김.
      self.traffic_state = 2
      #self._add_log("Green light triggered")
      #print("Green light triggered")
    elif traffic_left_trig > 0:
      self.traffic_state = 3
    elif traffic_red > 0:
      self.traffic_state = 1
      #self._add_log("Red light continued")
      #print("Red light continued")
    elif traffic_green > 0:
      self.traffic_state = 2
      #self._add_log("Green light continued")
      #print("Green light continued")
    else:
      # 原来这里无条件置 0。但「这一包在本位置找不到可比的历史点」有两种原因：
      #   (a) 真的没灯了 / App 报 none        -> 应该清零
      #   (b) 换了一盏灯，或 App 坐标抖动超过 0.2 容差 -> 不该把已确认的红灯抹掉
      # 原实现分不清，坐标一抖红灯就没了，车直接走 —— 这在实车上等于闯红灯。
      # 现在未知/空颜色才清零；已知颜色但无历史可比时保留上一次结论，
      # 由 traffic_light_until 的保鲜超时统一回收。
      if color not in ("Red Light", "Yellow Light", "Green Light", "Left turn"):
        self.traffic_state = 0
      #print("TrafficLight none")

    self.traffic_light_q.append((x,y,color,cnf))


  def calculate_current_speed(self, left_dist, safe_speed_kph, safe_time, safe_decel_rate):
    safe_speed = safe_speed_kph / 3.6
    safe_dist = safe_speed * safe_time
    decel_dist = left_dist - safe_dist

    if decel_dist <= 0:
      return safe_speed_kph

    # v_i^2 = v_f^2 + 2ad
    temp = safe_speed**2 + 2 * safe_decel_rate * decel_dist  # 공식에서 감속 적용

    if temp < 0:
      speed_mps = safe_speed
    else:
      speed_mps = math.sqrt(temp)
    return max(safe_speed_kph, min(250, speed_mps * 3.6))

  def _update_tbt(self, received_at):
    #xTurnInfo : 1: left turn, 2: right turn, 3: left lane change, 4: right lane change, 5: rotary, 6: tg, 7: arrive or uturn
    turn_type_mapping = {
      12: ("turn", "left", 1),
      16: ("turn", "sharp left", 1),
      13: ("turn", "right", 2),
      19: ("turn", "sharp right", 2),
      102: ("off ramp", "slight left", 3),
      105: ("off ramp", "slight left", 3),
      112: ("off ramp", "slight left", 3),
      115: ("off ramp", "slight left", 3),
      101: ("off ramp", "slight right", 4),
      104: ("off ramp", "slight right", 4),
      111: ("off ramp", "slight right", 4),
      114: ("off ramp", "slight right", 4),
      7: ("fork", "left", 3),
      44: ("fork", "left", 3),
      17: ("fork", "left", 3),
      75: ("fork", "left", 3),
      76: ("fork", "left", 3),
      118: ("fork", "left", 3),
      6: ("fork", "right", 4),
      43: ("fork", "right", 4),
      73: ("fork", "right", 4),
      74: ("fork", "right", 4),
      123: ("fork", "right", 4),
      124: ("fork", "right", 4),
      117: ("fork", "right", 4),
      131: ("rotary", "slight right", 5),
      132: ("rotary", "slight right", 5),
      140: ("rotary", "slight left", 5),
      141: ("rotary", "slight left", 5),
      133: ("rotary", "right", 5),
      134: ("rotary", "sharp right", 5),
      135: ("rotary", "sharp right", 5),
      136: ("rotary", "sharp left", 5),
      137: ("rotary", "sharp left", 5),
      138: ("rotary", "sharp left", 5),
      139: ("rotary", "left", 5),
      142: ("rotary", "straight", 5),
      14: ("turn", "uturn", 7),
      201: ("arrive", "straight", 8),
      51: ("notification", "straight", 0),
      52: ("notification", "straight", 0),
      53: ("notification", "straight", 0),
      54: ("notification", "straight", 0),
      55: ("notification", "straight", 0),
      153: ("", "", 6),  #TG
      154: ("", "", 6),  #TG
      249: ("", "", 6)   #TG
    }

    # One immutable handoff: the receiver must not mutate the active distances mid-tick.
    current = turn_type_mapping.get(self.nTBTTurnType, ("invalid", "", -1))
    following = turn_type_mapping.get(self.nTBTTurnTypeNext, ("invalid", "", -1))
    display = self._app_instruction(received_at)
    return _AppTurn(received_at, current, self.nTBTDist, following, self.nTBTDistNext,
                    self._app_turn_width, self._app_turn_text, display)

  def _consume_turn(self, sample, now, delta_dist):
    if sample is None or sample is self._superseded_turn or not 0 <= now - sample.received_at < DISPLAY_TTL_S:
      self._applied_turn = None
      self.xTurnInfo = self.xTurnInfoNext = -1
      self.xDistToTurn = self.xDistToTurnNext = 0
      self.navType, self.navModifier = self.navTypeNext, self.navModifierNext = "invalid", ""
      self.szTBTMainText = ""
      return None
    if sample is not self._applied_turn:
      self._applied_turn = sample
      self.nTBTNextRoadWidth, self.szTBTMainText = sample.width, sample.text
      self.navType, self.navModifier, turn = sample.current
      self.navTypeNext, self.navModifierNext, turn_next = sample.following
      # A zero-metre display is legal. It must not trigger the immediate-turn branch.
      self.xTurnInfo = turn if sample.distance > 0 else -1
      self.xDistToTurn = sample.distance if self.xTurnInfo > 0 else 0
      self.xTurnInfoNext = turn_next if self.xTurnInfo > 0 and sample.next_distance > 0 else -1
      self.xDistToTurnNext = sample.distance + sample.next_distance if self.xTurnInfoNext > 0 else 0
    if self.xTurnInfo > 0:
      self.xDistToTurn -= delta_dist
    if self.xTurnInfoNext > 0:
      self.xDistToTurnNext -= delta_dist
    return sample.display

  def _get_sdi_descr(self, nSdiType):
    # 多语言映射：ko（韩语，原始），zh（简体中文），en（英文）。
    sdi_ko = {
        0: "신호과속",
        1: "과속 (고정식)",
        2: "구간단속 시작",
        3: "구간단속 끝",
        4: "구간단속중",
        5: "꼬리물기단속카메라",
        6: "신호 단속",
        7: "과속 (이동식)",
        8: "고정식 과속위험 구간(박스형)",
        9: "버스전용차로구간",
        10: "가변 차로 단속",
        11: "갓길 감시 지점",
        12: "끼어들기 금지",
        13: "교통정보 수집지점",
        14: "방범용cctv",
        15: "과적차량 위험구간",
        16: "적재 불량 단속",
        17: "주차단속 지점",
        18: "일방통행도로",
        19: "철길 건널목",
        20: "어린이 보호구역(스쿨존 시작 구간)",
        21: "어린이 보호구역(스쿨존 끝 구간)",
        22: "과속방지턱",
        23: "lpg충전소",
        24: "터널 구간",
        25: "휴게소",
        26: "톨게이트",
        27: "안개주의 지역",
        28: "유해물질 지역",
        29: "사고다발",
        30: "급커브지역",
        31: "급커브구간1",
        32: "급경사구간",
        33: "야생동물 교통사고 잦은 구간",
        34: "우측시야불량지점",
        35: "시야불량지점",
        36: "좌측시야불량지점",
        37: "신호위반다발구간",
        38: "과속운행다발구간",
        39: "교통혼잡지역",
        40: "방향별차로선택지점",
        41: "무단횡단사고다발지점",
        42: "갓길 사고 다발 지점",
        43: "과속 사발 다발 지점",
        44: "졸음 사고 다발 지점",
        45: "사고다발지점",
        46: "보행자 사고다발지점",
        47: "차량도난사고 상습발생지점",
        48: "낙석주의지역",
        49: "결빙주의지역",
        50: "병목지점",
        51: "합류 도로",
        52: "추락주의지역",
        53: "지하차도 구간",
        54: "주택밀집지역(교통진정지역)",
        55: "인터체인지",
        56: "분기점",
        57: "휴게소(lpg충전가능)",
        58: "교량",
        59: "제동장치사고다발지점",
        60: "중앙선침범사고다발지점",
        61: "통행위반사고다발지점",
        62: "목적지 건너편 안내",
        63: "졸음 쉼터 안내",
        64: "노후경유차단속",
        65: "터널내 차로변경단속",
        66: "",
    }

    sdi_en = {
        0: "Signal speed enforcement",
        1: "Speed camera (fixed)",
        2: "Section control start",
        3: "Section control end",
        4: "Under section control",
        5: "Block-the-box camera",
        6: "Signal violation enforcement",
        7: "Speed camera (mobile)",
        8: "Fixed speed camera zone (box)",
        9: "Bus-only lane zone",
        10: "Reversible/variable lane enforcement",
        11: "Shoulder surveillance point",
        12: "No cut-in",
        13: "Traffic data collection point",
        14: "Security CCTV",
        15: "Overloaded vehicle risk zone",
        16: "Improper loading enforcement",
        17: "Parking enforcement point",
        18: "One-way road",
        19: "Railroad crossing",
        20: "School zone start",
        21: "School zone end",
        22: "Speed bump",
        23: "LPG station",
        24: "Tunnel section",
        25: "Rest area",
        26: "Toll gate",
        27: "Fog caution area",
        28: "Hazardous materials area",
        29: "Accident-prone section",
        30: "Sharp curve area",
        31: "Sharp curve section 1",
        32: "Steep slope section",
        33: "Wild animal crossing area",
        34: "Poor visibility (right)",
        35: "Poor visibility",
        36: "Poor visibility (left)",
        37: "Frequent signal violations",
        38: "Frequent speeding",
        39: "Traffic congestion area",
        40: "Lane selection by direction",
        41: "Frequent jaywalking accidents",
        42: "Frequent shoulder accidents",
        43: "Frequent speeding accidents",
        44: "Frequent drowsy driving accidents",
        45: "Accident-prone spot",
        46: "Frequent pedestrian accidents",
        47: "Frequent vehicle theft",
        48: "Falling rock caution area",
        49: "Icy road caution area",
        50: "Bottleneck point",
        51: "Merging road",
        52: "Cliff/Drop caution area",
        53: "Underpass section",
        54: "Residential area (traffic calming)",
        55: "Interchange",
        56: "Junction",
        57: "Rest area (LPG available)",
        58: "Bridge",
        59: "Frequent brake failure accidents",
        60: "Center line invasion accidents",
        61: "Violation-of-passage accidents",
        62: "Destination on opposite side",
        63: "Drowsy rest area",
        64: "Old diesel control",
        65: "Lane change enforcement in tunnel",
        66: "",
    }

    sdi_zh = {
        0: "信号测速/闯灯拍照",
        1: "固定测速摄像头",
        2: "区间测速开始",
        3: "区间测速结束",
        4: "区间测速中",
        5: "路口压线摄像头",
        6: "闯红灯拍照",
        7: "流动测速摄像头",
        8: "测速拍照",
        9: "公交专用车道区间",
        10: "可变/潮汐车道拍照",
        11: "应急车道拍照",
        12: "禁止加塞",
        13: "交通信息采集点",
        14: "治安监控",
        15: "超载车辆风险区",
        16: "装载不当拍照",
        17: "违停拍照点",
        18: "单行道",
        19: "铁路道口",
        20: "学校区域开始",
        21: "学校区域结束",
        22: "减速带",
        23: "LPG加气站",
        24: "隧道区间",
        25: "服务区",
        26: "ETC计费拍照",
        27: "多雾路段",
        28: "危险品区域",
        29: "事故多发路段",
        30: "急弯路段",
        31: "急弯区段1",
        32: "陡坡路段",
        33: "野生动物出没路段",
        34: "右侧视野不良点",
        35: "视野不良点",
        36: "左侧视野不良点",
        37: "闯红灯多发",
        38: "超速多发",
        39: "交通拥堵区域",
        40: "按方向选择车道点",
        41: "行人乱穿马路多发处",
        42: "应急车道事故多发",
        43: "超速事故多发",
        44: "疲劳驾驶事故多发",
        45: "事故多发点",
        46: "行人事故多发点",
        47: "车辆盗窃多发点",
        48: "落石危险路段",
        49: "路面结冰危险",
        50: "瓶颈路段",
        51: "汇入道路",
        52: "坠落危险路段",
        53: "地下车道区间",
        54: "居民区（交通缓和）",
        55: "立交",
        56: "分岔点",
        57: "服务区（可加气）",
        58: "桥梁",
        59: "制动故障事故多发点",
        60: "越线事故多发点",
        61: "违法通行事故多发点",
        62: "目的地在对面",
        63: "瞌睡停车区",
        64: "老旧柴油车管制",
        65: "隧道内变道拍照",
        66: "",
    }

    sdi_map = sdi_en
    if self.lang == "ko":
      sdi_map = sdi_ko
    elif self.lang == "zh":
      sdi_map = sdi_zh

    return sdi_map.get(nSdiType, "")

  def _update_sdi(self):
    #sdiBlockType
    # 1: startOSEPS: 구간단속시작
    # 2: inOSEPS: 구간단속중
    # 3: endOSEPS: 구간단속종료
    # 0:감속안함,1:과속카메라,2:+사고방지턱,3:+이동식카메라
    if self.nSdiType in [0,1,2,3,4,7,8, 75, 76] and self.nSdiSpeedLimit > 0 and self.autoNaviSpeedCtrlMode > 0:
      self.xSpdLimit = self.nSdiSpeedLimit * self.autoNaviSpeedSafetyFactor
      self.xSpdDist = self.nSdiDist
      self.xSpdType = self.nSdiType
      if self.nSdiBlockType in [2,3]:
        self.xSpdDist = self.nSdiBlockDist
        self.xSpdType = 4
      elif self.nSdiType == 7 and self.autoNaviSpeedCtrlMode < 3: #이동식카메라
        self.xSpdLimit = self.xSpdDist = 0
    elif (self.nSdiPlusType == 22 or self.nSdiType == 22) and self.roadcate > 1 and self.autoNaviSpeedCtrlMode >= 2: # speed bump, roadcate:0,1: highway
      self.xSpdLimit = self.autoNaviSpeedBumpSpeed
      self.xSpdDist = self.nSdiPlusDist if self.nSdiPlusType == 22 else self.nSdiDist
      self.xSpdType = 22
    else:
      self.xSpdLimit = 0
      self.xSpdType = -1
      self.xSpdDist = 0

  def _receive_position(self, packet, received_at):
    """Keep each source, receive time, position pair and bearing together."""
    fix = self._external_fix
    if "nRoadLimitSpeed" in packet or POSITION_KEYS.intersection(packet):
      lat, lon = packet.get("vpPosPointLat"), packet.get("vpPosPointLon")
      valid_pair = position_state(lat, lon) == "position_pair"
      if valid_pair and "nRoadLimitSpeed" in packet:
        angle = packet.get("nPosAngle")
        self.last_update_gps_time_navi = received_at
        fix = ("navigation", received_at, lat, lon, float(angle) if finite(angle) else None)
      elif not valid_pair and fix and fix[0] == "navigation":
        fix = None
    if "latitude" in packet or "longitude" in packet:
      lat, lon = packet.get("latitude"), packet.get("longitude")
      if position_state(lat, lon) == "position_pair":
        accuracy = packet.get("accuracy")
        if finite(accuracy) and 0 <= accuracy < 15:
          self.phone_gps_frame += 1
        if not fix or fix[0] != "navigation" or received_at - fix[1] > 3.:
          heading = packet.get("heading")
          self.last_update_gps_time_phone = received_at
          fix = ("phone", received_at, lat, lon, float(heading) if finite(heading) else None)
      elif fix and fix[0] == "phone":
        fix = None
    self._external_fix = fix

  def has_current_position(self, now, *, require_heading=False):
    fix = self._device_fix if self.position_source == "device" else self._external_fix
    return (fix is not None and fix[0] == self.position_source
            and (not require_heading or (self.position_has_heading and fix[4] is not None))
            and 0 <= now - self.last_calculate_gps_time <= 5.)

  def _clear_position(self):
    self.position_source, self.position_estimated, self.position_has_heading = "none", False, False
    self.nPosAngle = 0.
    self.vpPosPointLat, self.vpPosPointLon = 0., 0.

  def _update_gps(self, v_ego, sm, gps_service):
    now = time.monotonic()
    external = self._external_fix
    ready = sm.updated["carState"] and sm.updated["carControl"]
    gps = sm[gps_service]
    self.gps_valid = bool(ready and sm.updated[gps_service] and sm.valid[gps_service] and gps.hasFix
                          and position_state(gps.latitude, gps.longitude) == "position_pair" and finite(gps.bearingDeg))
    if external and not 0 <= now - external[1] <= 5.:
      external = None
    if external and now - external[1] < 3.:
      fix = external
      self._device_fix = None
    elif self.gps_valid:
      fix = self._device_fix = ("device", now, gps.latitude, gps.longitude, gps.bearingDeg)
    else:
      # Never fall back to a fix superseded by a newer source, or extrapolate an empty pair.
      fix = self._device_fix or external
    if fix is None or not 0 <= now - fix[1] <= 5.:
      self._clear_position()
      return self.nPosAngle
    source, received_at, lat, lon, bearing = fix
    dt = now - received_at
    if not ready:
      if self.position_source != source or self.last_calculate_gps_time != received_at:
        self._clear_position()
      return self.nPosAngle
    self.last_calculate_gps_time = received_at
    # A position fixes a point, not a direction. Zero degrees is a real heading.
    self.position_has_heading = bearing is not None
    self.nPosAngle = bearing % 360 if self.position_has_heading else 0.
    extrapolate = dt > 0 and self.position_has_heading and v_ego != 0
    if extrapolate:
      lat, lon = self.estimate_position(lat, lon, v_ego, self.nPosAngle, dt)
    if position_state(lat, lon) != "position_pair":
      self._clear_position()
    else:
      self.position_source, self.position_estimated = source, extrapolate
      self.vpPosPointLat, self.vpPosPointLon = lat, lon
    return self.nPosAngle


  def estimate_position(self, lat, lon, speed, angle, dt):
    R = 6371000
    angle_rad = math.radians(angle)
    delta_d = speed * dt
    delta_lat = delta_d * math.cos(angle_rad) / R
    new_lat = lat + math.degrees(delta_lat)
    delta_lon = delta_d * math.sin(angle_rad) / (R * math.cos(math.radians(lat)))
    new_lon = lon + math.degrees(delta_lon)

    return new_lat, new_lon


  # ==================== 商家版 ATC-BSD：盲区自动加减速 ====================

  def compute_delta_v_for_front(self, drel_mm, vrel, v_ego, speed_up_enable, decel_priority):
    """前方目标：算出建议的速度增量（km/h 量级，正=加速 负=减速）"""
    d = abs(drel_mm) * 0.001  # 相对距离(m)
    v_rel = vrel             # 相对速度 m/s
    v_rel_abs = abs(v_rel)

    if v_rel < -0.5:  # 前车比自己慢
      close_time = d / v_rel_abs
      if (close_time < 2 and d < 10) and speed_up_enable:
        delta_v = 3.0
      elif (close_time < 4 or d < 15) and speed_up_enable and not decel_priority:
        delta_v = 6.0
      elif (close_time < 6 or d < 20) and speed_up_enable and not decel_priority:
        delta_v = 9.0
      else:
        delta_v = -max(0, 3 + (min(0, 40.0 - d) / 40.0) * 3 + v_rel_abs)
    else:  # 前车比自己快
      close_speed = d / 2.0 + v_rel
      if close_speed < 3 and speed_up_enable and not decel_priority:
        delta_v = close_speed * 2 + 3
      else:
        delta_v = -max(0, 3 + (min(0, 40.0 - d) / 40.0) * 3 - v_rel)
    return delta_v

  def compute_delta_v_for_rear(self, drel_mm, vrel, v_ego, speed_up_enable, decel_priority):
    """后方目标：算出建议的速度增量"""
    d = abs(drel_mm) * 0.001
    v_rel = vrel

    if v_rel > 0.5:  # 后车比自己快
      close_time = d / v_rel
      if close_time < 2:
        delta_v = 0.0
      elif speed_up_enable and not decel_priority:
        delta_v = v_rel + 3 + (min(0, 40.0 - d) / 40.0) * 3
      else:
        delta_v = -3.0
    else:  # 后车比自己慢
      if not speed_up_enable or decel_priority:
        delta_v = v_rel - 3.0 if d < 10 else 0
      else:
        delta_v = max(0, v_rel + 3 + (min(0, 40.0 - d) / 40.0) * 3)
    return delta_v

  def compute_delta_v_for_front_rear(self, f_drel_mm, f_vrel, b_drel_mm, b_vrel, v_ego,
                                     speed_up_enable, decel_priority):
    """前后都有车：综合两个建议值"""
    delta_v_front = self.compute_delta_v_for_front(f_drel_mm, f_vrel, v_ego, speed_up_enable, decel_priority)
    delta_v_rear = self.compute_delta_v_for_rear(b_drel_mm, b_vrel, v_ego, speed_up_enable, decel_priority)

    if delta_v_rear < 0 and delta_v_front < 0:
      delta_v = min(delta_v_rear, delta_v_front)
    elif delta_v_rear > 0 and delta_v_front > 0:
      delta_v = max(delta_v_rear, delta_v_front)
    elif delta_v_rear == 0 and delta_v_front == 0:
      delta_v = 0
    elif delta_v_rear < 0 < delta_v_front:
      if f_drel_mm < b_drel_mm * 0.3 and speed_up_enable:
        delta_v = delta_v_front
      else:
        delta_v = delta_v_rear
    elif delta_v_front < 0 < delta_v_rear:
      if not speed_up_enable:
        delta_v = delta_v_front
      elif f_drel_mm < b_drel_mm * 0.3:
        delta_v = delta_v_rear
      else:
        delta_v = delta_v_front
    else:
      delta_v = 0
    return delta_v

  def get_radar_front_info(self, sm):
    """从 radarState 取左右前车的距离(mm)/相对速度"""
    lf_drel = lf_vrel = rf_drel = rf_vrel = None
    if sm.alive['radarState']:
      radar_state = sm['radarState']
      if (hasattr(radar_state, 'leadLeft') and radar_state.leadLeft
          and hasattr(radar_state.leadLeft, 'status') and radar_state.leadLeft.status):
        if hasattr(radar_state.leadLeft, 'dRel'):
          lf_drel = max(0, int(radar_state.leadLeft.dRel * 1000))
        if hasattr(radar_state.leadLeft, 'vRel'):
          lf_vrel = radar_state.leadLeft.vRel
      if (hasattr(radar_state, 'leadRight') and radar_state.leadRight
          and hasattr(radar_state.leadRight, 'status') and radar_state.leadRight.status):
        if hasattr(radar_state.leadRight, 'dRel'):
          rf_drel = max(0, int(radar_state.leadRight.dRel * 1000))
        if hasattr(radar_state.leadRight, 'vRel'):
          rf_vrel = radar_state.leadRight.vRel
    return lf_drel, lf_vrel, rf_drel, rf_vrel

  def update_auto_turn(self, v_ego_kph, sm, x_turn_info, x_dist_to_turn, check_steer=False):
    turn_speed = self.autoTurnControlSpeedTurn
    fork_speed = self.nRoadLimitSpeed
    stop_speed = 1
    turn_dist_for_speed = self.autoTurnControlTurnEnd * turn_speed / 3.6 # 5
    fork_dist_for_speed = self.autoTurnControlTurnEnd * fork_speed / 3.6 # 5
    stop_dist_for_speed = 5
    if self.roadcate > 1:
      fork_dist_offset = self.autoForkDistOffset
      start_fork_dist = np.interp(self.nRoadLimitSpeed, [30, 50, 100], [160, 200, 350]) + fork_dist_offset
      do_fork_dist = fork_dist_for_speed + self.autoDoForkBlinkerDist
      do_speed_decal_dist = fork_dist_for_speed + self.autoDoForkDecalDist
      auto_decel_rate = self.autoForkDecalRate
      decel_speed_min = self.autoForkSpeedMin
      do_fork_nav_dist = self.autoDoForkNavDist
      fork_speed_keep_time = self.autoKeepForkSpeed
    else:
      fork_dist_offset = self.autoForkDistOffsetH
      start_fork_dist = np.interp(self.nRoadLimitSpeed, [30, 50, 100], [160, 200, 350]) + fork_dist_offset
      do_fork_dist = fork_dist_for_speed + self.autoDoForkBlinkerDistH
      do_speed_decal_dist = fork_dist_for_speed + self.autoDoForkDecalDistH
      auto_decel_rate = self.autoForkDecalRateH
      decel_speed_min = self.autoForkSpeedMinH
      do_fork_nav_dist = self.autoDoForkNavDistH
      fork_speed_keep_time = self.autoKeepForkSpeedH

    #对两个fork距离进行限制
    if do_fork_nav_dist > 0:
      do_fork_dist = max(do_fork_dist, do_fork_nav_dist)

    #对变道和转弯距离作一个限制，不能比最大路口距离的80%还大
    max_dist = self.xDistToTurnMax*0.8
    if do_fork_dist > max_dist:
      do_fork_dist = max_dist
    if start_fork_dist > max_dist:
      start_fork_dist = max_dist

    start_turn_dist = np.interp(self.nTBTNextRoadWidth, [5, 10], [43, 60]) + self.autoTurnDistOffset
    turn_info_mapping = {
        1: {"type": "turn left", "speed": turn_speed, "dist": turn_dist_for_speed, "start": start_fork_dist},
        2: {"type": "turn right", "speed": turn_speed, "dist": turn_dist_for_speed, "start": start_fork_dist},
        5: {"type": "straight", "speed": turn_speed, "dist": turn_dist_for_speed, "start": start_turn_dist},
        3: {"type": "fork left", "speed": fork_speed, "dist": do_fork_dist, "start": start_fork_dist},
        4: {"type": "fork right", "speed": fork_speed, "dist": do_fork_dist, "start": start_fork_dist},
        6: {"type": "straight", "speed": fork_speed, "dist": fork_dist_for_speed, "start": start_fork_dist},
        7: {"type": "straight", "speed": stop_speed, "dist": stop_dist_for_speed, "start": 1000},
        8: {"type": "straight", "speed": stop_speed, "dist": stop_dist_for_speed, "start": 1000},
    }

    default_mapping = {"type": "none", "speed": 0, "dist": 0, "start": 1000}

    mapping = turn_info_mapping.get(x_turn_info, default_mapping)

    atc_type = mapping["type"]
    atc_speed = mapping["speed"]
    atc_dist = mapping["dist"] #这个距离主要是用来提前减速的距离
    atc_start_dist = mapping["start"]
    atc_type_org = atc_type
    atc_speed_org = atc_speed
    atc_bsd_adjust_enable = False
    atc_speed_up = 0
    atc_control = False
    delta_v = None
    speed_up_enable = True
    decel_priority = False

    #导航给出在转弯距离大于开始转弯距离时，进入准备阶段
    if x_dist_to_turn > atc_start_dist:
      atc_type += " prepare"
      if check_steer:
        self.atc_activate_count = min(0, self.atc_activate_count - 1)
    else:
      if check_steer:
        self.atc_activate_count = max(0, self.atc_activate_count + 1)

      if atc_type in ["turn left", "turn right"]:
        if x_dist_to_turn > start_turn_dist:
          atc_type = "atc left" if "left" in atc_type else "atc right" #类型为atc left/right只是进入转弯准备状态，并不是真的在执行转弯
          atc_bsd_adjust_enable = True
          decel_priority = True
        else:
          atc_control = True
      elif atc_type in ["fork left", "fork right"]: #说明x_dist_to_turn>do_fork_dist并且说明x_dist_to_turn <=atc_start_dist
        #atc_dist = do_speed_decal_dist #替换减速距离
        if (fork_dist_offset > 0) and (x_dist_to_turn > do_fork_dist): #设置了提前变道距离，并且剩余距离大于进入匝道口距离，则执行提前变道流程
          atc_type = "atc left" if "left" in atc_type else "atc right"
          atc_bsd_adjust_enable = True
          if x_dist_to_turn < 500: #小于500米时优先减速
            decel_priority = True
        elif (do_fork_nav_dist > 0) and (x_dist_to_turn <= do_fork_nav_dist): #设置了导航距离控制转弯后，如果距离小于设置值是立即变道
          atc_type += " now"
        #if x_dist_to_turn < do_speed_decal_dist and (0 <= self.roadcate <= 1 or "right" in atc_type): #距离路口的距离小于设定值时要开始减速了，因为到匝道口前nRoadLimitSpeed其实没有变，所以只能用这种方法进行减速
        if x_dist_to_turn < do_speed_decal_dist and "right" in atc_type: #距离右岔路路口的距离小于设定值时进行减速
          atc_bsd_adjust_enable = False
          if auto_decel_rate > 0 and check_steer: #设置了减速比率
            if atc_speed > decel_speed_min: #只有车速大于最小设定速度时才允许降速
              atc_speed = max(decel_speed_min, atc_speed*auto_decel_rate)
              self.atc_speed_decal = atc_speed #保存进匝道减速的目标速度
              self.fork_speed_keep_time = int(fork_speed_keep_time/DT_NAV) #重置保持时间
        # 如果上面的条件都不成立，则atc_type直接就是查表得到的类型，即atc_type = mapping["type"]

    #速度保持
    '''
    if check_steer:
      if self.atc_speed_decal > 0 and atc_type_org in ["fork left", "fork right"]:
        self.fork_speed_keep_time = max(-1, self.fork_speed_keep_time - 1)  # 保持速度的时间递减
        if self.fork_speed_keep_time > 0:
          atc_speed = min(atc_speed, self.atc_speed_decal) #保持之前的速度
        if self.fork_speed_keep_time == 0:
          self.atc_speed_decal = 0
      else:
        self.fork_speed_keep_time = -1
        self.atc_speed_decal = 0
    '''

    if self.autoTurnMapChange > 0 and check_steer:
      #print(f"x_dist_to_turn: {x_dist_to_turn}, atc_start_dist: {atc_start_dist}")
      #print(f"atc_activate_count: {self.atc_activate_count}")
      if self.atc_activate_count == 2:
        self.carrotCmdIndex += 100
        self.carrotCmd = "DISPLAY"
        self.carrotArg = "MAP"
      elif self.atc_activate_count == -50:
        self.carrotCmdIndex += 100
        self.carrotCmd = "DISPLAY"
        self.carrotArg = "ROAD"

    #处理在变道过程中，如果用户接管了方向盘，则退出变道
    if check_steer:
      if 0 <= x_dist_to_turn < atc_start_dist and atc_type in ["fork left", "fork right"]:
        if not self.atc_paused:
          steering_pressed = sm["carState"].steeringPressed
          steering_torque = sm["carState"].steeringTorque
          if steering_pressed and steering_torque < 0 and atc_type in ["fork left", "atc left"]:
            self.atc_paused = True
          elif steering_pressed and steering_torque > 0 and atc_type in ["fork right", "atc right"]:
            self.atc_paused = True
      else:
        self.atc_paused = False

      if self.atc_paused:
        atc_type += " canceled"
    # 处理在变道过程中，如果用户接管了方向盘，则退出变道

    # 状态数据
    carState = sm["carState"]
    meta = sm["modelV2"].meta
    v_cruise_kph = 250
    if hasattr(carState, 'vCruise'): #巡航速度
      v_cruise_kph = carState.vCruise
    if hasattr(carState, 'vEgoCluster'): #仪表速度
      v_ego_kph = carState.vEgoCluster * 3.6
    v_ego = v_ego_kph / 3.6
    radar_state = sm['radarState'] #前车状态
    if hasattr(radar_state, 'leadOne') and radar_state.leadOne and hasattr(radar_state.leadOne,'status') and radar_state.leadOne.status:
      lead_one = True
    else:
      lead_one = False

    #根据转弯或变道距离和减速率计算当前允许的最高速度
    atc_desired = 250
    if atc_speed > 0 and x_dist_to_turn > 0:
      decel = self.autoNaviSpeedDecelRate
      safe_sec = 2.0
      atc_desired = min(atc_desired, self.calculate_current_speed(x_dist_to_turn - atc_dist, atc_speed, safe_sec, decel))

    #保持进匝道前的速度
    if check_steer:
      if self.atc_speed_decal > 0 and self.fork_speed_keep_time > 0:
        self.fork_speed_keep_time = max(-1, self.fork_speed_keep_time - 1)  # 保持速度的时间递减
        if self.fork_speed_keep_time > 0:
          atc_desired = min(atc_desired, self.atc_speed_decal) #保持之前的速度
        if self.fork_speed_keep_time == 0:
          self.atc_speed_decal = 0
      else:
        self.fork_speed_keep_time = -1
        self.atc_speed_decal = 0

    # ==========================================================
    # 盲区受阻标志
    atc_left_bsd = True if (meta.atcBsd == 1) else False
    atc_right_bsd = True if (meta.atcBsd == 2) else False
    atc_left_right_bsd = atc_left_bsd or atc_right_bsd

    driver_left_bsd = True if (meta.atcBsd == 4) else False
    driver_right_bsd = True if (meta.atcBsd == 5) else False
    driver_left_right_bsd = driver_left_bsd or driver_right_bsd

    if check_steer and ((atc_bsd_adjust_enable and atc_left_right_bsd) or (not atc_bsd_adjust_enable and not atc_control and driver_left_right_bsd)):  # 允许自动加减速
      if self.lidar_rvalid and self.lidar_lvalid:  #有激光雷达
        #计算理论巡航速度
        if self.active_carrot >= 2:  # 开了导航
          min_desire_speed_kph = min(v_cruise_kph, self.nRoadLimitSpeed, atc_desired)
          print(f"min_desire_speed {min_desire_speed_kph:.1f} km/h, road_limit {self.nRoadLimitSpeed:.1f} km/h")
        else:
          min_desire_speed_kph = min(v_cruise_kph, atc_desired)
          print(f"min_desire_speed {min_desire_speed_kph:.1f} km/h, active_carrot {self.active_carrot}")
        if 150 > min_desire_speed_kph > (v_ego_kph + 2) and lead_one:  # 有前车，巡航速度有效，当前速度比巡航速度小2，说明无法进行加速
          speed_up_enable = False

        # 获取原车雷达数据
        radar_lf_drel, radar_lf_vrel, radar_rf_drel, radar_rf_vrel = self.get_radar_front_info(sm)

        left_bsd = (True if "left" in atc_type else False) if atc_left_right_bsd else (True if driver_left_bsd else False)
        if left_bsd:  # 左变道受阻
          print("======================================")
          if radar_lf_drel is not None and radar_lf_vrel is not None:
            self.lf_drel = radar_lf_drel
            self.lf_vrel = radar_lf_vrel
            print(f"radar: lf_drel {self.lf_drel * 0.001:.1f} m, lf_vrel {self.lf_vrel*3.6:.1f} km/h")
          if self.lf_drel is not None and self.lf_vrel is not None and self.lb_drel is not None and self.lb_vrel is not None:  # 前后均有车
            delta_v = self.compute_delta_v_for_front_rear(self.lf_drel, self.lf_vrel, self.lb_drel, self.lb_vrel, v_ego, speed_up_enable, decel_priority)
            print(f"lf_drel {self.lf_drel*0.001:.1f} m, lf_vrel {self.lf_vrel*3.6:.1f} km/h, lb_drel {self.lb_drel*0.001:.1f} m, lb_vrel {self.lb_vrel*3.6:.1f} km/h")
          elif self.lf_drel is not None and self.lf_vrel is not None:  # 前方有车
            if (v_ego + self.lf_vrel) > 2: #目标为非静止车辆或者非对向车辆
              delta_v = self.compute_delta_v_for_front(self.lf_drel, self.lf_vrel, v_ego, speed_up_enable, decel_priority)
              print(f"lf_drel {self.lf_drel*0.001:.1f} m, lf_vrel {self.lf_vrel*3.6:.1f} km/h")
            else:
              print(f"lf_vrel({self.lf_vrel:.1f}) too large, v_ego({v_ego:.1f})")
          elif self.lb_drel is not None and self.lb_vrel is not None:  # 后方有车
            if (v_ego + self.lb_vrel) > 2:  # 目标为非静止车辆或者非对向车辆
              delta_v = self.compute_delta_v_for_rear(self.lb_drel, self.lb_vrel, v_ego, speed_up_enable, decel_priority)
              print(f"lb_drel {self.lb_drel*0.001:.1f} m, lb_vrel {self.lb_vrel*3.6:.1f} km/h")
            else:
              print(f"lb_vrel({self.lb_vrel:.1f}) too large, v_ego({v_ego:.1f})")
        else:  # 右变道受阻
          print("======================================")
          if radar_rf_drel is not None and radar_rf_vrel is not None:
            self.rf_drel = radar_rf_drel
            self.rf_vrel = radar_rf_vrel
            print(f"radar: rf_drel {self.rf_drel * 0.001:.1f} m, rf_vrel {self.rf_vrel*3.6:.1f} m/h")
          if self.rf_drel is not None and self.rf_vrel is not None and self.rb_drel is not None and self.rb_vrel is not None:  # 前后均有车
            delta_v = self.compute_delta_v_for_front_rear(self.rf_drel, self.rf_vrel, self.rb_drel, self.rb_vrel, v_ego, speed_up_enable, decel_priority)
            print(f"rf_drel {self.rf_drel*0.001:.1f} m, rf_vrel {self.rf_vrel*3.6:.1f} km/h, rb_drel {self.rb_drel*0.001:.1f} m, rb_vrel {self.rb_vrel*3.6:.1f} km/h")
          elif self.rf_drel is not None and self.rf_vrel is not None:  # 前方有车，后方无车
            if (v_ego + self.rf_vrel) > 2:  # 目标为非静止车辆或者非对向车辆
              delta_v = self.compute_delta_v_for_front(self.rf_drel, self.rf_vrel, v_ego, speed_up_enable, decel_priority)
              print(f"rf_drel {self.rf_drel*0.001:.1f} m, rf_vrel {self.rf_vrel*3.6:.1f} km/h")
            else:
              print(f"rf_vrel({self.rf_vrel:.1f}) too large, v_ego({v_ego:.1f})")
          elif self.rb_drel is not None and self.rb_vrel is not None:  # 前方无车，后方有车
            if (v_ego + self.rb_vrel) > 2:  # 目标为非静止车辆或者非对向车辆
              delta_v = self.compute_delta_v_for_rear(self.rb_drel, self.rb_vrel, v_ego, speed_up_enable, decel_priority)
              print(f"rb_drel {self.rb_drel*0.001:.1f} m, rb_vrel {self.rb_vrel*3.6:.1f} km/h")
            else:
              print(f"rb_vrel({self.rb_vrel:.1f}) too large, v_ego({v_ego:.1f})")

        if delta_v is not None:
          print("======================================")
          delta_v *= 3.6  # 换成km/h
          print(f"delta_v {delta_v:.1f} km/h, v_cruise {v_cruise_kph:.1f}km/h, lead {lead_one}")
          print(f"atc_desired {atc_desired:.1f} km/h, v_ego_kph {v_ego_kph:.1f} km/h")
          # 限制范围
          if self.active_carrot >= 2: #开了导航
            speed_max = min(140., self.nRoadLimitSpeed * np.interp(self.nRoadLimitSpeed, [30, 60, 100, 120], [2.0, 1.4, 1.3, 1.17]))
            speed_min = max(15., self.nRoadLimitSpeed * np.interp(self.nRoadLimitSpeed, [30, 60, 100, 120], [0.5, 0.6, 0.65, 0.65]))
          elif self.roadcate == 1 or self.roadcate == 0: #高速
            speed_max = 140
            speed_min = 60
          else: #公路
            speed_max = 85
            speed_min = 25
          print(f"max speed {speed_max:.1f} km/h, min speed {speed_min:.1f} km/h")
          # 初始化当前速度状态
          if self.atc_speed_delta is None:
            self.atc_speed_delta = 0
            self.bsd_v_ego_kph = v_ego_kph #保存原始速度
          # 限制每次循环增量(要求2秒内加减速到位)
          #max_delta = ACCEL_LIMIT * DT_NAV
          #delta_v_applied = np.clip(delta_v, -max_delta, max_delta)
          delta_v_applied = delta_v*DT_NAV/2
          print(f"delta_v step {delta_v_applied:.1f} km/h, org v_ego_kph {self.bsd_v_ego_kph:.1f} km/h")
          # 限制最大的加减速的量 和 最终请求速度
          self.atc_speed_delta = np.clip(self.atc_speed_delta + delta_v_applied, -abs(delta_v), abs(delta_v))
          atc_desired = np.clip(self.atc_speed_delta + self.bsd_v_ego_kph, speed_min, speed_max)
          print(f"final atc_desired {atc_desired:.1f} km/h, total delta {self.atc_speed_delta:.1f} km/h")
          if self.atc_speed_delta > 0:
            atc_speed_up = 1 if atc_left_right_bsd else 2
            self.bsd_speed_keep_time = int(2 / DT_NAV)
          else:
            self.bsd_speed_keep_time = 0 #减速的不需要保持时间
          self.atc_speed_delta_new = None
      # ==========================================================

    #清空atc_speed偏差值
    if check_steer and (delta_v is None):
      if self.atc_speed_delta is not None and self.bsd_v_ego_kph is not None: #恢复叠加的加减速值（避免突然变化）
        #重新计算实际已经执行了的加减速值
        if self.atc_speed_delta_new is None:
          self.atc_speed_delta_new = self.bsd_v_ego_kph - v_ego_kph
          self.atc_speed_delta = self.atc_speed_delta_new

        self.bsd_speed_keep_time = max(-1, self.bsd_speed_keep_time - 1) #保持时间计数
        if self.bsd_speed_keep_time >= 0:
          atc_desired = self.bsd_v_ego_kph + self.atc_speed_delta
          if self.atc_speed_delta > 0:
            atc_speed_up = 1
          print("==============keep================")
          print(f"final atc_desired {atc_desired:.1f} km/h, total delta {self.atc_speed_delta:.1f} km/h, tick {self.bsd_speed_keep_time}")
        elif self.atc_speed_delta > 0: #之前是进行的提速，现在逐步恢复回原速度
          print("==============restore================")
          if self.active_carrot >= 2:  # 开了导航
            min_desire_speed_kph = min(v_cruise_kph, self.nRoadLimitSpeed, atc_desired)
            print(f"min_desire_speed {min_desire_speed_kph:.1f} km/h, road_limit {self.nRoadLimitSpeed:.1f} km/h")
          else:
            min_desire_speed_kph = min(v_cruise_kph, atc_desired)
            print(f"min_desire_speed {min_desire_speed_kph:.1f} km/h, active_carrot {self.active_carrot}")
          v_ego_restore = min(self.bsd_v_ego_kph, min_desire_speed_kph) #要还原的速度
          if self.atc_speed_delta > 0:
            max_delta = RESTORE_DOWN_ACCEL_LIMIT * DT_NAV
          else:
            max_delta = RESTORE_UP_ACCEL_LIMIT * DT_NAV
          if self.atc_speed_delta > 0 and self.atc_speed_delta > max_delta:
            self.atc_speed_delta -= max_delta
          elif self.atc_speed_delta < 0 and self.atc_speed_delta < -max_delta:
            self.atc_speed_delta += max_delta
          else:
            self.atc_speed_delta = 0

          print(f"v_ego_restore {v_ego_restore:.1f} km/h, v_ego org {self.bsd_v_ego_kph:.1f} km/h")

          if self.atc_speed_delta == 0:
            self.atc_speed_delta = None
            self.bsd_v_ego_kph = None
            self.atc_speed_delta_new = None
            print("Clear self.atc_speed_delta")
          else:
            atc_desired = np.clip(self.atc_speed_delta + v_ego_restore, 25, 120)
            if self.atc_speed_delta > 0:
              atc_speed_up = 1
            print(f"restore atc_desired {atc_desired:.1f} km/h, total delta {self.atc_speed_delta:.1f} km/h")
        else: #之前是减速，现在直接一步恢复到位
          self.atc_speed_delta = None
          self.bsd_v_ego_kph = None
          self.atc_speed_delta_new = None
          print("Clear self.atc_speed_delta")
      elif self.atc_speed_delta is not None or self.bsd_v_ego_kph is not None:
        self.atc_speed_delta = None
        self.bsd_v_ego_kph = None
        self.atc_speed_delta_new = None
        print("Clear self.atc_speed_delta")

    if (self.showDebugLog & 1) > 0 and check_steer:
      debugText = (f"***atc info: type=({x_turn_info}){atc_type_org},{atc_type},desire_speed={atc_desired:.1f},xdist={x_dist_to_turn:.1f},max_xdist={self.xDistToTurnMax:.1f}(cnt:{self.xDistToTurnMaxCnt})," +
                   f"start_dist={atc_start_dist:.1f},atc_dist={atc_dist:.1f},fork_dist={do_fork_dist:.1f}," +
                   f"[fork_dist_offset={fork_dist_offset:.1f},nav_fork_dist={do_fork_nav_dist:.1f},dec_dist={do_speed_decal_dist:.1f}]," +
                   f"atc_speed={atc_speed_org:.1f},{atc_speed:.1f},fork keep:{self.fork_speed_keep_time:.1f}s,{self.atc_speed_decal:.1f}km/h,paused={self.atc_paused}"
                   )
      print(debugText)

    return atc_desired, atc_type, atc_speed, atc_dist, atc_speed_up

  def update_nav_instruction(self, sm):
    # A KISA/backup refresh is authoritative for this cycle.  Clear the prior
    # app turn before validating the replacement so an invalid packet cannot
    # keep publishing stale carrotMan control fields.
    self.xTurnInfo = self.xTurnInfoNext = -1
    self.xDistToTurn = self.xDistToTurnNext = 0
    if sm.alive['navInstruction'] and sm.valid['navInstruction']:
      msg_nav = sm['navInstruction']
      # Validate before changing any fallback fields or converting floats to Int32.
      if not all(math.isfinite(x) and -(2**31) <= x < 2**31 for x in
                 (msg_nav.maneuverDistance, msg_nav.distanceRemaining, msg_nav.timeRemaining, msg_nav.speedLimit * CV.MS_TO_KPH)):
        return None

      self.nGoPosDist = int(msg_nav.distanceRemaining)
      self.nGoPosTime = int(msg_nav.timeRemaining)
      if self.active_kisa_count <= 0 and msg_nav.speedLimit > 0:
        self.nRoadLimitSpeed = max(30, round(msg_nav.speedLimit * CV.MS_TO_KPH))
      self.xDistToTurn = int(msg_nav.maneuverDistance)
      self.szTBTMainText = msg_nav.maneuverPrimaryText
      self.xTurnInfo = -1
      for key, value in nav_type_mapping.items():
        if value[0] == msg_nav.maneuverType and value[1] == msg_nav.maneuverModifier:
          # A display-only notification has no numeric turn code.
          self.xTurnInfo = value[2] if value[2] is not None else -1
          break

      self.debugText = f"{self.nRoadLimitSpeed if self.is_metric else self.nRoadLimitSpeed * CV.KPH_TO_MPH:.0f},{msg_nav.maneuverType},{msg_nav.maneuverModifier} "
      return msg_nav
    return None

  def update_kisa(self, data):
    self._kisa_until = time.monotonic() + KISA_TICKS / NAV_HZ
    self.active_kisa_count = KISA_TICKS
    if "kisawazecurrentspd" in data:
      pass
    if "kisawazeroadspdlimit" in data:
      road_limit_speed = data["kisawazeroadspdlimit"]
      if road_limit_speed > 0:
        print(f"kisawazeroadspdlimit: {road_limit_speed} km/h")
        if not self.is_metric:
          road_limit_speed *= CV.MPH_TO_KPH
        self.nRoadLimitSpeed = road_limit_speed
    if "kisawazealert" in data:
      pass
    if "kisawazeendalert" in data:
      pass
    if "kisawazeroadname" in data:
      print(f"kisawazeroadname: {data['kisawazeroadname']}")
      self.szPosRoadName = data["kisawazeroadname"]
    if "kisawazereportid" in data and "kisawazealertdist" in data:
      id_str = data["kisawazereportid"]
      dist_str = data["kisawazealertdist"].lower()
      import re
      match = re.search(r'(\d+)', dist_str)
      distance = int(match.group(1)) if match else 0
      if not self.is_metric:
        distance = int(distance * 0.3048)
      print(f"{id_str}: {distance} m")
      xSpdType = -1
      if 'camera' in id_str:
        xSpdType = 101    # 101: waze speed cam, 100: police
      elif 'police' in id_str:
        xSpdType = 100

      if xSpdType >= 0:
        offset = 5 if self.is_metric else 5 * CV.MPH_TO_KPH
        self.xSpdLimit = self.nRoadLimitSpeed + offset

        self.xSpdDist = distance
        self.xSpdType =xSpdType

  def update_navi(self, remote_ip, sm, pm, vturn_speed, coords, distances, route_speed, gps_service):

    self.debugText = ""
    self.update_params()
    if sm.alive['carState'] and sm.alive['selfdriveState']:
      CS = sm['carState']
      v_ego = CS.vEgo
      v_ego_kph = v_ego * 3.6
      distanceTraveled = sm['selfdriveState'].distanceTraveled
      delta_dist = distanceTraveled - self.totalDistance
      self.totalDistance = distanceTraveled
      if CS.speedLimit > 0 and self.active_carrot <= 1:
        self.nRoadLimitSpeed = CS.speedLimit
    else:
      v_ego = v_ego_kph = 0
      delta_dist = 0
      CS = None

    road_speed_limit_changed = True if self.nRoadLimitSpeed != self.nRoadLimitSpeed_last else False
    self.nRoadLimitSpeed_last = self.nRoadLimitSpeed
    #self.bearing = self.nPosAngle #self._update_gps(v_ego, sm)
    self.bearing = self._update_gps(v_ego, sm, gps_service)

    self.xSpdDist = max(self.xSpdDist - delta_dist, -1000)
    # Discarding missed ticks must not prolong old inputs after a worker stall.
    # Preserve normal tick expiry and independent refreshes during the stall.
    now = time.monotonic()
    self.active_count = max(self.active_count - 1, 0) if now < self._app_until else 0
    self.active_sdi_count = max(self.active_sdi_count - 1, 0) if now < self._sdi_until else 0
    self.active_kisa_count = max(self.active_kisa_count - 1, 0) if now < self._kisa_until else 0
    if self.active_kisa_count > 0:
      self.active_carrot = 2

    elif self.active_count > 0:
      self.active_carrot = 2 if self.active_sdi_count > 0 else 1
    else:
      self.active_carrot = 0

    road_limit = self.nRoadLimitSpeed
    if self.autoRoadSpeedLimitOffset >= 0 and self.active_carrot >= 2:
      if road_limit >= 30:
        road_speed_limit_offset = self.autoRoadSpeedLimitOffset
        if not self.is_metric:
          road_speed_limit_offset *= CV.KPH_TO_MPH
        limit_speed = road_limit + road_speed_limit_offset
      else:
        # Below the offset threshold keep the existing cap (including 20–29 km/h).
        # Never leave the road candidate unbound and abort both publications.
        limit_speed = apply_navigation_speed_cap(200, road_limit, True)
    else:
      limit_speed = 200

    if self.active_carrot <= 1:
      self.xSpdType = self.navType = self.xTurnInfo = self.xTurnInfoNext = -1
      self.nSdiType = self.nSdiBlockType = self.nSdiPlusBlockType = -1
      self.roadcate = 8
      self.nGoPosDist = 0
    fallback = display = None
    sample = self._app_turn
    if self.active_carrot <= 1 or self.active_kisa_count > 0:
      self._applied_turn = None
      self._superseded_turn = sample
      fallback = self.update_nav_instruction(sm)
    else:
      display = self._consume_turn(sample, now, delta_dist)

    if self.xSpdType < 0 or (self.xSpdType not in [100,101] and self.xSpdDist <= 0) or (self.xSpdType in [100,101] and self.xSpdDist < -250):
      self.xSpdType = -1
      self.xSpdDist = self.xSpdLimit = 0
    if self.xTurnInfo < 0 or self.xDistToTurn < -50:
      self.xDistToTurn = 0
      self.xTurnInfo = -1
      self.xDistToTurnNext = 0
      self.xTurnInfoNext = -1

    sdi_speed = 250
    hda_active = False
    ### 과속카메라, 사고방지턱
    if (self.xSpdDist > 0 or self.xSpdType in [100, 101]) and self.active_carrot > 0:
      safe_sec = self.autoNaviSpeedBumpTime if self.xSpdType == 22 else self.autoNaviSpeedCtrlEnd
      decel = self.autoNaviSpeedDecelRate
      sdi_speed = min(sdi_speed, self.calculate_current_speed(self.xSpdDist, self.xSpdLimit, safe_sec, decel))
      self.active_carrot = 5 if self.xSpdType == 22 else 3
      if self.xSpdType == 4 or (self.xSpdType in [100, 101] and self.xSpdDist <= 0):
        sdi_speed = self.xSpdLimit
        self.active_carrot = 4
    elif CS is not None and CS.speedLimit > 0 and CS.speedLimitDistance > 0:
      sdi_speed = min(sdi_speed,
                      self.calculate_current_speed(CS.speedLimitDistance,
                                                   CS.speedLimit * self.autoNaviSpeedSafetyFactor,
                                                   self.autoNaviSpeedCtrlEnd,
                                                   self.autoNaviSpeedDecelRate))
      #self.active_carrot = 6
      hda_active = True

    #print(f"sdi_speed: {sdi_speed}, hda_active: {hda_active}, xSpdType: {self.xSpdType}, xSpdDist: {self.xSpdDist}, active_carrot: {self.active_carrot}, v_ego_kph: {v_ego_kph}, nRoadLimitSpeed: {self.nRoadLimitSpeed}")
    ### TBT 속도제어
    atc_desired, self.atcType, self.atcSpeed, self.atcDist, atc_speed_up = self.update_auto_turn(v_ego*3.6, sm, self.xTurnInfo, self.xDistToTurn, True)
    atc_desired_next, _, _, _, _ = self.update_auto_turn(v_ego*3.6, sm, self.xTurnInfoNext, self.xDistToTurnNext, False)

    if self.nSdiType  >= 0: # or self.active_carrot > 0:
      pass
      # self.debugText = (
      #   f"Atc:{atc_desired:.1f}," +
      #   f"{self.xTurnInfo}:{self.xDistToTurn:.1f}, " +
      #   f"I({self.nTBTNextRoadWidth},{self.roadcate}) " +
      #   f"Atc2:{atc_desired_next:.1f}," +
      #   f"{self.xTurnInfoNext},{self.xDistToTurnNext:.1f}"
      # )
      #self.debugText = "" #f" {self.nSdiType}/{self.nSdiSpeedLimit}/{self.nSdiDist},BLOCK:{self.nSdiBlockType}/{self.nSdiBlockSpeed}/{self.nSdiBlockDist}, PLUS:{self.nSdiPlusType}/{self.nSdiPlusSpeedLimit}/{self.nSdiPlusDist}"
    #elif self.nGoPosDist > 0 and self.active_carrot > 1:
    #  self.debugText = " 目的地:{:.1f}km/{:.1f}分钟 剩余".format(self.nGoPosDist/1000., self.nGoPosTime / 60)
    else:
      #self.debugText = ""
      pass

    if self.autoTurnControl not in [2, 3] and atc_speed_up != 2:    # auto turn speed control
      atc_desired = atc_desired_next = 250
      atc_speed_up = 0

    proposed_atc = self.atcType
    if self.autoTurnControl not in [1,2]:    # auto turn control
      self.atcType = "none"
      if atc_speed_up == 1:
        atc_speed_up = 0

    # Transition-only observations: distinguish a zero distance cap from a disabled
    # feature or an unavailable source. Never print road names or coordinates.
    state = (self.autoTurnControl, proposed_atc, self.atcType, self.active_carrot >= 2 and road_limit < 30,
             self.position_source, self.position_estimated, self.position_has_heading)
    if state != self._last_nav_state:
      self._last_nav_state = state
      print(f"navigation state t={now:.3f} mode={self.autoTurnControl} proposed={proposed_atc!r} "
            f"out={self.atcType!r} max_m={self.xDistToTurnMax} road={road_limit} offset={self.autoRoadSpeedLimitOffset} "
            f"position={self.position_source} estimated={self.position_estimated} heading_known={self.position_has_heading}")

    # 临时提高道路限速（ATC-BSD 加速时）
    if (atc_speed_up == 1 or atc_speed_up == 2) and atc_desired < 150:
      if limit_speed < 150:
        limit_speed = max(limit_speed, atc_desired)
      else:
        limit_speed = atc_desired


    speed_n_sources = [
      (atc_desired, "atc"),
      (atc_desired_next, "atc2"),
      (sdi_speed, "hda" if hda_active else "bump" if self.xSpdType == 22 else "section" if self.xSpdType == 4 else "police" if self.xSpdType == 100 else "waze" if self.xSpdType == 101 else "cam"),
      (limit_speed, "road"),
    ]
    if self.turnSpeedControlMode in [1,2]:
      speed_n_sources.append((max(abs(vturn_speed), self.autoCurveSpeedLowerLimit), "vturn"))

    route_speed = max(route_speed * self.mapTurnSpeedFactor, self.autoCurveSpeedLowerLimit)
    if self.turnSpeedControlMode == 2:
      if -500 < self.xDistToTurn < 500:
        speed_n_sources.append((route_speed, "route"))
    elif self.turnSpeedControlMode in [3, 4]:
      speed_n_sources.append((route_speed, "route"))
      #speed_n_sources.append((self.calculate_current_speed(dist, speed * self.mapTurnSpeedFactor, 0, 1.2), "route"))

    model_turn_speed = max(sm['modelV2'].meta.modelTurnSpeed, self.autoCurveSpeedLowerLimit)
    if model_turn_speed < 200 and abs(vturn_speed) < 120:
      speed_n_sources.append((model_turn_speed, "model"))

    desired_speed, source = min(speed_n_sources, key=lambda x: x[0])
    desired_speed = apply_navigation_speed_cap(
      desired_speed, self.nRoadLimitSpeed, self.active_carrot >= 2)

    if CS is not None:
      if source != self.source_last:
        self.gas_override_speed = 0
        self.gas_pressed_state = CS.gasPressed
      if CS.vEgo < 0.1 or desired_speed > 150 or source in ["cam", "section", "police"] or CS.brakePressed or road_speed_limit_changed:
        self.gas_override_speed = 0
      elif CS.gasPressed and not self.gas_pressed_state:
        self.gas_override_speed = max(v_ego_kph, self.gas_override_speed)
      else:
        self.gas_pressed_state = False
      self.source_last = source

      if desired_speed < self.gas_override_speed:
        source = "gas"
        desired_speed = self.gas_override_speed

      # The accelerator override is applied after source selection. Reapply
      # the navigation cap here so a manual throttle bump cannot lift the
      # command back above the route speed limit.
      if self.active_carrot >= 2:
        desired_speed = apply_navigation_speed_cap(
          desired_speed, self.nRoadLimitSpeed, True)

      self.debugText += f"route={route_speed:.1f}"#f"desired={desired_speed:.1f},{source},g={self.gas_override_speed:.0f}"

    left_spd_sec = 100
    left_tbt_sec = 100
    if self.autoNaviCountDownMode > 0:
      if self.xSpdType == 22 and self.autoNaviCountDownMode == 1: # speed bump
        pass
      else:
        if self.xSpdDist > 0:
          left_spd_sec = min(self.left_spd_sec, int(max(self.xSpdDist - v_ego, 1) / max(1, v_ego) + 0.5))

      if self.xDistToTurn > 0:
        left_tbt_sec = min(self.left_tbt_sec, int(max(self.xDistToTurn - v_ego, 1) / max(1, v_ego) + 0.5))

    self.left_spd_sec = left_spd_sec
    self.left_tbt_sec = left_tbt_sec

    left_sec = min(left_spd_sec, left_tbt_sec)

    if left_sec > 11:
      self.left_sec = 100
      self.max_left_sec = 100
    else:
      self.sdi_inform = True if source in ["cam", "hda"] else False
      self.max_left_sec = min(11, max(6, int(v_ego_kph/10) + 1))

    if left_sec != self.left_sec:
      if left_sec == self.max_left_sec and self.sdi_inform:
        self.carrot_left_sec = 11
      elif 1 <= left_sec < self.max_left_sec:
        self.carrot_left_sec = left_sec
      elif left_sec == 0 and self.left_sec == 1:
        self.carrot_left_sec = left_sec

      self.left_sec = left_sec


    self._update_cmd()
    msg = messaging.new_message('carrotMan')
    msg.valid = True
    msg.carrotMan.activeCarrot = self.active_carrot
    msg.carrotMan.nRoadLimitSpeed = int(self.nRoadLimitSpeed)
    msg.carrotMan.remote = remote_ip
    msg.carrotMan.xSpdType = int(self.xSpdType)
    msg.carrotMan.xSpdLimit = int(self.xSpdLimit)
    msg.carrotMan.xSpdDist = int(self.xSpdDist)
    msg.carrotMan.xSpdCountDown = int(left_spd_sec)
    msg.carrotMan.xTurnInfo = int(self.xTurnInfo)
    msg.carrotMan.xDistToTurn = int(self.xDistToTurn)
    # Existing diagnostic fields: publish the actual inputs, never synthesize a turn distance.
    msg.carrotMan.xDistToTurnMax = int(self.xDistToTurnMax)
    msg.carrotMan.xDistToTurnMaxCnt = int(self.xDistToTurnMaxCnt)
    msg.carrotMan.xTurnCountDown = int(left_tbt_sec)
    msg.carrotMan.atcType = self.atcType
    msg.carrotMan.vTurnSpeed = int(vturn_speed)
    msg.carrotMan.szPosRoadName = self.szPosRoadName + self.debugText
    msg.carrotMan.szTBTMainText = self.szTBTMainText
    msg.carrotMan.desiredSpeed = int(desired_speed)
    msg.carrotMan.desiredSource = source
    msg.carrotMan.carrotCmdIndex = int(self.carrotCmdIndex)
    msg.carrotMan.carrotCmd = self.carrotCmd
    msg.carrotMan.carrotArg = self.carrotArg
    # 哪吒 OP 助手：盲区位图（bit0 雷达 / bit1 摄像头 / bit2 车身侧面 / bit3 实线）
    msg.carrotMan.leftBlind = int(
      (8 if self.left_lane else 0) +
      (4 if self.lidar_car_lblind else 0) +
      (2 if self.left_blind else 0) +
      (1 if self.lidar_lblind else 0))
    msg.carrotMan.rightBlind = int(
      (8 if self.right_lane else 0) +
      (4 if self.lidar_car_rblind else 0) +
      (2 if self.right_blind else 0) +
      (1 if self.lidar_rblind else 0))
    msg.carrotMan.extBlinker = int(self.ext_blinker)
    msg.carrotMan.extState = int(self.ext_state)
    msg.carrotMan.trafficState = self.traffic_state

    msg.carrotMan.xPosSpeed = float(v_ego_kph)
    msg.carrotMan.xPosAngle = float(self.bearing)
    msg.carrotMan.xPosLat = float(self.vpPosPointLat)
    msg.carrotMan.xPosLon = float(self.vpPosPointLon)

    msg.carrotMan.nGoPosDist = self.nGoPosDist
    msg.carrotMan.nGoPosTime = self.nGoPosTime
    msg.carrotMan.szSdiDescr = self._get_sdi_descr(-1 if self.nSdiType == 0 and self.nSdiDist == 0 else self.nSdiType)

    #coords_str = ";".join([f"{x},{y}" for x, y in coords])
    coords_str = ";".join([f"{x:.2f},{y:.2f},{d:.2f}" for (x, y), d in zip(coords, distances, strict=False)])
    msg.carrotMan.naviPaths = coords_str

    msg.carrotMan.leftSec = int(self.carrot_left_sec)
    pm.send('carrotMan', msg)

    inst = messaging.new_message('navInstructionCarrot')
    if self.active_carrot > 1 and self.active_kisa_count <= 0:
      # One packet snapshot, not fields from two different receiver updates.
      if display is not None and sample is self._app_turn and 0 <= time.monotonic() - display[0] < DISPLAY_TTL_S:
        inst.navInstructionCarrot = display[1]
        instruction = inst.navInstructionCarrot
        if msg.carrotMan.xTurnInfo > 0:
          # Use the same distance as this cycle's publication. A real zero from
          # the app must not inherit a positive value from the previous turn.
          distance = max(0., min(instruction.maneuverDistance, msg.carrotMan.xDistToTurn))
          instruction.maneuverDistance = distance
          instruction.allManeuvers[0].distance = distance
          inst.valid = True
        elif instruction.maneuverType == "notification" or sample.distance == 0:
          # Notifications and explicit zero metres are display-only.
          inst.valid = True
    elif fallback is not None and fallback.maneuverType not in ('', 'invalid'):
      inst.navInstructionCarrot = fallback
      inst.valid = True

    pm.send('navInstructionCarrot', inst)

  def _app_instruction(self, received_at):
    """Display only. Neither this snapshot nor its receipt age drives ATC."""
    kind, modifier, _ = nav_type_mapping.get(self.nTBTTurnType, ('', '', None))
    if not kind or self.nTBTDist < 0:
      return None
    distance = float(self.nTBTDist)
    steps = [dict(distance=distance, type=kind, modifier=modifier)]
    next_kind, next_modifier, _ = nav_type_mapping.get(self.nTBTTurnTypeNext, ('', '', None))
    if next_kind and self.nTBTDistNext > 0 and self.nTBTDistNext >= self.nTBTDist:
      steps.append(dict(distance=float(self.nTBTDistNext), type=next_kind, modifier=next_modifier))
    text = self.szNearDirName if isinstance(self.szNearDirName, str) else ''
    if isinstance(self.szFarDirName, str) and self.szFarDirName:
      text += f'[{self.szFarDirName}]'
    return received_at, dict(distanceRemaining=self.nGoPosDist, timeRemaining=self.nGoPosTime,
                             timeRemainingTypical=self.nGoPosTime, speedLimit=max(self.nRoadLimitSpeed, 0) / 3.6,
                             maneuverType=kind, maneuverModifier=modifier, maneuverDistance=distance,
                             maneuverPrimaryText=self._app_turn_text, maneuverSecondaryText=text, allManeuvers=steps)

  def _update_system_time(self, epoch_time_remote, timezone_remote):
    # Deprecated: update() no longer calls this. Kept hardened so that
    # re-enabling it cannot resurrect the shell-injection path.
    epoch = _safe_epoch(epoch_time_remote)
    zone = _safe_timezone(timezone_remote)
    if epoch is None or zone is None:
      print(f"_update_system_time: rejected epoch={epoch_time_remote!r} tz={timezone_remote!r}")
      return
    epoch_time_offset = epoch - int(time.time())
    print(f"epoch_time_offset = {epoch_time_offset}")
    if abs(epoch_time_offset) > 60:
      subprocess.run(["sudo", "timedatectl", "set-timezone",
                      os.path.relpath(zone, os.path.realpath(_TZ_ROOT))], check=False)
      formatted_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(epoch))
      print(f"Setting system time to: {formatted_time}")
      subprocess.run(["sudo", "date", "-s", formatted_time],
                     env={**os.environ, 'TZ': 'UTC'}, check=False)

  def set_time(self, epoch_time, timezone):
    import datetime
    epoch = _safe_epoch(epoch_time)
    zoneinfo_path = _safe_timezone(timezone)
    if epoch is None or zoneinfo_path is None:
      print(f"set_time: rejected epoch={epoch_time!r} tz={timezone!r}")
      return
    zone_name = os.path.relpath(zoneinfo_path, os.path.realpath(_TZ_ROOT))
    new_time = datetime.datetime.utcfromtimestamp(epoch)
    localtime_path = "/data/etc/localtime"

    no_timezone = False
    try:
      if os.path.getsize(localtime_path) == 0:
        no_timezone = True
    except (FileNotFoundError, OSError):
      no_timezone = True

    diff = datetime.datetime.utcnow() - new_time
    if abs(diff) < datetime.timedelta(seconds=10) and not no_timezone:
      #print(f"Time diff too small: {diff}")
      return

    print(f"Setting time to {new_time}, diff={diff}")
    if os.path.exists(localtime_path) or os.path.islink(localtime_path):
        try:
            subprocess.run(["sudo", "rm", "-f", localtime_path], check=True)
            print(f"Removed existing file or link: {localtime_path}")
        except subprocess.CalledProcessError as e:
            print(f"Error removing {localtime_path}: {e}")
            return
    try:
        subprocess.run(["sudo", "ln", "-s", zoneinfo_path, localtime_path], check=True)
        print(f"Timezone successfully set to: {zone_name}")
    except subprocess.CalledProcessError as e:
        print(f"Failed to set timezone to {zone_name}: {e}")


    try:
      subprocess.run(["date", "-s", str(new_time)],
                     env={**os.environ, 'TZ': 'UTC'}, check=True)
    except subprocess.CalledProcessError:
      print("timed.failed_setting_time")

  def update(self, json):
    if not isinstance(json, dict):
      return
    try:
      self._receive_packet(json, time.monotonic())
    except (ValueError, TypeError, OverflowError):
      if "nRoadLimitSpeed" in json:
        self._app_turn = None
        if self._external_fix and self._external_fix[0] == "navigation":
          self._external_fix = None
      raise

  def _receive_packet(self, json, received_at):
    if TURN_KEYS.intersection(json) and "nRoadLimitSpeed" not in json:
      # A partial app update invalidates the old maneuver; it cannot start a new one.
      self._app_turn = None
    if "carrotIndex" in json:
      self.carrotIndex = int(json.get("carrotIndex"))

    #print(json)
    if self.carrotIndex % 60 == 0 and "epochTime" in json:
      # op는 ntp를 사용하기때문에... 필요없는 루틴으로 보임.
      # 上游默认 Asia/Seoul，这里换成国内时区；值仍要过 set_time 的白名单。
      timezone_remote = json.get("timezone") or "Asia/Shanghai"

      if not PC:
        self.set_time(json.get("epochTime"), timezone_remote)

      #self._update_system_time(int(json.get("epochTime")), timezone_remote)

    if "carrotCmd" in json:
      #print(json.get("carrotCmd"), json.get("carrotArg"))
      # 7706 直连入口的留证。这条链是 App 绕过 amap_navi 直接
      # 打 carrot_man 时才走的，只在 amap_navi 记日志会完全看不见。
      try:
        cmd_audit.record_packet('cman7706', json)
      except Exception:
        pass
      self.carrotCmdIndex = self.carrotIndex
      self.carrotCmd = json.get("carrotCmd")
      self.carrotArg = json.get("carrotArg")
      print(f"carrotCmd = {self.carrotCmd}, {self.carrotArg}")

    self._app_until = received_at + APP_TICKS / NAV_HZ
    self.active_count = APP_TICKS
    now = time.monotonic()

    if "goalPosX" in json or "goalPosY" in json:
      goal = self._goal_publisher.update(json, now)
      if goal is not None:
        self.goalPosY, self.goalPosX = goal  # normalized lat, lon
        self.szGoalName = json.get("szGoalName", self.szGoalName)
      else:
        self.goalPosX = self.goalPosY = 0.0
        self.szGoalName = ""

    if "nRoadLimitSpeed" in json:
      #print(json)
      self._sdi_until = received_at + self.active_sdi_count_max / NAV_HZ
      self.active_sdi_count = self.active_sdi_count_max
      ### roadLimitSpeed
      nRoadLimitSpeed = int(json.get("nRoadLimitSpeed", 20))
      if nRoadLimitSpeed > 0:
        if nRoadLimitSpeed > 200:
          nRoadLimitSpeed = (nRoadLimitSpeed - 20) / 10
        elif nRoadLimitSpeed == 120:
          nRoadLimitSpeed = 115 # 120 -> 115 fix bug
      else:
        nRoadLimitSpeed = 30
      #self.nRoadLimitSpeed = nRoadLimitSpeed
      if self.nRoadLimitSpeed != nRoadLimitSpeed:
        self.nRoadLimitSpeed_counter += 1
        if self.nRoadLimitSpeed_counter > 5:
          self.nRoadLimitSpeed = nRoadLimitSpeed
      else:
        self.nRoadLimitSpeed_counter = 0

      ### SDI
      self.nSdiType = int(json.get("nSdiType", -1))
      self.nSdiSpeedLimit = int(json.get("nSdiSpeedLimit", 0))
      self.nSdiSection = int(json.get("nSdiSection", -1))
      self.nSdiDist = int(json.get("nSdiDist", -1))
      self.nSdiBlockType = int(json.get("nSdiBlockType", -1))
      self.nSdiBlockSpeed = int(json.get("nSdiBlockSpeed", 0))
      self.nSdiBlockDist = int(json.get("nSdiBlockDist", 0))

      self.nSdiPlusType = int(json.get("nSdiPlusType", -1))
      self.nSdiPlusSpeedLimit = int(json.get("nSdiPlusSpeedLimit", 0))
      self.nSdiPlusDist = int(json.get("nSdiPlusDist", 0))
      self.nSdiPlusBlockType = int(json.get("nSdiPlusBlockType", -1))
      self.nSdiPlusBlockSpeed = int(json.get("nSdiPlusBlockSpeed", 0))
      self.nSdiPlusBlockDist = int(json.get("nSdiPlusBlockDist", 0))
      self.roadcate = int(json.get("roadcate", 0))

      ## GuidePoint
      # Validate the pair before coercion: missing, negative and non-integer distances are NOT zero.
      self.nTBTDist = turn_integer(json.get("nTBTDist"))
      self.nTBTTurnType = turn_integer(json.get("nTBTTurnType"))
      self._app_turn_text = json["szTBTMainText"] if isinstance(json.get("szTBTMainText"), str) else ""
      self.szNearDirName = json.get("szNearDirName", "")
      self.szFarDirName = json.get("szFarDirName", "")

      self._app_turn_width = turn_integer(json.get("nTBTNextRoadWidth"), 0)
      self.nTBTDistNext = turn_integer(json.get("nTBTDistNext"), 0)
      self.nTBTTurnTypeNext = turn_integer(json.get("nTBTTurnTypeNext"))
      self.szTBTMainTextNext = json['szTBTMainTextNext'] if isinstance(json.get('szTBTMainTextNext'), str) else ''

      self.nGoPosDist = int(json.get("nGoPosDist", 0))
      self.nGoPosTime = int(json.get("nGoPosTime", 0))
      self.szPosRoadName = json['szPosRoadName'] if isinstance(json.get('szPosRoadName'), str) else ''
      if self.szPosRoadName == "null":
        self.szPosRoadName = ""

      self._app_turn = self._update_tbt(received_at)
      self._update_sdi()
      print(
        f"sdi = {self.nSdiType}, {self.nSdiSpeedLimit}, {self.nSdiPlusType}, " +
        f"tbt = {self.nTBTTurnType}, {self.nTBTDist}, " +
        f"next = {self.nTBTTurnTypeNext}, {self.nTBTDistNext}"
      )

    self._receive_position(json, received_at)


import traceback

DT_NAV = 0.1
RESTORE_UP_ACCEL_LIMIT = 3.0 * 3.6
RESTORE_DOWN_ACCEL_LIMIT = 1.5 * 3.6

def main():
  print("CarrotManager Started")
  #print("Carrot GitBranch = {}, {}".format(Params().get("GitBranch"), Params().get("GitCommitDate")))
  # 延迟导入，避免与 carrot_man 中导入 CarrotServ 的循环依赖
  from openpilot.selfdrive.carrot.carrot_man import CarrotMan
  carrot_man = CarrotMan()

  print(f"CarrotMan {carrot_man}")
  threading.Thread(target=carrot_man.kisa_app_thread).start()
  while True:
    try:
      carrot_man.carrot_man_thread()
    except Exception as e:
      print(f"carrot_man error...: {e}")
      traceback.print_exc()
      time.sleep(10)


if __name__ == "__main__":
  main()
