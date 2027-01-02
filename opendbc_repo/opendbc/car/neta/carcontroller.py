#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""neta/carcontroller.py —— 明文还原版（替代 pyarmor 加密的 carcontroller.py）。

来源
----
车机（Q8B / aarch64 / Python 3.12.16）上让加密模块真跑，在帧内 dump 字节码：
    runtime/nfd.dis                 48 个方法
    ab/grab_CarController_*.dis     补抓 11 个方法（含 __init__、_param_write_loop）
    ab/msg_builders.py              7 个 create_* + 2 个 CRC，纯函数、可单独加载

行号注释（# L330 等）对应原始 .py 的行号，与字节码 dis 输出的行号一致。

历史验证声明
------------
下述重建轨道的早期“604,781帧零差异”结论已被后续研发台账撤销/降级；
本地修改不宣称与商家密文实现等价。2026-12-11起增加独立授权与退出保护，
以开发修复记录、源码指纹和分层测试结果为准，尚未部署或动态验证。
"""
import math
import os
import queue
import threading
import time

import numpy as np

from cereal import car
from common.params_pyx import Params
from openpilot.common.realtime import DT_CTRL
from opendbc.can.packer import CANPacker
from opendbc.car import Bus
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.neta.values import CanBus, CarControllerParams
from opendbc.car.neta.control_guard import (Authorization, ControlGuard, build_193_bytes, clear_aeb_08e, clear_longitudinal_08e,
                                           configured_cruise_kph, control_type_08e, limit_steer_angle_to_safety,
                                           requires_full_rearm_after_193_cancel, set_control_type_08e, valid_193_target_kph)

LongCtrlState = car.CarControl.Actuators.LongControlState

# ---------------------------------------------------------------- 模块级常量
DRIVE_OFF_MIN_ACCEL = 0.3
STANDSTILL_STABLE_FRAMES = 2
STOP_HOLD_ZONE_V = 1.0
# Same minimum span as the distance-change check in _lead_brake_candidate.
LEAD_RANGE_WINDOW_NS = 1_000_000_000

MAX_STEER_ANGLE_DEG = 355.0    # Match panda NETA active angle limit; larger feedback revokes lateral.
STEER_SMOOTH_TAU_MIN = 0.06    # feature history: 平滑时间常数下限（秒）
STEER_ANGLE_NO_CORRECTION = 90.0
STEER_ANGLE_OPP_STRONG = 35.0
STEER_ANGLE_REDUCE_MAX = 0.8
STEER_ANGLE_REDUCE_RANGE = 90.0
STEER_ANGLE_REDUCE_START = 45.0
STEER_CONTROLLER_GAIN = 0.1
STEER_LOWPASS_ALPHA = 0.80   # feature history: 0.5->0.8, 降低相位滞后
STEER_LOWPASS_SPEED_KPH = 18.0   # feature history: 30->18, 避开 30km/h 边界跳变
STEER_RATE_LARGE_ANGLE = 90.0
STEER_RATE_LOW_SPEED = 2.0
STEER_RATE_LOW_SPEED_KPH = 5.0
STEER_RATE_NORMAL = 15.0   # feature history: 4.8->15.0, tau 0.21s->0.067s
STEER_MODEL_LOST_ERR_DEG = 150.0  # feature history: 50->150，配合请求领先限幅，大角度弯道不再误判失效
STEER_MODEL_LOST_HOLD_S = 1.00    # feature history: 0.30->1.00，单次弯道不会释放
# —— 请求角相对实测角的最大领先量（度）。
# 实测 4589 行驶帧，EPS 接下率随 |req-now| 单调下降：
#   <0.5deg 87.8% / 0.5-1 78.0% / 1-2 53.0% / 2-5 25.0% / 5-10 6.0%
# 超过约 2 度 EPS 就整段拒绝；拒绝期间 now 不动而旧代码 filtered_angle 继续爬，
# 形成死锁，实测最长一段拒绝持续 29.7 s。限幅到 1.2 度让 EPS 逐帧跟随。
STEER_REQ_LEAD_DEG = 4.0

# —— 领先量按 EPS 状态分三档。FIX35 用固定 1.2 度领先，实测接上率随
# |请求-实测| 单调下降，1-2 度已经掉到 85%，而 EPS 一旦拒绝就把
# EPS2_ADAS_Available 直接压到 0（4589 帧里 99.7% 的拒绝帧 av=0），
# 固定 1.2 度会在被拒期间一直贴着上限，等于自己把门顶死。
# 分档逻辑（每帧读 0x0B2 回报）：
#   epsActive=1           -> 允许 1.2 度（FIX42 从 3.0 降回，3.0 会造成超调自摆）
#   Available=1 Active=0  -> 1.2 度，待命态保持原值
#   Available=0           -> 0.4 度，先降到门限以内把 EPS 哄回待命
# 回升用斜坡，避免状态翻动时角度跳变。
STEER_LEAD_ACTIVE_DEG = 2.0   # 1.2->2.0，响应与超调的折中
STEER_LEAD_STANDBY_DEG = 1.2
STEER_LEAD_DENY_DEG = 0.4
STEER_LEAD_RAMP_UP = 6.0     # 度/秒
STEER_LEAD_RAMP_DN = 8.0     # 度/秒
STEER_LEAD_DENY_DELAY = 0.30 # 被拒持续多久才降档
# 领先量按误差缩放 + 输出速率限制，消除 1.8Hz 极限环
# 撤销 FIX40 的 deadband / rate limit / anti-windup 三件套。
# 直道 46.8% 的帧因 deadband 输出为零（方向盘放任自流），是「左右飘」的直接原因。
# 现改为 filtered_angle 自累积（纯低通，无反馈环）+ 一条宽松饱和上限。
STEER_LEAD_CAP_DEG = 12.0        # |out-now| 饱和上限，兜 EPS 整段拒绝
STEER_SMOOTH_TAU_DEFAULT = 0.05 # 0.14->0.10，降低一阶滞后
# 数据校准 2026-12-10：run_20261130_040531（100Hz, 811s, 10529 使能样本）
#   实测 EPS 物理速率限：低速(v<5) ~162 deg/s，行驶(v>=5) 67~144 deg/s。
#   原 200 超出物理能力，快速转弯时 target 领先 EPS，lead 频繁撞 4deg 上限。
#   实测 |cmd-sa| 撕裂阈值 ≈20 deg/s：角速度>20 时同号率跌破 70%（>40 反向过半）。
#   降到 100（行驶实测中值），让目标角变化率贴合 EPS 能力，减少 lead 撞顶。
STEER_TARGET_RATE_DEG_S = 100.0 # 原 200 -> 100，贴合实测 EPS 速率限

STEER_RATE_RETURN = 5.2
STEER_RETURN_ANGLE = 5.0
STEER_RETURN_TORQUE = 0.5
STEER_STRENGTH_OPP = 16.0
STEER_STRENGTH_OPP_LARGE_ANGLE = 10.0
STEER_STRENGTH_SAME_DIR = 8.0
STEER_TORQUE_DEADZONE = 0.6
STEER_TORQUE_DEADZONE_HIGH_SPEED = 2.5
STEER_TORQUE_DEADZONE_HIGH_SPEED_KPH = 100.0
STEER_TORQUE_DEADZONE_LARGE_ANGLE = 3.0
STEER_TORQUE_LIMIT = 10.0

ACC_RESUME_TIME_WINDOW = 0.4

EPS_TORQUE_AMP_NM = 1.2
EPS_TORQUE_HZ = 0.5

LIGHT_OFF = 0
LIGHT_LEFT = 1
LIGHT_RIGHT = 2
LIGHT_SHUTDOWN = 3
LIGHT_SHUTDOWN_HOLD = 50

IHBC_HIGH = 2
IHBC_LOW = 3

NPILOT_SYS_OFF = 0
NPILOT_SYS_STANDBY = 1
NPILOT_SYS_ACTIVE = 2
NPILOT_SYS_SUSPEND = 3
NPILOT_SYS_SUSPEND_NNP = 4
NPILOT_INFO_ON = 1
NPILOT_INFO_OFF = 2
NPILOT_INFO_IDLE = 31

GEAR_REQ_PARK = 0
GEAR_REQ_R = 2
GEAR_REQ_STOCK = 5
GEAR_ACTIVATE_SEQUENCE_FRAMES = 60

LC_IDLE = 0
LC_ENGAGE = 1
LC_TRIGGER = 2
LC_WAIT = 3
LC_EXECUTE = 4
LC_FINISH = 5
LC_HOLD_SEC = 0.3
LC_TURN_SW_HOLD_SEC = 2.0
LC_TURN_PRESTAGE_SEC = 0.1
LC_CANCEL_HOLD_SEC = 0.1
LC_ENGAGE_TIMEOUT_SEC = 2.0
LC_STANDBY_RETRY_SEC = 5.0
LC_T_TOTAL_SEC = 5.0
LC_EXECUTE_TIMEOUT_SEC = 12.0
LC_FINISH_TIMEOUT_SEC = 3.0
LC_REJECT_COOLDOWN_SEC = 3.0
STOCK_LC_AUTO_ENGAGE = True

LCC_BUTTON_SETTLE_FRAMES = 10



# ---------------------------------------------------------------- CRC
CRC_POLY = 47
CRC_INIT = 255

# ---------------------------------------------------------------- 纵向 accel
# —— OEM master DBC BO_ 142 ACCEL_CMD 111|11
#   enc = ((b13<<3)|(b14>>5)) - 1023
#   K   = 0.0855/8 = 0.0106875 m/s²/LSB（本车 2026-10-21 实车标定）
#   能力边界 ±19 b13-LSB = ±152 counts = ±1.62 m/s²
# 车上 neta_s_canfd.dbc 写的 (0.01,-10.23) 比例偏 6.9%，禁止走该因子。
ACCEL_K = 0.0106875
ACCEL_ENC_ZERO = 1023
ACCEL_ENC_MIN = 871      # 1023 - 152  → -1.625 m/s²
ACCEL_ENC_MAX = 1175     # 1023 + 152  → +1.625 m/s²
ACCEL_IDLE_B13 = 0x7F    # 非纵向激活时的 OEM idle 形态
ACCEL_B14_CONST = 0x10   # 激活帧 b14 低 5 位恒 0x10
ACCEL_IDLE_B14 = 0xE0    # feature history: 非激活帧 b14 = 0xE0 → enc=1023 → accel 精确 0
                         #（语料 38,464 帧未激活组合 b13=7F/b14=E0 的原样值）

ADCS08E_SEED = (158, 161, 150, 33, 238, 151, 203, 19, 139, 104, 55, 2, 184, 16, 105, 67)
CRC_SEED_TABLE = {
  'BDCS_Fr16_114': (213, 235, 162, 78, 53, 174, 81, 206, 45, 121, 159, 124, 52, 82, 9, 3),
  'BDCS_Fr01_110': (174, 124, 106, 58, 47, 154, 237, 220, 98, 37, 173, 212, 59, 125, 101, 188),
  'EPS_Fr01_0B1': (12, 243, 207, 94, 6, 201, 30, 183, 35, 143, 78, 190, 188, 108, 16, 38),
}


def get_checksum_data(data):
  """L115-126。17 字节：counter + 除 data[7] 外的 15 字节 + 种子。"""
  buf = [0] * 17
  counter = data[6] & 0x0F
  i = 0
  buf[i] = counter
  i += 1
  for idx in range(len(data)):
    if idx != 7:
      buf[i] = data[idx]
      i += 1
  buf[i] = ADCS08E_SEED[counter]
  return buf


def cal_crc8(dat):
  """L128-137。poly=0x2F，init=0xFF，xorout=0xFF。"""
  crc = CRC_INIT
  for b in dat:
    crc ^= b
    for _ in range(8):
      if crc & 0x80:
        crc = ((crc << 1) ^ CRC_POLY) & 0xFF
      else:
        crc = (crc << 1) & 0xFF
  return crc ^ 0xFF


def _crc9(msg_name, data):
  """BDCS/EPS 系列：9 字节输入（counter 低 4 位 + 前 7 字节 + 种子）。"""
  tmp = bytearray(9)
  tmp[0] = data[6] & 0x0F
  for i in range(7):
    tmp[i + 1] = data[i]
  tmp[8] = CRC_SEED_TABLE[msg_name][tmp[0]]
  crc = CRC_INIT
  for b in tmp:
    crc ^= b
    for _ in range(8):
      if crc & 0x80:
        crc = ((crc << 1) ^ CRC_POLY) & 0xFF
      else:
        crc = (crc << 1) & 0xFF
  return crc ^ 0xFF


def create_control_ADCS_Fr02_08E(packer, CAN, raw_msg, lcc_req, steer_angle_des,
                                 acc_req, accel_des, dec_to_stop_req, drive_off_req,
                                 light, ihbc, lead_distance, min_follow_dist_threshold,
                                 ego_speed_kph, min_ego_speed_threshold, lead_rel_speed,
                                 min_lead_speed_threshold, steering_angle_deg,
                                 min_steer_angle_threshold, counter, bypass):
  """0x08E 组包 —— 逐条还原 _das/carcontroller.das.txt L863..1090 原版字节码。

  原版只 update 这 8 个信号，其余全部继承 raw_msg（原车帧）：
    ADCS2_ADAS_IHBCSysState         = ihbc
    ADCS2_LongitudCtrlAccelCtrlReq  = 3 if acc_req else 0
    ADCS2_longitudCtrlType          = 1 if acc_req else 0
    ADCS2_ADAS_EPSAngleReqSt        = 1 if lcc_req else 0
    ADCS2_ADAS_EPSAngleReq          = steer_angle_des
    ADCS2_ADAS_EPSLateralCtrlType   = 3 if lcc_req else 0
    ADCS2_ALCDirection              = light
    ADCS2_MsgCounter0               = counter

  原版不写、必须由 raw_msg 保留原车值的四个信号：
    ADCS2_EPS_LDPState / ADCS2_NNP_SystemFaultStatus /
    ADCS_Pilot_SystemFaultStatus / ADCS2_ACC_EpbReq
  写它们等于覆盖原车 ADCS 状态（原车 LDP=3 → 我们发 0），ADCS 判报文冲突。

  原版也不覆写 data[13]/data[14]，accel 走 DBC 因子 ADCS2_LongitudCtrlTargetAccel。
  """
  msg = dict(raw_msg)
  if not bypass:
    msg.update({
      'ADCS2_ADAS_IHBCSysState': ihbc,
      'ADCS2_LongitudCtrlAccelCtrlReq': 3 if acc_req else 0,
      'ADCS2_longitudCtrlType': 1 if acc_req else 0,
      'ADCS2_ADAS_EPSAngleReqSt': 1 if lcc_req else 0,
      'ADCS2_ADAS_EPSAngleReq': steer_angle_des,
      'ADCS2_ADAS_EPSLateralCtrlType': control_type_08e(lcc_req, acc_req),
      'ADCS2_ALCDirection': light,
      'ADCS2_MsgCounter0': counter,
    })

    min_follow_dist_threshold = 0
    switch_to_stock_lon = (
      lead_distance <= min_follow_dist_threshold
      and lead_distance > 0.2
      and 0 < ego_speed_kph < min_ego_speed_threshold
      and lead_rel_speed < int(min_lead_speed_threshold / CV.MS_TO_KPH)
      and abs(steering_angle_deg) < min_steer_angle_threshold
    )

    if not switch_to_stock_lon:
      msg.update({
        'ADCS2_LongitudCtrlTargetAccel': accel_des,
        'ADCS2_LongitudCtrlDecToStopReq': dec_to_stop_req,
        'ADCS2_LongitudCtrlDriveOff': drive_off_req,
      })

    _addr, data, _ = packer.make_can_msg('ADCS_Fr02_08E', CAN.ECAN, msg)
    msg.update({'ADCS2_Checksum0': cal_crc8(get_checksum_data(data))})

  return packer.make_can_msg('ADCS_Fr02_08E', CAN.ECAN, msg)


# ---------------------------------------------------------------- feature history
# 红熊那套组帧法（E:/NETAXT/1016/最新/固件/红熊 对应 Python 侧）：
# 原车 16 字节当模板，只改已识别位，其余位（DBC 未定义的 45 位）照抄。
# CANPacker 从全零 buffer 起步，会把 byte4 全部、byte14[7:5] 等位清零，
# 原车这些位 100% 带数据 —— 这是「我方帧与原车帧永远对不上」的结构性原因。
def build_08e_bytes(stock_raw, counter, lat_req=False, angle_deg=0.0,
                    long_req=False, accel_ms2=0.0, b5=None, b14_low5=None,
                    drive_off=False, dec_to_stop=False,
                    aeb_decel=None, aeb_partial=False, aeb_full=False):
  """以原车 0x08E 的 16 字节为模板生成本帧，返回 (addr, data, bus) 用的 data。

  改位清单（与红熊 car_carcontroller.py update() 逐条一致）：
    b0.bit0        横向请求      |= 0x01 / &= 0xFE
    b1[6:3] lateral control type = 3 for longitudinal, 2 for lateral-only, else 0
    b3[5:0] + b4   角度 raw = (deg+720)/0.1，b3 高 2 位保留模板值
    b6 低 4 位     counter（调用方负责锁相）
    b12[2:0]      纵向控制类型  = 1 if long_req else 0
    b12.bit3/4    停车/起步请求，仅 long_req 时允许置位
    b14.bit4      加速度请求位  = 1 if long_req else 0
    b13 + b14[7:5] 纵向加速度 11 位 enc = accel/ACCEL_K + 1023
    b7             校验和（poly 0x2F / init 0xFF / xor 0xFF，种子表 ADCS08E_SEED）
  其余位一字不动。b5（IHBC）必须照抄模板：实车校验和对 b5 是 XOR 增量
  （bit3→0x1F、bit4→0x3E），本文件的 CRC8 结构表达不了，写死 0x02 会让
  CRC 算错、帧被域控丢弃（离线对比 historical CRC comparison 已实证）。
  """
  if stock_raw is None or len(stock_raw) != 16:
    raise ValueError('stock_raw 必须是 16 字节原车帧')
  f = bytearray(stock_raw)

  f[0] = (f[0] | 0x01) if lat_req else (f[0] & 0xFE)
  f[1] = (f[1] & ~0x78) | (control_type_08e(lat_req, long_req) << 3)
  # 模板可能仍带上一轮请求；纵向类型、起停位和加速度请求位每帧重写。
  f[12] = (f[12] & 0xE0) | (0x01 if long_req else 0)
  if long_req and drive_off:
    f[12] |= 0x10
  if long_req and dec_to_stop:
    f[12] |= 0x08
  f[14] &= 0xEF

  if lat_req:
    raw = int(round((float(angle_deg) + 720.0) / 0.1))
    raw = 0 if raw < 0 else (0x3FFF if raw > 0x3FFF else raw)
    f[3] = (f[3] & 0xC0) | ((raw >> 8) & 0x3F)
    f[4] = raw & 0xFF

  f[6] = (f[6] & 0xF0) | (counter & 0x0F)

  if long_req:
    enc = int(round(float(accel_ms2) / ACCEL_K)) + ACCEL_ENC_ZERO
    enc = 0 if enc < 0 else (0x7FF if enc > 0x7FF else enc)
    f[13] = (enc >> 3) & 0xFF
    f[14] = (f[14] & 0x1F) | ((enc & 0x07) << 5)
    if b14_low5 is not None:
      f[14] = (f[14] & 0xE0) | (b14_low5 & 0x1F)
    # ADCS2_LongitudCtrlAccelCtrlReq = bit116 = b14.bit4
    # 模板待机时该位为 0，不置 1 域控会把 TargetAccel 当无效值丢弃。
    f[14] |= 0x10

  # Authored AEB output has not been validated. Do not inherit it from stock.
  f = bytearray(clear_aeb_08e(f))
  aeb_decel, aeb_partial, aeb_full = None, False, False
  if not long_req:
    f = bytearray(clear_longitudinal_08e(f))

  # 液压制动通道：ADCS2_AEBTargetDeceleration = b10，8 位 (0.1,-12.7)。
  # 22:43 实测 b13 的负值只走能量回收（指令 -1.10，实测 -0.53 m/s²），
  # 真正压刹车盘必须走 b10 + ADCS2_AEBPartialBrake(b9.bit3 = bit75)。
  if aeb_decel is not None:
    _aeb_raw = int(round((float(aeb_decel) + 12.7) / 0.1))
    _aeb_raw = 0 if _aeb_raw < 0 else (0xFF if _aeb_raw > 0xFF else _aeb_raw)
    f[10] = _aeb_raw
    if aeb_partial:
      f[9] |= 0x08   # ADCS2_AEBPartialBrake = bit75 = b9.bit3
      f[9] |= 0x40   # ADCS2_AEBPrefillReq   = bit78 = b9.bit6
                     # 预填充：卡钳先贴盘，主缸建压时间省 200~300 ms
    if aeb_full:
      f[9] |= 0x04   # ADCS2_AEBFullBrake    = bit74 = b9.bit2
                     # partial 只做预充压，主缸压力要 full 才建立

  if b5 is not None:
    f[5] = b5 & 0xFF

  f[7] = cal_crc8(get_checksum_data(bytes(f)))
  return bytes(f)



def create_display_ADCS_Fr08_193(packer, CAN, raw_msg, set_speed_kph, acc_enabled,
                                 acc_distance_index, pilot_sys_state, use_nnp,
                                 lane_change_dir, lane_change_info, bypass):
  """L152-165。0x193，DLC 64。参数顺序：set_speed_kph 在前。"""
  msg = raw_msg
  if use_nnp == 1:
    if pilot_sys_state == NPILOT_SYS_SUSPEND:
      pilot_sys_state = NPILOT_SYS_SUSPEND_NNP
    msg.update({'ADCS8_NNPSysState': pilot_sys_state,
                'ADCS8_NPilot_SysState': 1})
    pilot_sys_state = 1

  msg.update({'ADCS8_NPilot_SysState': pilot_sys_state})

  if not bypass:
    msg.update({
      'ADCS8_longitudCtrlTargetValidity': 1,
      'ADCS8_longitudCtrlSetDistance': acc_distance_index,
      'ADCS8_longitudCtrlSetSpeed': set_speed_kph,
      'ADCS8_ACCState': 2 if acc_enabled else 1,
      'ADCS8_Lanechangedirection': lane_change_dir,
      'ADCS8_Lanechangeinfor': lane_change_info,
    })

  # 0x193 必须发 cam(bus2): 原车 0x193 在 bus2, 域控在 bus2 读.
  # 原先用 CAN.ECAN(=pt=0) 导致 ACCState/SetSpeed 从未到达域控, accStateCan 恒为 6.
  return packer.make_can_msg('ADCS_Fr08_193', CAN.CAM, msg)


def create_control_GW_Fr01_15B(packer, CAN, up, down, left, right):
  """L167-168。0x15B，DLC 8，按键脉冲。"""
  msg = {
    'SWSM_A_CruiseSpeed_Add': up,
    'SWSM_A_CruiseSpeed_Minus': down,
    'SWSM_A_CruiseDistance_Add': right,
    'SWSM_A_CruiseDistance_Minus': left,
    'SWSM_A_SpeechInputSw': 0,
    'Region_A_SwError': 0,
    'SWSM_A_CD_Add_Overtime': 0,
    'SWSM_A_CD_Minus_Overtime': 0,
  }
  return packer.make_can_msg('GW_Fr01_15B', CAN.CAM, msg)


def create_control_BDCS_Fr16_114(packer, CAN, raw_msg, turn_light, wiper_req,
                                 wiper_wash, wiper_mist, highbeam, highbeam_flash,
                                 gear_position, gear_valid, counter, bypass):
  """L170-194。0x114，DLC 8。挡位反码是 7 - gear（真车 39,439 帧 100% 吻合）。"""
  seed = CRC_SEED_TABLE['BDCS_Fr16_114']
  msg = dict(raw_msg)
  if not bypass:
    if gear_position is not None:
      inv = gear_position & 7
      msg.update({
        'CS1_GearPositionReqSt': inv,
        'CS1_GearPositionReqStInv': 7 - inv,
        'CS1_GearPositionReqStValid': 1,
      })
    msg['CS1_MsgCounter'] = counter
    if turn_light is not None:
      msg['CS1_TurnLightReqSt'] = turn_light

    data = packer.make_can_msg('BDCS_Fr16_114', CAN.CAM, msg)[1]
    tmp = [0] * 9
    tmp[0] = data[6] & 15
    for i in range(7):
      tmp[i + 1] = data[i]
    tmp[8] = seed[tmp[0]]

    crc = CRC_INIT
    for b in tmp:
      crc ^= b
      for _ in range(8):
        if crc & 128:
          crc = ((crc << 1) ^ CRC_POLY) & 255
        else:
          crc = (crc << 1) & 255
    msg['CS1_Checksum'] = crc ^ 255

  return packer.make_can_msg('BDCS_Fr16_114', CAN.CAM, msg)


def create_control_BDCS_Fr01_110(packer, CAN, raw_msg, turn_light_sw,
                                 left_turn_light_st, right_turn_light_st,
                                 counter, bypass):
  """L195-205。0x110，DLC 8。三个 None 保护是独立的（不是一整个 if）。"""
  msg = raw_msg
  if not bypass:
    msg.update({'BDCS1_MsgCounter': counter})
    if turn_light_sw is not None:
      msg['BDCS1_TurnLightSW'] = turn_light_sw
    if left_turn_light_st is not None:
      msg['BDCS1_LeftTurnLightSt'] = left_turn_light_st
    if right_turn_light_st is not None:
      msg['BDCS1_RightTurnLightSt'] = right_turn_light_st
    data = packer.make_can_msg('BDCS_Fr01_110', CAN.CAM, msg)[1]
    msg['BDCS1_Checksum'] = _crc9('BDCS_Fr01_110', data)
  return packer.make_can_msg('BDCS_Fr01_110', CAN.CAM, msg)


def create_control_EPS_Fr01_0B1(packer, CAN, raw_msg, torsion_bar_torque, counter, bypass):
  """L223-234。0x0B1，DLC 8。"""
  msg = raw_msg
  if not bypass:
    msg.update({'EPS1_MsgCounter': counter})
    if torsion_bar_torque is not None:
      msg['EPS1_TorsionBarTorque'] = torsion_bar_torque
    data = packer.make_can_msg('EPS_Fr01_0B1', CAN.CAM, msg)[1]
    msg['EPS1_Checksum'] = _crc9('EPS_Fr01_0B1', data)
  return packer.make_can_msg('EPS_Fr01_0B1', CAN.CAM, msg)


def create_display_ADCS_F12_136(packer, CAN, pilot_sys_info=0):
  """0x136，DLC 16，只在按键跳变时发。"""
  msg = {'ADCS12_NPilotSysInfo': pilot_sys_info}
  return packer.make_can_msg('ADCS_F12_136', CAN.ECAN, msg)


class CarController(CarControllerBase):
  """L248-800。28 个方法全部还原。"""

  # ---------------------------------------------------------------- L248
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.CP = CP

    # 原版：key_file = read_dbc_file('/data/data/test.md')
    #       key_dev  = get_combined_serial_md5()
    #       if key_file == key_dev: CAN/CCP 正常；else CAN=CCP=None,
    #       enable_control_can_sends=False（一条报文都不发）。
    # 明文版等价于校验通过。
    self.CAN = CanBus(CP)
    self.CCP = CarControllerParams(CP)

    self.bypass_raw_msg = False
    self.enable_control_can_sends = self.CAN is not None
    self.fr02_counter = 0
    # feature history: 0x08E 专用 counter，首帧锁到「原车 counter + 1」，之后自增。
    # 与 fr02_counter（0x193/0x114/0x0B1 共用）分开，避免改动其它报文的相位。
    self._08e_cnt = None
    # feature history: 字节模板组帧开关。默认开；DBC 没打 STOCK_B0..B15 补丁或
    # 没收到原车 0x08E 时，carstate.stock_08e 为 None，自动退回 CANPacker 路径。
    self.use_stock_bytes = True
    self.standstill_frames = 0
    self.packer_pt = CANPacker(dbc_names[Bus.pt])
    self.packer_cam = CANPacker(dbc_names[Bus.cam])
    self.apply_angle_last = 0.0
    self.last_angle = 0.0
    self.filtered_angle = None
    # feature history: 请求角领先量。环境变量 NETA_REQ_LEAD 可覆盖，默认取常量。
    self._req_lead_deg = STEER_REQ_LEAD_DEG
    # feature history: 分档领先量状态
    self._lead_active = STEER_LEAD_ACTIVE_DEG
    self._lead_standby = STEER_LEAD_STANDBY_DEG
    self._lead_deny = STEER_LEAD_DENY_DEG
    self._lead_eff = STEER_REQ_LEAD_DEG
    self._eps_deny_t = 0.0
    for _env, _attr in (('NETA_LEAD_ACTIVE', '_lead_active'),
                        ('NETA_LEAD_STANDBY', '_lead_standby'),
                        ('NETA_LEAD_DENY', '_lead_deny')):
      _raw = os.environ.get(_env, '').strip()
      if _raw:
        try:
          _v = float(_raw)
          if 0.1 <= _v <= 30.0:
            setattr(self, _attr, _v)
        except (TypeError, ValueError):
          pass
    self._lead_eff = self._lead_standby
    # 领先量饱和上限（环境变量 NETA_LEAD_CAP 可覆盖）
    # 目标角速率限制的状态与系数
    self._tgt_prev = None
    self._tgt_rate = STEER_TARGET_RATE_DEG_S
    _tr = os.environ.get('NETA_TGT_RATE', '').strip()
    if _tr:
      try:
        _v = float(_tr)
        if 10.0 <= _v <= 2000.0:
          self._tgt_rate = _v
      except (TypeError, ValueError):
        pass
    self._lead_cap = STEER_LEAD_CAP_DEG
    _cap = os.environ.get('NETA_LEAD_CAP', '').strip()
    if _cap:
      try:
        _v = float(_cap)
        if 0.5 <= _v <= 45.0:
          self._lead_cap = _v
      except (TypeError, ValueError):
        pass
    # 兼容残留属性名，避免旧代码路径 AttributeError
    self._rate_prev = None
    self._out_rate = 0.0
    self._lead_deadband = 0.0
    self._lead_full = 0.0
    self._antiwindup = 0.0
    _rl = os.environ.get('NETA_REQ_LEAD', '').strip()
    if _rl:
      try:
        _v = float(_rl)
        if 0.2 <= _v <= 30.0:
          self._req_lead_deg = _v
      except (TypeError, ValueError):
        pass
    self.lcc_button = None
    self.lcc_button_pre = None
    self.lcc_settle_frames = 0
    self.acc_enabled_pre = None
    self.acc_available_pre = None
    self.acc_press_one_time = 0
    self.acc_press_two_time = 5
    self.acc_hold_time = 0
    self.lcc_hold_time = 0
    self.a_left_time = 0
    self.light_active = 0
    self.auto_lane_pulse = {'active': False, 'pulse_count': 0,
                            'max_pulses': 4, 'timer': 0}
    self.params = Params()
    # feature history: Param Neta08EUseStockTemplate=0 可强制退回 CANPacker 组帧（对照实验用）
    try:
      _sb = self.params.get('Neta08EUseStockTemplate')
      self.use_stock_bytes = True if _sb is None else bool(int(_sb))
    except Exception:
      self.use_stock_bytes = True
    self.lc_state = LC_IDLE
    self.lc_dir = 0
    self.lc_t0 = 0.0
    self.lc_turn_until = 0.0
    self.lc_turn_t0 = 0.0
    self._turn_log_last = -1
    self.lc_cancel_until = 0.0
    self.lc_finish_cancel_sent = False
    self.lc_permit = False
    self.lc_rejected = False
    self.lc_state_written = -1
    self.lc_engage_for_lc = False
    self.lc_retry_after = 0.0
    self.lc_reject_until = 0.0
    self._lc_wait_log_sec = -1
    self._blinker_log_last = -1
    self._blink_frames = 0
    self._bdcs_inj_last = None
    self._eps_t0 = time.monotonic()
    self._gas_release_t = 0.0   # feature history
    # 本地定速兜底环状态
    self._cruise_fallback_integrator = 0.0
    self._longitudinal_config_frame = 0
    # Use the same bus2 CANParser snapshot and source timestamps as CarState.
    # Do not create a second subscriber or authorize from an unversioned /tmp file.
    self._stock_193 = None
    self._193_t = 0.0
    self._193_was_active = False
    self._last_193_sent = None
    self._control_guard = ControlGuard()
    self._authorization = Authorization()
    self._guard_now_ns = 0
    self._last_command_ns = 0
    self._lat_revoked_ns = 0
    self._lon_revoked_ns = 0
    self._positive_after_ns = 0
    self._last_lon_authorized = False
    self._longitudinal_assist_enabled = True
    self._cruise_target_override_kph = 0
    self._cruise_target_kph_cached = 60
    self._cruise_status_target_valid = True
    self._adas_command_bus2_requested = False  # Disabled until the physical CAN topology is verified.
    self._cruise_fallback_kp = 0.9
    self._cruise_fallback_ki = 0.12
    # feature history: 0x193 发送开关，默认关。
    # OEM master DBC CM_ BO_ 403 定案："我们不发0x193…发=抢原厂ID必TEC涨"。
    # 实车 6s：我方 bus0 20Hz 真的发出去了，同时 bus2 100Hz 全被白名单拒掉。
    # 台架需要单独调 HMI 时置 Param Neta193TransmitEnabled=1。
    # Params.get() 返回 bytes，原来直接 int(_s193) 会抛 TypeError，
    # 落到 except 分支恒为 True —— 参数写 0 也停不下来，0x193 长期双源。
    # 现在：bytes 先 decode；键不存在/读失败一律默认 False。
    self.send_193 = False
    try:
      _raw193 = self.params.get('Neta193TransmitEnabled')
      if _raw193 not in (None, b'', ''):
        _s193 = _raw193.decode('utf-8', 'ignore') if isinstance(_raw193, (bytes, bytearray)) else str(_raw193)
        self.send_193 = _s193.strip().lower() not in ('', '0', 'false', 'off', 'no')
    except Exception:
      self.send_193 = False
    self._lost_err_t = 0.0       # feature history: 模型失效累计时长
    self._eps_log_t = 0.0
    self._param_q = queue.Queue()
    threading.Thread(target=self._param_write_loop, daemon=True).start()
    self._queue_param('StockLcPermit', False, is_bool=True)
    self._queue_param('StockLcDeny', False, is_bool=True)
    self._queue_param('StockLcIntent', 0)
    try:
      if not self.params.get('StockLcJudgeManual'):
        self._queue_param('StockLcJudgeManual', 1)
      if not self.params.get('StockLcJudgeMinSpeed'):
        self._queue_param('StockLcJudgeMinSpeed', 45)
    except Exception:
      pass

  # ---------------------------------------------------------------- L314
  def update(self, CC, CS, now_nanos):
    if not self.enable_control_can_sends:
      output = car.CarControl.Actuators.new_message()
      output.steeringAngleDeg = float(CS.out.steeringAngleDeg)
      return output, []
    return self.update_control_neta_s(CC, CS, now_nanos)

  # ---------------------------------------------------------------- L318
  def update_control_neta_s(self, CC, CS, now_nanos):
    actuators = CC.actuators
    hud_control = CC.hudControl
    can_sends = []
    self._guard_now_ns = int(now_nanos)
    self._stock_193 = getattr(CS, '_neta_cam_frames', {}).get(0x193)
    if self._stock_193 is None or len(self._stock_193) != 64:
      try:
        with open('/tmp/yj_stock193.hex', 'r') as _f:
          _hx = _f.read().strip()
        if len(_hx) >= 128:
          _cand = bytes.fromhex(_hx[:128])
          if len(_cand) == 64 and any(_cand):
            self._stock_193 = _cand
      except Exception:
        pass

    # Session ownership stays in CarState. A remembered session is not a command.
    # card stamps _neta_command_valid on each apply, including producer loss.
    out = CS.out
    cruise = out.cruiseState
    stamp = getattr(CS, '_neta_command_ns', 0)
    # Reading the same cached command is normal. Rolling back the producer's
    # clock is not; treat that like a lost producer until a fresh publication.
    current = (getattr(CS, '_neta_command_valid', False) and isinstance(stamp, int)
               and not isinstance(stamp, bool) and 0 < stamp <= self._guard_now_ns and stamp >= self._last_command_ns)
    if current:
      self._last_command_ns = stamp
    eligible = (current and CC.enabled and not CC.cruiseControl.cancel and CS.netacc_session
                and getattr(CS, 'acc_enabled', False) and cruise.enabled and str(out.gearShifter) == 'drive'
                and out.canValid and not out.canTimeout and not out.brakePressed
                and not out.parkingBrake and not cruise.idbEPBActive
                and math.isfinite(out.vEgo) and math.isfinite(out.steeringAngleDeg))
    lateral = (eligible and CC.latActive and cruise.lccButton and cruise.epsAvailable
               and not out.steeringPressed and not out.steerFaultTemporary and not out.steerFaultPermanent
               and math.isfinite(actuators.steeringAngleDeg) and math.isfinite(out.steeringAngleOffsetDeg))
    longitudinal = (eligible and CC.longActive and self.CP.openpilotLongitudinalControl
                    and not CC.cruiseControl.override and not out.gasPressed and math.isfinite(actuators.accel))
    # A command still within the age limit can predate a driver intervention.
    # Never re-arm the affected axis with it. Waiting alone must not move the
    # boundary: the first fresh command after the last veto is sufficient.
    if not lateral:
      self._lat_revoked_ns = self._guard_now_ns
    if not longitudinal:
      self._lon_revoked_ns = self._guard_now_ns
    lateral = lateral and self._lat_revoked_ns < stamp <= self._guard_now_ns
    longitudinal = longitudinal and self._lon_revoked_ns < stamp <= self._guard_now_ns
    self._authorization = Authorization(lateral=bool(lateral), longitudinal=bool(longitudinal),
                                        reason='active_axis' if lateral or longitudinal else 'request_inhibited')
    self._cruise_target_kph_cached = self._cruise_target_kph()
    self._cruise_status_target_valid = valid_193_target_kph(self._cruise_target_kph_cached)
    if self._authorization.longitudinal and not self._last_lon_authorized:
      # A fresh positive command can arrive before we have any post-veto
      # range history. If re-granted while closing, cap propulsion only for
      # one range window. Never replay an old brake or delay new braking.
      if self._lon_revoked_ns and hud_control.leadDistance > 0 and hud_control.leadRelSpeed < 0:
        self._positive_after_ns = max(self._positive_after_ns, stamp + LEAD_RANGE_WINDOW_NS)
      # [AUTO-RESUME] 接管恢复立即放行纵向请求，不再附加 1.5s 纵向静默窗口
      self._longitudinal_rearm_until = 0.0
      self._yj_hs_until = time.monotonic() + 0.5
    if not self._authorization.longitudinal:
      # Do not carry a pre-takeover brake or range history into the next grant.
      if self._last_lon_authorized:
        self._lead_latched_acceleration = self._lead_brake_acceleration = 0.0
        self._lead_latch_time = self._lead_brake_time = self._lead_position_time = 0.0
        self._lead_latch_release_count = 0
        self._lead_previous_distance = -1.0
        self._lead_speed_history = []
        self._lead_observation = None
        self._lead_observation_read_time = self._lead_observation_source_time = 0.0
      self._longitudinal_rearm_until = 0.0
      self._yj_hs_until = 0.0
      self._cruise_fallback_integrator = 0.0
      self._positive_accel_previous = 0.0
      self.standstill_frames = 0
    self._last_lon_authorized = self._authorization.longitudinal

    self._build_steer_accel_messages(CC, CS, actuators, hud_control, can_sends)
    if self._authorization.lateral or self._authorization.longitudinal or str(CS.out.gearShifter) == 'drive':
      self._build_state_messages(CC, CS, hud_control, can_sends)
      self._build_hmi_event_messages(CS, can_sends)
    self._build_longitudinal_state(CC, CS, can_sends)
    can_sends = self._finalize_control_frames(CS, can_sends)
    self.lcc_button_pre = CS.out.cruiseState.lccButton
    _act = actuators.as_builder()
    _act.steeringAngleDeg = float(self.apply_angle_last)
    # Report the finalized longitudinal request, never the unfiltered planner
    # input. This is a host command, not measured vehicle acceleration.
    _act.accel = 0.0
    for address, data, _ in can_sends:
      if address == 0x08E and (data[12] & 7) == 1 and data[14] & 0x10:
        encoded = (data[13] << 3) | (data[14] >> 5)
        _act.accel = (encoded - ACCEL_ENC_ZERO) * ACCEL_K
        break
    return _act, can_sends


  # ---------------------------------------------------------------- L330
  # 0x08E 逐信号对齐 c3l
  def _build_steer_accel_messages(self, CC, CS, actuators, hud_control, can_sends):
    # 下限收到 -1.6：这车纵向能力边界实测 ±1.62 m/s²（b13 从未越过 ±19 LSB）。
    # 旧 -3.5 会让 planner 以为已经刹了 3.5，实际只给到 1.6 -> 「指令刹很猛、车却不减」。
    # 下限放到 -5.0：b13/b14 的 11 位量程本来就有 -10.93 m/s²，
    # 之前 -1.6 是自己写的 clip，把 planner 的刹车请求整段削掉了。
    # 回 C3L 原版：原版就是 np.clip(accel, CCP.ACCEL_MIN, CCP.ACCEL_MAX)，
    # 没有自造的 -5.0 下限。
    _ACCEL_COMMAND_FLOOR = self.CCP.ACCEL_MIN
    _act = 0.0   # 实测减速度兜底，防止分支顺序变动再炸 card

    # Only the upper controller's explicit active authorization permits output.
    # An ACC latch or /tmp assist switch cannot create a second control owner.
    _lon_on = self._authorization.longitudinal
    accel = float(np.clip(actuators.accel, _ACCEL_COMMAND_FLOOR,
                          min(self.CCP.ACCEL_MAX, 200 * ACCEL_K))) if _lon_on else 0.0
    # Do not accumulate a positive ramp behind the neutral rearm window.
    # Keep processing braking and lead observations during that window.
    if not _lon_on or self._longitudinal_rearm_active() or CS._neta_command_ns < self._positive_after_ns:
      self._positive_accel_previous = 0.0
      self._positive_accel_time = time.monotonic()
      accel = min(accel, 0.0)
    if _lon_on:
      accel = self._shape_positive_acceleration(accel, float(CS.out.vEgo))
      if time.monotonic() - getattr(self, '_gas_release_t', 0.0) < 1.0:
        accel = max(accel, -0.6)
      accel = self._latched_lead_brake(CS, accel, hud_control)
    acc_req, dec_to_stop_req, drive_off_req = self._compute_accel_request(CC, CS, accel)
    # vEgo 差分实测减速度，用于判定 b10 液压通道是否被域控采纳
    _nowa = time.monotonic()
    _tprev = float(getattr(self, '_speed_derivative_time', 0.0))
    _vprev = float(getattr(self, '_speed_derivative_previous_speed', float(CS.out.vEgo)))
    _act = 0.0
    if _tprev > 0.0 and (_nowa - _tprev) > 1e-3:
      _act = (_vprev - float(CS.out.vEgo)) / (_nowa - _tprev)
    self._speed_derivative_previous_speed = float(CS.out.vEgo)
    self._speed_derivative_time = _nowa


    # 大减速度同时走液压通道（b10 + b9.bit3）。
    _authored_aeb_deceleration = None
    _authored_aeb_partial = False
    _authored_aeb_full = False
    # 液压只在 b13 失效的区间介入。实测：30~45 kph 时 act/|out| ≈ 0.94，
    # 4~10 kph 连续 8 帧 out=-2.80 而 act 只有 0.08~0.39 —— b13 负值在蠕行段
    # 建不起减速度。所以只在 vEgo <= 6 m/s 或指令已到 -2.5 以下时才走 b10。
    _aeb_gate = (float(CS.out.vEgo) <= 6.0) or (float(accel) <= -2.5)
    if bool(acc_req) and float(accel) < -1.2 and _aeb_gate and \
            not self._longitudinal_rearm_active() and self._authored_aeb_is_enabled():
      _bmax = -5.0
      try:
        with open('/tmp/neta_brake_limit', 'r') as _f:
          _bmax = max(-8.0, min(float(_f.read().strip()), -1.0))
      except Exception:
        pass
      _authored_aeb_deceleration = max(float(accel), _bmax)
      _authored_aeb_partial = True
      # full 位判据：指令已到 -2.0 以下，或前车进 8 m 且仍有 2 m/s
      # 相对速度。只置 partial 时主缸没压力，实车表现为「系统在发请求、车不减速」。
      _lead_now = self._cached_lead_observation()
      if float(accel) <= -2.0:
        _authored_aeb_full = True
      elif _lead_now is not None and _lead_now[1] < 8.0 and \
              (float(CS.out.vEgo) - float(_lead_now[2])) > 2.0:
        _authored_aeb_full = True
      if time.monotonic() - getattr(self, '_aeb_diagnostic_time', 0.0) >= 0.5:
        self._aeb_diagnostic_time = time.monotonic()
        print('[neta_aeb_diagnostic] b10=%.2f m/s2 b13enc=%d b12=0x%02X partial=1 full=%d act=%.2f'
              % (_authored_aeb_deceleration,
                 int(round(float(accel) / ACCEL_K)) + ACCEL_ENC_ZERO,
                 0x01 | (0x10 if drive_off_req else 0) | (0x08 if dec_to_stop_req else 0),
                 int(bool(_authored_aeb_full)), _act))

    # 纵向链路诊断 2 Hz：planner 要什么 / 我们发什么 / 车实际多快，三行对齐
    if time.monotonic() - getattr(self, '_longitudinal_diagnostic_time', 0.0) >= 0.5:
      self._longitudinal_diagnostic_time = time.monotonic()
      try:
        _enc = int(round(float(accel) / ACCEL_K)) + ACCEL_ENC_ZERO
        _enc = 0 if _enc < 0 else (0x7FF if _enc > 0x7FF else _enc)
        print('[neta_longitudinal_control] v=%.1fkph set=%.0fkph long=%d accEn=%s | plan=%.2f out=%.2f req=%d d2s=%d doff=%d act=%.2f'
              ' | enc=%d b13=0x%02X | gas=%.2f brk=%d epb=%d assist=%d'
              % (float(CS.out.vEgo) * CV.MS_TO_KPH,
                 float(self._cruise_target_kph()),
                 int(CC.longActive), str(getattr(CS, 'acc_enabled', 'NA')),
                 float(CC.actuators.accel), float(accel), int(bool(acc_req)),
                 int(dec_to_stop_req), int(drive_off_req), _act, _enc, _enc >> 3,
                 float(CS.out.gas), int(CS.out.brakePressed),
                 int(bool(getattr(CS.out.cruiseState, 'idbEPBActive', False))),
                 int(bool(getattr(self, '_longitudinal_assist_enabled', True)))))
        print('[neta_lateral_control] lat=%d steerCmd=%.1f steerAct=%.1f torque=%.2f drv=%.2f gate=%.2f pressed=%d faultT=%d faultP=%d epsAvail=%s epsActive=%s gas=%.2f'
              % (int(bool(CC.latActive)), float(CC.actuators.steeringAngleDeg),
                 float(CS.out.steeringAngleDeg),
                 float(getattr(CS.out, 'steeringTorque', 0.0)),
                 float(getattr(CS, '_driver_torque_cmp', 0.0)),
                 float(getattr(CS, '_drv_gate', 0.0)),
                 int(bool(getattr(CS.out, 'steeringPressed', False))),
                 int(bool(getattr(CS.out, 'steerFaultTemporary', False))),
                 int(bool(getattr(CS.out, 'steerFaultPermanent', False))),
                 str(getattr(CS.out.cruiseState, 'epsAvailable', 'NA')),
                 str(getattr(CS.out.cruiseState, 'epsActive', 'NA')),
                 float(CC.actuators.gas)))
      except Exception as _e:
        print('[neta_longitudinal_control] diag err %r' % (_e,))

    if dec_to_stop_req and accel > 0.0:                                   # L333
      accel = 0.0                                                         # L334
    # Bank only propulsion that survived lead braking and stop hold. Keep
    # sub-LSB steps until encoding so a slow ramp can still leave zero.
    self._positive_accel_previous = max(0.0, accel)

    lcc_req, steer_angle_des = self._compute_steer_angle(CC, CS, actuators, hud_control)  # L335
    light = self._compute_blinker_state(CC, CS)                           # L336
    ihbc = self._compute_highbeam_pulse(CS, hud_control)                  # L337

    self.fr02_counter += 1                                                # L338

    # feature history: 原车 16 字节模板 + 锁相 counter。
    # 红熊实测结论：counter 从 0 自己数 → 与原车序列不同步 → 同 ID 两个发送者
    # 在接收端拼成两条 counter 序列 → TEC 累积、一半帧不上线。
    # 注意：self.fr02_counter 保持原样（0x193/0x114/0x0B1 共用），0x08E 单独一套。
    _stock08e = getattr(CS, 'stock_08e', None) if self.use_stock_bytes else None
    if _stock08e is not None:
      can_sends.append((0x08E, build_08e_bytes(
          _stock08e,
          self._next_08e_counter(CS),
          lat_req=bool(lcc_req),
          angle_deg=float(steer_angle_des),
          long_req=bool(acc_req) and not self._longitudinal_rearm_active(),
          accel_ms2=float(accel),
          drive_off=bool(drive_off_req),
          dec_to_stop=bool(dec_to_stop_req),
          aeb_decel=_authored_aeb_deceleration,
          aeb_partial=bool(_authored_aeb_partial),
          aeb_full=bool(_authored_aeb_full),
      ), self.CAN.ECAN))
    else:
      can_sends.append(create_control_ADCS_Fr02_08E(                        # L339
          self.packer_pt, self.CAN, CS.Fr02_08E_raw_msg,
          lcc_req=lcc_req,
          steer_angle_des=steer_angle_des,
          acc_req=bool(acc_req) and not self._longitudinal_rearm_active(),
          accel_des=accel,
          dec_to_stop_req=dec_to_stop_req,
          drive_off_req=drive_off_req,
          light=light,
          ihbc=ihbc,
          lead_distance=hud_control.leadDistance,
          min_follow_dist_threshold=hud_control.stockLongitudinalMaxLeadDistance,
          ego_speed_kph=CS.out.vEgo * CV.MS_TO_KPH,
          min_ego_speed_threshold=hud_control.stockLongitudinalMaxEgoSpeed,
          lead_rel_speed=hud_control.leadRelSpeed,
          min_lead_speed_threshold=hud_control.stockLongitudinalMaxLeadSpeed,
          steering_angle_deg=CS.out.steeringAngleDeg,
          min_steer_angle_threshold=hud_control.stockLongitudinalMaxSteeringAngle,
          counter=self.fr02_counter,
          bypass=self.bypass_raw_msg,
      ))


    # 0x08E 双发：横向接收方（EPS）在 bus0，纵向接收方（域控/ESP）
    # 在 bus2（原车 ADCS 侧）。本帧字节原样复制一份到 CAM，不改任何位。
    if self._adas_command_bus2_is_enabled():
      for _i in range(len(can_sends) - 1, -1, -1):
        if can_sends[_i][0] == 0x08E:
          can_sends.append((0x08E, bytes(can_sends[_i][1]), self.CAN.CAM))
          break
  # ---------------------------------------------------------------- feature history
  def _next_08e_counter(self, CS):
    """0x08E 的 MsgCounter：首帧锁到「原车当前 counter + 1」，之后每帧 +1。

    原车 ADCS 仍在 bus2 同周期发 0x08E，`CS.stock_08e` 每帧更新，所以这里读到的
    是真正的原车计数值。拿不到（未收到报文）时退回自增，不从 0 硬起。
    """
    stock_cnt = None
    try:
      raw = CS.Fr02_08E_raw_msg
      if 'ADCS2_MsgCounter0' in raw:
        stock_cnt = int(raw['ADCS2_MsgCounter0']) & 0x0F
    except Exception:
      stock_cnt = None

    if self._08e_cnt is None:
      self._08e_cnt = 0 if stock_cnt is None else ((stock_cnt + 1) & 0x0F)
    else:
      self._08e_cnt = (self._08e_cnt + 1) & 0x0F
    return self._08e_cnt

  # ---------------------------------------------------------------- L340
  # ---------------------------------------------------------------- feature history
  def _read_longitudinal_configuration(self):
    """每 100 帧读一次纵向兜底参数。

    走 /tmp 文件而不是 Params：legacy longitudinal configuration (historical names in the preserved original)
    没在 params_keys.h 注册，Params().put() 会抛 UnknownKeyName，改文件
    不用重编 params_pyx。
      /tmp/neta_longitudinal_assist   0/1     默认 1
      /tmp/neta_cruise_target_kph  30..136（旧值 20..29 按 30，0 不覆盖页面配置）
      /tmp/neta_longitudinal_kp       浮点    默认 0.9
      /tmp/neta_longitudinal_ki       浮点    默认 0.12
    """
    self._longitudinal_config_frame = getattr(self, "_longitudinal_config_frame", 0) + 1
    if self._longitudinal_config_frame < 100:
      return
    self._longitudinal_config_frame = 0
    try:
      with open('/tmp/neta_longitudinal_assist', 'r') as _f:
        _v = _f.read().strip()
      if _v:
        self._longitudinal_assist_enabled = int(_v) != 0
    except Exception:
      pass
    try:
      with open('/tmp/neta_cruise_target_kph', 'r') as _f:
        _v = _f.read().strip()
      if _v:
        self._cruise_target_override_kph = int(_v)
    except Exception:
      pass
    try:
      with open('/tmp/neta_longitudinal_kp', 'r') as _f:
        _v = _f.read().strip()
      if _v:
        self._cruise_fallback_kp = float(_v)
    except Exception:
      pass
    try:
      with open('/tmp/neta_longitudinal_ki', 'r') as _f:
        _v = _f.read().strip()
      if _v:
        self._cruise_fallback_ki = float(_v)
    except Exception:
      pass
    try:
      with open('/tmp/neta_08e_bus2', 'r') as _f:
        _v = _f.read().strip()
      if _v:
        self._adas_command_bus2_requested = int(float(_v)) != 0
    except Exception:
      pass

  def _longitudinal_assist_is_enabled(self):
    return bool(getattr(self, "_longitudinal_assist_enabled", True))

  def _longitudinal_rearm_active(self):
    """是否处于纵向重新授权窗口内（窗口内不发纵向请求）。"""
    now = getattr(self, '_guard_now_ns', 0) / 1e9
    return self._authorization.longitudinal and now < float(getattr(self, '_longitudinal_rearm_until', 0.0))

  def _adas_command_bus2_is_enabled(self):
    # 参考仓库 YJ-FIX60：0x08E 同时发 bus0（EPS 横向）与 bus2（域控/ESP 纵向）。
    return True

  def _default_cruise_target_kph(self):
    """8889 页面「默认巡航速度」作为定速目标。

    /tmp/neta_cruise_target_kph 为空或越界时才走这里，让页面设置直接生效，
    不用每次 SSH 写 /tmp。结果缓存 1 秒，避免每帧读 Params 的 IPC 开销。
    """
    _now = time.monotonic()
    if _now - getattr(self, "_cruise_target_read_time", 0.0) < 1.0:
      return int(getattr(self, "_default_cruise_target_kph_cached", 60) or 60)
    self._cruise_target_read_time = _now
    _kph = 60
    try:
      if getattr(self, "_cruise_target_params", None) is None:
        self._cruise_target_params = Params()
      _v = self._cruise_target_params.get_int('NetaCruiseTargetKph')
      _kph = int(_v) if _v is not None else 60
    except Exception:
      _kph = 60
    _kph = configured_cruise_kph(_kph) or 60
    self._default_cruise_target_kph_cached = _kph
    return _kph


  def _cruise_target_kph(self):
    """纵向目标速度唯一来源。

    /tmp/neta_cruise_target_kph（SSH 临时）> Params['NetaCruiseTargetKph']（8889 页面）> 60。
    /tmp 空或越界时自动回落到页面值；两边都不可用才用 60。
    """
    override = configured_cruise_kph(int(getattr(self, "_cruise_target_override_kph", 0) or 0))
    return override if override is not None else self._default_cruise_target_kph()

  # ------------------------------------------------------------------ FIX68
  def _authored_aeb_is_enabled(self):
    """Authored AEB/EPB requests are disabled pending a validated safety contract.

    A /tmp switch must not opt out of this restriction. OEM forwarding is a
    separate firmware path and must be verified on an isolated bench.
    """
    return False

  def _lead_assistance_is_enabled(self):
    """前车兜底刹车开关，/tmp/neta_lead_assist 1 秒缓存。"""
    _now = time.monotonic()
    if _now - getattr(self, '_lead_assistance_read_time', 0.0) > 1.0:
      self._lead_assistance_read_time = _now
      try:
        with open('/tmp/neta_lead_assist', 'r') as f:
          self._lead_assistance_enabled = f.read().strip().lower() not in ('0', 'off', 'false', 'no')
      except Exception:
        self._lead_assistance_enabled = True
    return bool(getattr(self, '_lead_assistance_enabled', True))

  @staticmethod
  def _lead_snapshot_fresh(source_time):
    # mtime is a wall-clock timestamp; the read throttle uses monotonic time.
    return 0.0 <= time.time() - source_time < 1.0

  def _cached_lead_observation(self):
    """Check the original file timestamp even on the in-memory full-brake path."""
    lead = getattr(self, '_lead_observation', None)
    if lead is None:
      return None
    if self._lead_snapshot_fresh(getattr(self, '_lead_observation_source_time', 0.0)):
      return lead
    self._lead_observation = None
    self._lead_observation_source_time = 0.0
    return None

  def _read_lead_observation(self):
    """读 neta-lead.service 写出的视觉前车快照，返回 (prob, x_m, v_lead_ms)。

    文件内容一行三列，无前车时是 "0.0 0.0 0.0"。缓存只按文件写入时间保留 1 秒，
    不以本地读时续期，也不接受非有限或未来的写入时间。
    """
    _now = time.monotonic()
    if _now - getattr(self, '_lead_observation_read_time', 0.0) < 0.2:
      return self._cached_lead_observation()
    self._lead_observation_read_time = _now
    _val = None
    try:
      with open('/tmp/neta_lead_observation', 'rb') as f:
        _before = os.fstat(f.fileno())
        _source_time = float(_before.st_mtime)
        _source_size = int(_before.st_size)
        if _source_size < 0 or _source_size > 256:
          raise ValueError('invalid lead observation size')
        _raw = f.read(257)
        _after = os.fstat(f.fileno())
        if (_after.st_mtime_ns != _before.st_mtime_ns or _after.st_size != _source_size
            or len(_raw) != _source_size):
          raise ValueError('lead observation changed during read')
        if not self._lead_snapshot_fresh(_source_time):
          raise ValueError('stale or invalid lead observation mtime')
        _p = _raw.split()
      if len(_p) == 3:
        _candidate = (float(_p[0]), float(_p[1]), float(_p[2]))
        if all(math.isfinite(v) for v in _candidate):
          if all(v == 0.0 for v in _candidate):
            self._lead_observation = None
            self._lead_observation_source_time = 0.0
            return None
          if _candidate[0] > 0.0 and _candidate[1] > 0.0:
            _val = _candidate
    except (OSError, ValueError, OverflowError):
      _val = None
    if _val is not None:
      self._lead_observation = _val
      self._lead_observation_source_time = _source_time
      return _val
    # 瞬时读失败仍可保留原快照，但只能沿用原文件 mtime 的剩余寿命，不能续期。
    return self._cached_lead_observation()

  def _lead_brake_candidate(self, CS, accel, hud_control=None):
    """前车刹车：换目标检测 + 模型优先的接近速度 + 距离分档置信度。

    00:39 路试取证（本轮日志）：
      - 判据确实触发了 92 次 brake，但两次触发全是错的：
        00:38:54 v_lead=10.7 > v=8.3（前车更快，实际在拉开距离）却 brake -1.37；
        00:39:17 x 从 72.3 一跳 38 米到 34.0（换了目标），dx/dt 被 clamp 到满值
        vEgo 变成假 ttc=4.4s，于是 brake -1.88 -> -2.42。
      - 根因：closing = max(模型 vRel, d(x)/dt) 里的 d(x)/dt 在换目标那一帧等于
        38 m/s，被 min(closing, vEgo) 顶成满值，把「前车在跑」判成「马上撞」。

    这一版：
      1. 换目标检测：|dx| > v*dt*2 + 3 视为换目标 -> 清距离历史，本帧沿用上次
         刹车量（不新起判决），下一帧重新积累。
      2. closing 主值 = v - v_lead（模型口径，有符号）；dx/dt 只在
         |dx/dt - 模型值| < 4 m/s 时采纳（一致性校验），不再无条件 max。
      3. 前车明显更快（v_lead > v + 1.0 且 x > 12）直接放行。
      4. 置信度按距离分档：x>20 要 0.15，10~20 要 0.05，<10 要 0.02。
      5. TTC 门槛 4.5 -> 5.5 s 提前介入，满值点 2.0 -> 2.5 s；
         x<=12 且 v>1 至少 -2.0，x<=7 贴靠 -2.8。

    scope 取 /tmp/neta_lead_scope（默认 3.0，上限 3.5）。开关 /tmp/neta_lead_assist=0 关闭。
    """
    if not self._lead_assistance_is_enabled():
      self._lead_brake_acceleration = 0.0
      self._lead_speed_history = []
      return accel

    _now = time.monotonic()
    lead = self._read_lead_observation()
    src = 'snap'
    if lead is None or lead[1] <= 0.0:
      _d = 0.0
      _vr = 0.0
      try:
        _d = float(getattr(hud_control, 'leadDistance', 0.0) or 0.0)
        _vr = float(getattr(hud_control, 'leadRelSpeed', 0.0) or 0.0)
      except Exception:
        _d = 0.0
        _vr = 0.0
      if _d > 0.2:
        # hudControl.leadRelSpeed 约定 vLead - vEgo，前车更慢时为负
        lead = (0.5, _d, float(getattr(CS.out, 'vEgo', 0.0)) + _vr)
        src = 'hud'
      else:
        lead = None

    if lead is None:
      _a_hold = float(getattr(self, '_lead_brake_acceleration', 0.0))
      if _a_hold < 0.0 and (_now - float(getattr(self, '_lead_brake_time', 0.0))) < 1.0:
        if _now - float(getattr(self, '_lead_diagnostic_time', 0.0)) >= 0.5:
          self._lead_diagnostic_time = _now
          print('[neta_lead_braking] none -> hold_last %.2f' % _a_hold)
        return min(float(accel), _a_hold)
      self._lead_brake_acceleration = 0.0
      self._lead_speed_history = []
      self._lead_position_time = 0.0
      self._lead_previous_distance = -1.0
      return accel

    prob, x, v_lead = lead
    x = float(x)
    v = float(getattr(CS.out, 'vEgo', 0.0))
    if x <= 0.0 or x > 120.0:
      return accel
    self._lead_observation_source = src

    if v < 0.8:
      self._lead_brake_acceleration = 0.0
      self._lead_speed_history = []
      return accel

    _scope = 3.0
    try:
      with open('/tmp/neta_lead_scope', 'r') as f:
        _scope = max(1.0, min(float(f.read().strip()), 3.5))
    except Exception:
      pass

    # ---- 换目标检测（放在置信度过滤之前，换了目标就不该留旧历史）
    _jump = False
    _xt = float(getattr(self, '_lead_position_time', 0.0))
    _xx = float(getattr(self, '_lead_previous_distance', -1.0))
    if _xt > 0.0 and _xx > 0.0:
      _dtx = _now - _xt
      if _dtx > 1e-3 and abs(x - _xx) > (v * _dtx * 2.0 + 3.0):
        _jump = True
    self._lead_position_time = _now
    self._lead_previous_distance = x

    _q = getattr(self, '_lead_speed_history', None)
    if _q is None:
      _q = []
      self._lead_speed_history = _q
    if _jump:
      _q = []
      self._lead_speed_history = _q
    _q.append((_now, x))
    while len(_q) > 200:
      _q.pop(0)

    # ---- 置信度按距离分档
    if src == 'snap':
      # 近距门槛 0.02 -> 0.20。00:55:03 一个 prob=0.04 的 9.9 m 假
      # 目标直接打出 -2.06，车没减速、人也吓了一跳。真实前车实测 prob 0.4~0.97，
      # 0.04 这一档从来不是车。
      if x > 20.0:
        _pmin = 0.25
      elif x > 10.0:
        _pmin = 0.22
      else:
        _pmin = 0.20
      if prob < _pmin:
        if _now - float(getattr(self, '_lead_diagnostic_time', 0.0)) >= 2.0:
          self._lead_diagnostic_time = _now
          print('[neta_lead_braking] src=%s prob=%.2f x=%.1fm -> drop(pmin=%.2f)'
                % (src, prob, x, _pmin))
        self._lead_brake_acceleration = 0.0
        return accel

    # ---- 前车明显更快 -> 放行
    if v_lead > v + 1.0 and x > 12.0:
      if _now - float(getattr(self, '_lead_diagnostic_time', 0.0)) >= 1.0:
        self._lead_diagnostic_time = _now
        print('[neta_lead_braking] src=%s prob=%.2f x=%.1fm v_lead=%.1f v=%.1f -> pass(lead_faster)'
              % (src, prob, x, v_lead, v))
      self._lead_brake_acceleration = 0.0
      return accel

    # ---- closing：模型口径为主，dx/dt 过一致性校验后才补充
    _cl_model = v - float(v_lead)
    closing = 0.0 if _cl_model < 0.0 else _cl_model
    if (not _jump) and len(_q) >= 2:
      _x_old = None
      _t_old = None
      for _t, _xx_ in _q:
        if _now - _t >= LEAD_RANGE_WINDOW_NS / 1e9:
          _x_old = _xx_
          _t_old = _t
          break
      if _x_old is not None and _t_old is not None:
        _span = _now - _t_old
        if 0.4 < _span < 2.0:
          _cl_meas = (_x_old - x) / _span
          if abs(_cl_meas - _cl_model) < 4.0 and _cl_meas > closing:
            closing = _cl_meas
    if closing > v:
      closing = v
    if closing < 0.0:
      closing = 0.0

    ttc = x / max(closing, 0.2)

    if _jump:
      _a_prev = float(getattr(self, '_lead_brake_acceleration', 0.0))
      if _a_prev < 0.0 and (_now - float(getattr(self, '_lead_brake_time', 0.0))) < 1.5:
        if _now - float(getattr(self, '_lead_diagnostic_time', 0.0)) >= 0.5:
          self._lead_diagnostic_time = _now
          print('[neta_lead_braking] src=%s prob=%.2f x=%.1fm -> swap(hold %.2f)'
                % (src, prob, x, _a_prev))
        return min(float(accel), _a_prev)
      self._lead_brake_acceleration = 0.0
      if _now - float(getattr(self, '_lead_diagnostic_time', 0.0)) >= 0.5:
        self._lead_diagnostic_time = _now
        print('[neta_lead_braking] src=%s prob=%.2f x=%.1fm -> swap(reset)' % (src, prob, x))
      return accel

    if x <= 7.0:
      _a = -2.8
    elif ttc >= 5.5:
      if _now - float(getattr(self, '_lead_diagnostic_time', 0.0)) >= 1.0:
        self._lead_diagnostic_time = _now
        print('[neta_lead_braking] src=%s prob=%.2f x=%.1fm v_lead=%.1f v=%.1f '
              'cl=%.1f ttc=%.1fs -> hold' %
              (src, prob, x, v_lead, v, closing, ttc))
      self._lead_brake_acceleration = 0.0
      return accel
    else:
      _k = (5.5 - ttc) / 3.0
      _k = 0.0 if _k < 0.0 else (1.0 if _k > 1.0 else _k)
      _a = -(1.2 + (_scope - 1.2) * _k)
      if x <= 12.0 and v > 1.0:
        _a = min(_a, -2.0)

    self._lead_brake_acceleration = float(_a)
    self._lead_brake_time = _now
    _n = int(getattr(self, '_lead_stop_count', 0)) + 1
    self._lead_stop_count = _n
    if _n % 10 == 1:
      print('[neta_lead_braking] src=%s prob=%.2f x=%.1fm v_lead=%.1f v=%.1f '
            'cl=%.1f ttc=%.1fs -> brake %.2f' %
            (src, prob, x, v_lead, v, closing, ttc, _a))
    return min(float(accel), float(_a))

  def _latched_lead_brake(self, CS, accel, hud_control=None):
    """前车刹车锁存。判据本体在 _lead_brake_candidate。

    路试取证：core 的判决只能活 1 帧 —— 00:55:03 给 -2.06，下一帧视觉前车从
    9.9 m 换成 34.3 m 的更快车，core 走 pass(lead_faster)，输出立刻回到 +0.94。
    120 条 brake 里最长一段只有 8 帧，所以「判据在动作」和「车没刹车」并存。

    这一层：core 给出 <= -0.3 的刹车量就锁存 1.5 s，期间 core 改口
    （换目标 / 丢目标 / 降置信度 / 前车更快）都继续按锁存值输出。
    释放条件：司机给油 > 0.05、踩刹车、车已停住（v < 0.3）、或超时。
    """
    _now = time.monotonic()
    _v = float(getattr(CS.out, 'vEgo', 0.0))
    _gas = float(getattr(CS.out, 'gas', 0.0))
    _brk = bool(getattr(CS.out, 'brakePressed', False))

    _a_lat = float(getattr(self, '_lead_latched_acceleration', 0.0))
    if _a_lat < 0.0 and (_gas > 0.05 or _brk or _v < 0.3
                         or (_now - float(getattr(self, '_lead_latch_time', 0.0))) > 1.5):
      if _now - float(getattr(self, '_lead_latch_log_time', 0.0)) >= 0.5:
        self._lead_latch_log_time = _now
        print('[neta_lead_latch] release v=%.1fkph gas=%.2f brk=%d'
              % (_v * 3.6, _gas, int(_brk)))
      self._lead_latched_acceleration = 0.0
      self._lead_latch_release_count = 0
      _a_lat = 0.0

    _out = float(self._lead_brake_candidate(CS, accel, hud_control))

    if _out < -0.3 and _out < float(accel) - 0.05:
      self._lead_latched_acceleration = _out
      self._lead_latch_time = _now
      if _now - float(getattr(self, '_lead_latch_log_time', 0.0)) >= 0.5:
        self._lead_latch_log_time = _now
        print('[neta_lead_latch] arm %.2f v=%.1fkph' % (_out, _v * 3.6))
      return _out

    if _a_lat < 0.0:
      _n = int(getattr(self, '_lead_latch_release_count', 0)) + 1
      self._lead_latch_release_count = _n
      if _n % 20 == 1:
        print('[neta_lead_latch] hold %.2f v=%.1fkph gas=%.2f brk=%d'
              % (_a_lat, _v * 3.6, _gas, int(_brk)))
      return min(float(accel), _a_lat)

    return _out

  def _shape_positive_acceleration(self, accel, v_ms):
    """正加速度整形：低速限幅 + 限斜率，刹车方向一律不碰。

    /tmp/neta_acceleration_limit  低速段上限（默认 0.8 m/s^2，写 off 关闭）
    /tmp/neta_acceleration_slew_limit 每秒允许增加的加速度（默认 1.0 m/s^2/s，写 off 关闭）
    15 kph 以上线性放宽到 1.2，高速再加速不受低速限幅拖累。
    """
    if accel <= 0.0:
      # Braking time must not count toward the next positive slew step.
      self._positive_accel_time = time.monotonic()
      return float(accel)

    _acc_max = float(self.CCP.ACCEL_MAX)
    cap = 0.8
    try:
      with open('/tmp/neta_acceleration_limit', 'r') as f:
        _t = f.read().strip().lower()
      if _t in ('off', 'none', '0'):
        cap = _acc_max
      else:
        cap = max(0.2, min(float(_t), _acc_max))
    except Exception:
      pass

    v_kph = max(float(v_ms), 0.0) * 3.6
    if v_kph < 15.0:
      lim = cap
    elif v_kph < 30.0:
      lim = cap + (1.2 - cap) * (v_kph - 15.0) / 15.0
    else:
      lim = 1.2
    lim = min(lim, _acc_max)
    if accel > lim:
      accel = lim

    slew = 1.0
    try:
      with open('/tmp/neta_acceleration_slew_limit', 'r') as f:
        _s = f.read().strip().lower()
      if _s in ('off', 'none', '0'):
        slew = 1.0e6
      else:
        slew = max(0.1, float(_s))
    except Exception:
      pass

    now = time.monotonic()
    dt = 0.02 if not hasattr(self, '_positive_accel_time') else max(0.001, min(0.2, now - self._positive_accel_time))
    self._positive_accel_time = now
    prev = float(getattr(self, '_positive_accel_previous', 0.0))
    return min(float(accel), prev + slew * dt)

  def _cruise_fallback(self, CS, accel_planner, hud_control=None):
    """CC.longActive 为假时的本地定速兜底。

    减速优先：planner 一旦要求减速、或车正在减速、或前车临近，
    兜底环立即让位，不再出现「planner 要 -1.1、兜底环同时给 +1.5」的对打。
    只做定速补油，不做跟车；跟车刹车由 _latched_lead_brake 负责。
    """
    if not self._longitudinal_assist_is_enabled():
      return accel_planner
    if getattr(CS.out.cruiseState, "idbEPBActive", False):
      self._cruise_fallback_integrator = 0.0
      return 0.0
    if getattr(CS.out, "brakePressed", False):
      self._cruise_fallback_integrator = 0.0
      return 0.0
    # 只有明显踩下（raw gas > 0.5）才把纵向交回人；
    # 蠕行扭矩造成的 gas 基线（0.05~0.3）不再一票否决兜底环。
    try:
      _raw_gas = float(getattr(CS.out, "gas", 0.0) or 0.0)
    except Exception:
      _raw_gas = 0.0
    if _raw_gas > 0.5:
      return max(float(accel_planner), 0.0)

    v = float(getattr(CS.out, "vEgo", 0.0))
    if v < 0.8:
      self._cruise_fallback_integrator = 0.0
      # 停住时给起步请求：目标>0、脚不在刹车、EPB 没拉。
      # 0.45 > DRIVE_OFF_MIN_ACCEL(0.3) 才会让 _compute_accel_request 置
      # drive_off_req，进而写 b12.bit4。
      # 限时 2 s（40 个控制帧）：持续发 doff 会被域控判成异常请求
      # 而强制 P 挡（00:45:06 就是这么触发的）。
      _stn = int(getattr(self, '_cruise_standstill_count', 0)) + 1
      self._cruise_standstill_count = _stn
      if (not bool(getattr(CS.out, "brakePressed", False))
          and not bool(getattr(CS.out.cruiseState, "idbEPBActive", False))
          and float(self._cruise_target_kph()) > 1.0
          and _stn <= 40):
        self._cruise_fallback_reason = "drive_off"
        return 0.45
      return 0.0

    self._cruise_standstill_count = 0

    # planner 要减速就整段交回 planner，兜底环只负责「不够快时补油」
    if float(accel_planner) < -0.15:
      self._cruise_fallback_integrator = 0.0
      self._cruise_fallback_reason = 'planner_brake'
      return float(accel_planner)

    # 车正在减速（0.6 s 内掉超过 0.5 m/s）时绝不补油
    _now = time.monotonic()
    if not hasattr(self, '_ego_speed_history'):
      self._ego_speed_history = []
    self._ego_speed_history.append((_now, v))
    while len(self._ego_speed_history) > 90:
      self._ego_speed_history.pop(0)
    _vp = None
    for _t, _vv in self._ego_speed_history:
      if _now - _t >= 0.6:
        _vp = _vv
        break
    if _vp is not None and v < (_vp - 0.5):
      self._cruise_fallback_integrator = 0.0
      self._cruise_fallback_reason = 'decelerating'
      return min(0.0, float(accel_planner))

    # 目标速度与 0x193 b4 同源：/tmp/neta_cruise_target_kph > NetaCruiseTargetKph > 60。
    v_set = self._cruise_target_kph() * CV.KPH_TO_MS

    # 前车距离限加速：优先视觉前车快照，其次 hudControl.leadDistance。
    _lead_d = 0.0
    _lead = self._read_lead_observation()
    if _lead is not None and _lead[0] >= 0.02 and _lead[1] > 0.0:
      _lead_d = float(_lead[1])
    else:
      try:
        _lead_d = float(getattr(hud_control, "leadDistance", 0.0) or 0.0)
      except Exception:
        _lead_d = 0.0
    _cap = 1.5
    if _lead_d > 0.0:
      if _lead_d <= 12.0:
        _cap = 0.0
      elif _lead_d <= 22.0:
        _cap = 0.15
      elif _lead_d <= 35.0:
        _cap = 0.5
      elif _lead_d <= 50.0:
        _cap = 0.9
    # 低速斜坡：3.6~10.8kph 之间上限 0.8，避免起步就满推
    if v < 3.0:
      _cap = min(_cap, 0.8)

    err = v_set - v
    if abs(err) < 0.15:
      self._cruise_fallback_integrator = float(getattr(self, "_cruise_fallback_integrator", 0.0)) * 0.96
      self._cruise_fallback_reason = 'on_target'
      return 0.0

    _i = float(getattr(self, "_cruise_fallback_integrator", 0.0)) + float(self._cruise_fallback_ki) * err * 0.01
    self._cruise_fallback_integrator = float(np.clip(_i, -0.8, 0.8))
    a = float(self._cruise_fallback_kp) * err + self._cruise_fallback_integrator
    if a > _cap:
      a = _cap
    _hi = min(float(self.CCP.ACCEL_MAX), 1.5)
    self._cruise_fallback_reason = 'lead_limit' if _cap < 1.49 else 'speed_up'
    if time.monotonic() - getattr(self, '_cruise_fallback_log_time', 0.0) >= 1.0:
      self._cruise_fallback_log_time = time.monotonic()
      print('[neta_cruise_fallback] v=%.1fkph set=%.1fkph lead=%.1fm why=%s a=%.2f'
            % (v * 3.6, v_set * 3.6, _lead_d, self._cruise_fallback_reason,
               float(np.clip(a, -1.6, _hi))))
    return float(np.clip(a, -1.6, _hi))


  def _compute_accel_request(self, CC, CS, accel_cmd):
    acc_req = False
    dec_to_stop_req = 0
    drive_off_req = 0

    self.standstill_frames = self.standstill_frames + 1 if CS.out.standstill else 0

    # feature history: 记录 gas 释放时刻，供上层做 accel 缓释
    if CS.out.gasPressed:
      self._gas_release_t = time.monotonic()

    if not self._authorization.longitudinal or self._longitudinal_rearm_active():
      return acc_req, dec_to_stop_req, drive_off_req

    acc_req = True
    long_state = CC.actuators.longControlState
    # A stale starting label must never assert DriveOff with a nonpositive
    # finalized request, including a positive cap or a fresh lead brake.
    starting = (accel_cmd > ACCEL_K * 0.5 and
                (long_state == LongCtrlState.starting or accel_cmd > DRIVE_OFF_MIN_ACCEL))

    if starting:
      if self.standstill_frames >= STANDSTILL_STABLE_FRAMES:
        drive_off_req = 1
    elif CS.out.vEgo <= STOP_HOLD_ZONE_V:
      if accel_cmd < 0 or long_state == LongCtrlState.stopping:
        dec_to_stop_req = 1

    return acc_req, dec_to_stop_req, drive_off_req

  # ---------------------------------------------------------------- L355
  def _compute_steer_angle(self, CC, CS, actuators, hud_control):
    # [STEER-AUTHORITY 20261228]
    # 根因：旧实现 out = now_angle + clip((target-now_angle)*alpha, ±lead)，alpha 仅约 0.18，
    # 再叠加 limit_steer_angle_to_safety 的 measured 区间交集，导致下发给 EPS 的请求角
    # 永远贴在实测角 ±0.6° 以内，EPS 位置环角度误差极小、电机出力不足，横向拉不住车道中心。
    # 修复：
    #  1) 一阶低通直接作用于规划目标角（tau=0.10s），不再拿实测角衰减误差；
    #  2) 速率窗口严格按 panda safety.h steer_angle_cmd_checks 计算（整数 0.1deg counts）：
    #     panda 窗口为 [prev_c ± delta]，且 enforce_angle_error=false 不限制指令领先实测角；
    #     我们在 panda 窗口内再收 >=2 counts 裕度（速度读数取 v-0.7 而非 v-1.0），
    #     保证线上 0x08E 角度永远不会被 panda TX 拦截，同时能给 EPS 足够的角度误差驱动转向。
    now_angle = float(CS.out.steeringAngleDeg)

    if not self._authorization.lateral:
      # A missing measurement has already revoked both axes. Do not pass NaN
      # to the fallback DBC packer, persist it in the filter, or report it.
      if not math.isfinite(now_angle):
        now_angle = self.apply_angle_last if math.isfinite(self.apply_angle_last) else 0.0
      self.apply_angle_last = now_angle
      self.last_angle = now_angle
      self.filtered_angle = now_angle
      self._tgt_filt = now_angle
      self._rate_prev = None
      self._tgt_prev = None
      return False, now_angle

    target = float(actuators.steeringAngleDeg) + float(CS.out.steeringAngleOffsetDeg)
    target = float(np.clip(target, -MAX_STEER_ANGLE_DEG, MAX_STEER_ANGLE_DEG))

    tau = 0.10
    alpha = 1.0 - float(np.exp(-DT_CTRL / tau))
    prev_tgt = getattr(self, '_tgt_filt', None)
    if prev_tgt is None or self._rate_prev is None:
      prev_tgt = now_angle
      self._rate_prev = now_angle
    tgt_filt = prev_tgt + (target - prev_tgt) * alpha
    self._tgt_filt = tgt_filt

    v_ms = max(0.0, float(CS.out.vEgo))
    x = max(0.0, v_ms - 0.7)  # panda 用 v-1.0，这里取 v-0.7 更保守
    if x <= 5.0:
      up_rate = 5.0 + (x / 5.0) * (0.8 - 5.0)
      dn_rate = 5.0 + (x / 5.0) * (3.5 - 5.0)
    elif x <= 15.0:
      up_rate = 0.8 + ((x - 5.0) / 10.0) * (0.15 - 0.8)
      dn_rate = 3.5 + ((x - 5.0) / 10.0) * (0.4 - 3.5)
    else:
      up_rate = 0.15
      dn_rate = 0.4
    # panda: delta = int(rate*10)+1；我们少 2 个 count 作为速度读数误差裕度
    delta_up_c = max(1, int(up_rate * 10.0) - 1)
    delta_dn_c = max(2, int(dn_rate * 10.0) - 1)

    prev_c = int(round(float(self._rate_prev) * 10.0))
    hi_c = prev_c + (delta_up_c if prev_c > 0 else delta_dn_c)
    lo_c = prev_c - (delta_dn_c if prev_c >= 0 else delta_up_c)
    out_c = min(hi_c, max(lo_c, int(round(tgt_filt * 10.0))))
    out_c = max(-3550, min(3550, out_c))
    out = out_c / 10.0

    self._rate_prev = out
    self.last_angle = out
    self.filtered_angle = out
    self.apply_angle_last = out
    return True, out

  # ---------------------------------------------------------------- L386
  def torque_blended_angle(self, apply_angle, now_angle, torsion_bar_torque,
                           v_kph, controller_value):
    deadzone = STEER_TORQUE_DEADZONE
    gain = controller_value * STEER_CONTROLLER_GAIN
    if v_kph > STEER_TORQUE_DEADZONE_HIGH_SPEED_KPH:
      deadzone = STEER_TORQUE_DEADZONE_HIGH_SPEED

    abs_angle = abs(now_angle)
    if abs_angle > STEER_ANGLE_REDUCE_START:
      deadzone = max(deadzone, STEER_TORQUE_DEADZONE_LARGE_ANGLE)
      gain *= 1.0 - min((abs_angle - STEER_ANGLE_REDUCE_START) / STEER_ANGLE_REDUCE_RANGE,
                        STEER_ANGLE_REDUCE_MAX)
      if abs_angle > STEER_ANGLE_NO_CORRECTION:
        return apply_angle

    if abs(torsion_bar_torque) < deadzone:
      return apply_angle

    if apply_angle * torsion_bar_torque >= 0:
      strength = STEER_STRENGTH_SAME_DIR * gain
    elif abs_angle > STEER_ANGLE_OPP_STRONG:
      strength = STEER_STRENGTH_OPP_LARGE_ANGLE * gain
    else:
      strength = STEER_STRENGTH_OPP * gain

    _t = torsion_bar_torque - deadzone if torsion_bar_torque > 0 \
      else torsion_bar_torque + deadzone
    return apply_angle + np.clip(_t, -STEER_TORQUE_LIMIT, STEER_TORQUE_LIMIT) * strength

  # ---------------------------------------------------------------- L407
  def _compute_blinker_state(self, CC, CS):
    if CC.leftBlinker and not CS.out.leftBlinker:
      light = LIGHT_LEFT
      self.light_active = LIGHT_SHUTDOWN_HOLD
    elif CC.rightBlinker and not CS.out.rightBlinker:
      light = LIGHT_RIGHT
      self.light_active = LIGHT_SHUTDOWN_HOLD
    else:
      light = LIGHT_OFF

    if self.light_active > 0 and light == LIGHT_OFF:
      self.light_active = max(0, self.light_active - 1)
      light = LIGHT_SHUTDOWN

    if light != self._blinker_log_last:
      if self._blinker_log_last in (LIGHT_LEFT, LIGHT_RIGHT):
        _l = 'L' if self._blinker_log_last == LIGHT_LEFT else 'R'
        print(f'[LCBlink] {_l} lasted {self._blink_frames} frames '
              f'(outL={int(CS.out.leftBlinker)} outR={int(CS.out.rightBlinker)} '
              f'hold={self.light_active})')
      self._blinker_log_last = light
      self._blink_frames = 0
    else:
      self._blink_frames += 1
    return light

  # ---------------------------------------------------------------- L428
  def _compute_highbeam_pulse(self, CS, hud_control):
    now = time.time()
    pulse = self.auto_lane_pulse
    _ih = getattr(CS, 'ihbc', 0)
    if _ih != 0:
      return _ih

    if hud_control.highBeamControlMode in (1, 2) and CS.CS1_HighBeamFlashReqSt == 1:
      pulse['max_pulses'] = hud_control.highBeamPulseCount
      pulse['active'] = True
      pulse['pulse_count'] = 0
      pulse['timer'] = now

    if pulse['active']:
      elapsed = now - pulse['timer']
      idx = int(elapsed / 0.1)
      if idx < pulse['max_pulses'] * 2:
        ihbc = IHBC_HIGH if idx % 2 == 0 else IHBC_LOW
        pulse['pulse_count'] = max(pulse['pulse_count'], (idx + 1) // 2)
      else:
        ihbc = IHBC_HIGH
        pulse['active'] = False
    else:
      ihbc = IHBC_HIGH

    if hud_control.highBeamControlMode == 0:
      ihbc = CS.ihbcstate
    elif hud_control.highBeamControlMode == 2 and CS.ihbcstate != 0 and not pulse['active']:
      ihbc = CS.ihbcstate
    return ihbc

  # ---------------------------------------------------------------- L455
  def _build_state_messages(self, CC, CS, hud_control, can_sends):
    # Keep the original message order. Drop any synthetic button sequence
    # left over from the previous session, not the driver's real gear input.
    if CS.netacc_session:
      up, down = self._compute_acc_buttons(CS, hud_control)
      left = self._compute_distance_button(CS)
    else:
      self.acc_hold_time = self.lcc_hold_time = self.a_left_time = 0
      self.lc_cancel_until = self.lc_turn_until = 0.0
      self.lc_engage_for_lc = False
      self.lc_state = LC_IDLE
      self._set_lc_permit(False)
      up = down = left = 0
    can_sends.append(create_control_GW_Fr01_15B(self.packer_pt, self.CAN, up=up, down=down, left=left, right=0))
    self._handle_debug_cmd(CS.netacc_session)
    if CS.netacc_session:
      self._update_stock_lanechange(CC, CS, hud_control)
      turn = self._compute_turn_light()
      gear = self._compute_gear_request(CS)
    else:
      turn = gear = None
    can_sends.append(create_control_BDCS_Fr16_114(self.packer_cam, self.CAN, CS.Fr16_114_raw_msg,
      gear_position=gear, gear_valid=1, counter=self.fr02_counter, turn_light=turn if turn else None,
      wiper_req=0, wiper_wash=False, wiper_mist=False, highbeam=False, highbeam_flash=False, bypass=False))
    if self.lc_state != self.lc_state_written:
      self.lc_state_written = self.lc_state
      self._queue_param('StockLcState', self.lc_state)

  def _build_longitudinal_state(self, CC, CS, can_sends):
    # 参考仓库 YJ-FIX52 实现：ACC 开启期间以 40 Hz 单源持续发送 bus0 0x193 状态帧。
    # b3[2:0] = 0x02 (ACCState=2 开；1.5s 握手窗口内 0x06)
    # b4 = SetSpeed (kph)，b6 = 0x41 (纵向目标有效 + 使能环)，其余位（含 b20）不动。
    stock = self._stock_193
    # D gear determines the existing status cadence, not session ownership.
    # Temporary overrides keep the session; an explicit end must not keep
    # announcing an active target while waiting for the upper layer to exit.
    publish = (self.send_193 and
               (self._authorization.longitudinal or str(CS.out.gearShifter) == 'drive')
               and stock is not None and len(stock) == 64 and self._cruise_status_target_valid)
    active = publish and CS.netacc_session
    now = self._guard_now_ns / 1e9
    if publish and now - self._193_t >= 0.025:
      if active:
        _b = bytearray(stock)
        _b[3] = (_b[3] & 0xF8) | (0x06 if self._longitudinal_rearm_active() else 0x02)
        _b[4] = int(self._cruise_target_kph_cached)
        _b[6] = 0x41
        data = bytes(_b)
      else:
        data = build_193_bytes(stock, active=False)
      can_sends.append((0x193, data, self.CAN.ECAN))
      self._last_193_sent = data
      self._193_t = now
    self._193_was_active = active

  def _finalize_control_frames(self, CS, messages):
    # 参考仓库链：0x08E（bus0/bus2 双发）、0x193（bus0 单源）、0x15B、0x114 全部放行。
    # 0x08E 仅清理未验证的 AEB 附加位并重算 CRC8，不篡改 lat_req/long_req。
    out = []
    for addr, data, bus in messages:
      if addr == 0x08E:
        if len(data) != 16 or bus not in (self.CAN.ECAN, self.CAN.CAM):
          continue
        data = bytearray(clear_aeb_08e(data))
        data[7] = cal_crc8(get_checksum_data(data))
        data = bytes(data)
      elif addr == 0x193:
        if len(data) != 64 or bus != self.CAN.ECAN:
          continue
      elif addr in (0x15B, 0x114):
        if len(data) != 8:
          continue
      else:
        continue
      out.append((addr, data, bus))
    return out

  # ---------------------------------------------------------------- L493
  @staticmethod
  def _compute_pilot_sys_state(CC, CS, eps_available, eps_active):
    # 恢复 c3l 原版: ACTIVE 只在 EPS 真的在控时发.
    # 之前改成"latActive 就恒发 ACTIVE"是为了绕开一个假死锁假设; 但 0x193 是 HMI
    # 显示帧, EPS 的 ADAS_Available/Active 由 0x08E 的请求位决定 (0x0B2 回报),
    # 与 NPilot_SysState 无关. 实测改了之后 EPS 认领率仍是 37.9%, 死锁假设不成立,
    # 副作用是 stock_lc 的 npilot_sys_state==1 判据永远不成立.
    if CC.latActive:
      state = NPILOT_SYS_ACTIVE if eps_active else NPILOT_SYS_STANDBY
    else:
      state = NPILOT_SYS_STANDBY if eps_available else NPILOT_SYS_OFF
    if not CS.acc_enabled and CS.lccButton:
      state = NPILOT_SYS_SUSPEND
    return state

  # ---------------------------------------------------------------- L514
  def _compute_acc_buttons(self, CS, hud_control):
    up, down = (0, 0)                                                     # L515
    # [AUTO-RESUME] 禁用 can_auto_enable_acc 自动 up=2 按键脉冲注入（仅保留真实加减键透传）
    if self.acc_hold_time > 0 and CS.acc_off == 0:                        # L518
      up = 2                                                              # L519
      self.acc_hold_time -= 1                                             # L520
    if CS.acc_speed_add_up != 0 and CS.acc_off == 0:                      # L521
      up = CS.acc_speed_add_up                                            # L522
      down = 0                                                            # L523
    if CS.acc_speed_add_down != 0:                                        # L524
      up = 0                                                              # L525
      down = CS.acc_speed_add_down                                        # L526
    return up, down

  def can_auto_enable_acc(self, current_speed, is_system_ready, is_brake_pressed,
                          is_accelerator_pressed, front_distance, auto_acc_resume,
                          auto_acc_resume_speed, crash_switch):
    if is_system_ready or front_distance is None or not is_brake_pressed:  # L780
      return False                                                        # L781
    if current_speed <= 0.1:                                              # L782
      return False                                                        # L783
    if crash_switch == 1 and front_distance > 0:                          # L784
      th = current_speed * 0.8                                            # L785
      if front_distance < th:                                             # L786
        return True                                                       # L787
    if auto_acc_resume == 1 and current_speed >= auto_acc_resume_speed:   # L788
      if is_accelerator_pressed:                                          # L789
        if self.acc_press_one_time == 0:                                  # L790
          self.acc_press_one_time = time.time()                           # L791
        else:
          self.acc_press_two_time = time.time()                           # L793
        return False                                                      # L794
      dt = self.acc_press_two_time - self.acc_press_one_time              # L796
      self.acc_press_one_time = 0                                         # L797
      self.acc_press_two_time = 5                                         # L798
      return 0 < dt < ACC_RESUME_TIME_WINDOW                              # L799
    return False

  # ---------------------------------------------------------------- L528
  def _compute_distance_button(self, CS):
    if CS.readtimedist in (2, 3, 4, 5) and CS.acc_enabled:
      self.a_left_time = 5
    if self.a_left_time > 0:
      self.a_left_time -= 1
      return 1
    return 0

  # ---------------------------------------------------------------- L535
  def _compute_gear_request(self, CS):
    if time.monotonic() < self.lc_cancel_until:
      return GEAR_REQ_R
    self.lcc_hold_time = max(0, self.lcc_hold_time - 1)
    if self.lcc_hold_time > 40 or 0 < self.lcc_hold_time <= 20:
      gear = GEAR_REQ_STOCK
    else:
      gear = None  # [AUTO-RESUME] 平时透传原车挡位请求字段，不广播 0 值挡位请求防冲突双闪
    if gear is not None and CS.gear_cc != 0 and self.lcc_hold_time == 0:
      gear = int(CS.gear_cc)
    return gear

  # ---------------------------------------------------------------- L546
  def stock_lc_engage(self):
    self.lcc_hold_time = GEAR_ACTIVATE_SEQUENCE_FRAMES
    print('[StockLC] CMD engage gear x2')

  # ---------------------------------------------------------------- L549
  def stock_lc_turnlight(self, direction):
    now = time.monotonic()
    self.lc_dir = 1 if direction == 1 else 2
    self.lc_turn_until = now + LC_HOLD_SEC
    self.lc_turn_t0 = now
    self.lc_engage_for_lc = False
    self.lc_rejected = False
    self._lc_wait_log_sec = -1
    self.lc_state = LC_TRIGGER
    self.lc_t0 = now
    print(f'[StockLC] CMD turnlight={4 if self.lc_dir == 1 else 2} (-> TRIGGER)')

  # ---------------------------------------------------------------- L560
  def stock_lc_cancel(self):
    self.lc_cancel_until = time.monotonic() + LC_CANCEL_HOLD_SEC
    print('[StockLC] CMD cancel (up shift)')

  # ---------------------------------------------------------------- L563
  def _compute_turn_light(self):
    now = time.monotonic()
    if now >= self.lc_turn_until:
      turn = 0
    elif now - self.lc_turn_t0 < LC_TURN_PRESTAGE_SEC:
      turn = 3 if self.lc_dir == 1 else 1
    else:
      turn = 4 if self.lc_dir == 1 else 2
    if turn != self._turn_log_last:
      self._turn_log_last = turn
      print(f'[LCTurn] CS1_TurnLightReqSt={turn} (dir={self.lc_dir})')
    return turn

  # ---------------------------------------------------------------- L575
  def _compute_eps_torque(self):
    t = time.monotonic() - self._eps_t0
    w = 2.0 * np.pi * EPS_TORQUE_HZ
    return float(EPS_TORQUE_AMP_NM * (0.7 * np.sin(w * t)
                                      + 0.3 * np.sin(2.3 * w * t + 1.0)))

  # ---------------------------------------------------------------- L579
  def _handle_debug_cmd(self, session_active):
    try:
      cmd = self.params.get_int('StockLcCmd')
    except Exception:
      return
    if not cmd:
      return
    self._queue_param('StockLcCmd', 0)
    if not session_active:
      return
    if cmd == 1:
      self.stock_lc_engage()
    elif cmd == 2:
      self.stock_lc_turnlight(1)
    elif cmd == 3:
      self.stock_lc_turnlight(2)
    elif cmd == 4:
      self.stock_lc_cancel()

  # ---------------------------------------------------------------- L595
  def _param_write_loop(self):
    while True:
      try:
        key, val, is_bool = self._param_q.get()
      except Exception:
        continue
      try:
        if is_bool:
          self.params.put_bool(key, val)
        else:
          self.params.put_int(key, val)
      except Exception:
        continue

  # ---------------------------------------------------------------- L608
  def _queue_param(self, key, val, is_bool=False):
    try:
      self._param_q.put_nowait((key, val, is_bool))
    except Exception:
      pass

  # ---------------------------------------------------------------- L613
  def _set_lc_permit(self, value):
    if value != self.lc_permit:
      self.lc_permit = value
      self._queue_param('StockLcPermit', value, is_bool=True)

  # ---------------------------------------------------------------- L617
  def _reject_stock_lanechange(self):
    self._set_lc_permit(False)
    self.lc_rejected = True
    self.lc_state = LC_FINISH
    self.lc_t0 = time.monotonic()

  # ---------------------------------------------------------------- L622
  def _manual_judge_enabled(self):
    try:
      s = self.params.get('StockLcJudgeManual')
      if isinstance(s, bytes):
        s = s.decode()
      return s != '0'
    except Exception:
      return True

  # ---------------------------------------------------------------- L630
  def _update_stock_lanechange(self, CC, CS, hud_control):
    try:
      if not self.params.get_bool('StockLcJudge'):
        return 0
    except Exception:
      return 0

    now = time.monotonic()
    _dir = 1 if CC.leftBlinker else (2 if CC.rightBlinker else 0)
    _stalk = _dir in (1, 2) and int(hud_control.laneChangeState) == 0
    _out_blink = bool(CS.out.leftBlinker or CS.out.rightBlinker)
    try:
      _min_kph = int(self.params.get_int('StockLcJudgeMinSpeed'))
    except Exception:
      _min_kph = 0

    _over_speed = _min_kph > 0 and CS.out.vEgo * CV.MS_TO_KPH < _min_kph
    _blocked = _over_speed or (_out_blink and not self._manual_judge_enabled())

    if _blocked and self.lc_state not in (LC_EXECUTE, LC_FINISH):
      if (self.lc_state in (LC_TRIGGER, LC_WAIT)
          or (self.lc_state == LC_ENGAGE and self.lc_engage_for_lc)):
        self.lc_state = LC_IDLE
        self.lc_t0 = now
        self.lc_engage_for_lc = False
      if self.lc_rejected:
        self.lc_rejected = False
        self._queue_param('StockLcDeny', False, is_bool=True)
      if _stalk:
        self._set_lc_permit(True)
      return 0

    # 域控 NPilot_SysState 恒为 4(SUSPEND_NNP)，==1 永不成立。
    # 放宽到 0/1/4，让 ACC 开启后就能发出 GEAR_REQ_STOCK 双击脉冲。
    _standby_ready = (STOCK_LC_AUTO_ENGAGE and bool(CS.acc_enabled)
                      and CS.npilot_sys_state in (0, 1, 4))
    if (not _stalk and self.lc_state in (LC_ENGAGE, LC_TRIGGER, LC_WAIT)
        and self.lc_engage_for_lc):
      self._reject_stock_lanechange()
      return 0

    if _dir in (1, 2):
      self.lc_dir = _dir

    if self.lc_state == LC_IDLE:
      if _standby_ready and now >= self.lc_retry_after:
        self.lc_engage_for_lc = False
        self.lcc_hold_time = GEAR_ACTIVATE_SEQUENCE_FRAMES
        self.lc_state = LC_ENGAGE
        self.lc_t0 = now
        print('[StockLC] engage gear x2 (acc on, npl=1, standby)')
        return 0

      if not _stalk:
        if self.lc_rejected and now < self.lc_reject_until:
          return 0
        if self.lc_rejected:
          self.lc_rejected = False
          self._queue_param('StockLcDeny', False, is_bool=True)
        self._set_lc_permit(False)
        return 0

      if self.lc_rejected:
        if now < self.lc_reject_until:
          return 0
        self.lc_rejected = False
        self._queue_param('StockLcDeny', False, is_bool=True)

      if CS.npilot_sys_state == 2:
        self.lc_state = LC_TRIGGER
        self.lc_turn_until = now + LC_HOLD_SEC
        self.lc_turn_t0 = now
        self.lc_t0 = now
        print(f'[StockLC] trigger turnlight={4 if self.lc_dir == 1 else 2} '
              f'(npl=2, for LC)')
        return 0

      if CS.npilot_sys_state == 3:
        return 0

      if STOCK_LC_AUTO_ENGAGE and CS.npilot_sys_state in (0, 1, 4):
        self.lc_engage_for_lc = True
        self.lcc_hold_time = GEAR_ACTIVATE_SEQUENCE_FRAMES
        self.lc_state = LC_ENGAGE
        self.lc_t0 = now
        print(f'[StockLC] engage gear x2 (npl={CS.npilot_sys_state}, for LC)')
        return 0
      return 0

    elif self.lc_state == LC_ENGAGE:
      if CS.npilot_sys_state == 2:
        if self.lc_engage_for_lc:
          self.lc_state = LC_TRIGGER
          self.lc_turn_until = now + LC_HOLD_SEC
          self.lc_turn_t0 = now
          self.lc_t0 = now
          print(f'[StockLC] trigger turnlight={4 if self.lc_dir == 1 else 2}')
        else:
          self.lc_state = LC_IDLE
          self.lc_t0 = now
          print('[StockLC] standby engage done (npl=2)')
      else:
        if not self.lc_engage_for_lc and not _standby_ready:
          self.lc_state = LC_IDLE
          self.lc_t0 = now
        elif now - self.lc_t0 > LC_ENGAGE_TIMEOUT_SEC:
          if self.lc_engage_for_lc:
            self._reject_stock_lanechange()
          else:
            self.lc_state = LC_IDLE
            self.lc_t0 = now
            self.lc_retry_after = now + LC_STANDBY_RETRY_SEC
            print('[StockLC] standby engage timeout, retry later')
      return 0

    elif self.lc_state == LC_TRIGGER:
      if now >= self.lc_turn_until:
        self.lc_state = LC_WAIT
        self.lc_t0 = now
      return 0

    elif self.lc_state == LC_WAIT:
      _lci = int(CS.lane_change_info)
      _wait = int(now - self.lc_t0)
      if _wait != self._lc_wait_log_sec:
        self._lc_wait_log_sec = _wait
        print(f'[StockLC] wait LCI={_lci} (t={_wait}s)')
      if _lci in (2, 6):
        self._set_lc_permit(True)
        self.lc_state = LC_EXECUTE
        self.lc_t0 = now
        print(f'[StockLC] permitted by stock (LCI={_lci})')
      elif _lci in (1, 3, 4, 7):
        print(f'[StockLC] rejected by stock (LCI={_lci})')
        self._reject_stock_lanechange()
      elif now - self.lc_t0 > LC_T_TOTAL_SEC:
        print(f'[StockLC] wait timeout, last LCI={_lci}')
        self._reject_stock_lanechange()
      return 0

    elif self.lc_state == LC_EXECUTE:
      _lci = int(CS.lane_change_info)
      if _lci in (3, 4):
        print(f'[StockLC] lane change end (LCI={_lci})')
        self.lc_state = LC_FINISH
        self.lc_t0 = now
        self.lc_finish_cancel_sent = False
      elif now - self.lc_t0 > LC_EXECUTE_TIMEOUT_SEC:
        print('[StockLC] execute timeout, force finish')
        self.lc_state = LC_FINISH
        self.lc_t0 = now
        self.lc_finish_cancel_sent = False
      return 0

    elif self.lc_state == LC_FINISH:
      self.lc_state = LC_IDLE
      self.lc_t0 = now
      self._set_lc_permit(False)
      return 0
    return 0

  # ---------------------------------------------------------------- L502
  def _monitor_acc_lcc_enable(self, CS):
    """rlog 上 0 次调用（死代码），保留以保持结构完整。"""
    if self.acc_enabled_pre is None:
      self.acc_enabled_pre = CS.acc_enabled
      self.acc_available_pre = CS.acc_available
      return
    _acc_on = CS.acc_enabled and not self.acc_enabled_pre
    _lcc_btn = bool(CS.out.cruiseState.lccButton) and self.lcc_button_pre is False
    _standby = (CS.npilot_sys_state == NPILOT_SYS_STANDBY
                and CS.acc_available and CS.acc_off == 0)
    if (_acc_on or _lcc_btn) and _standby:
      self.lcc_hold_time = GEAR_ACTIVATE_SEQUENCE_FRAMES
    self.acc_enabled_pre = CS.acc_enabled
    self.acc_available_pre = CS.acc_available

  # ---------------------------------------------------------------- L767
  def _build_hmi_event_messages(self, CS, can_sends):
    # 0x136 is receive/forward only until its payload/rate/auth contract is verified.
    self.lcc_button = CS.out.cruiseState.lccButton
    self.lcc_button_pre = self.lcc_button
    self.lcc_settle_frames = min(self.lcc_settle_frames + 1, LCC_BUTTON_SETTLE_FRAMES)
