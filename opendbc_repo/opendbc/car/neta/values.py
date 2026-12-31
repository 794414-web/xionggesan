#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""neta/values.py —— 明文还原版（替代 pyarmor 加密的 values.py）。

来源：交付包 `values.py.1shot.cdc.py`（pycdc 反编译）+ `values.py.1shot.das`（反汇编）
      + 运行时 dump（`dump_values2.py`：dataclass fields、CanBus 实例、DBC、FW_QUERY_CONFIG）。

明文版与加密版的差异（只有一处）
--------------------------------
模块末尾原本是：

    key_content = read_dbc_file('/data/data/test.md')
    key_content2 = get_combined_serial_md5()
    if key_content == key_content2:
        DBC = CAR.create_dbc_map()
    else:
        DBC = {'VCU_Fr05_0E3': 'John Doe', 'age': 30, 'is_student': False}   # 假字典

`DBC` 是假字典时 `CarControllerParams.__init__` 里 `CANDefine(DBC[...])` 直接崩，
这就是第三处硬件锁。明文版直接 `DBC = CAR.create_dbc_map()`。

`read_dbc_file` / `get_combined_serial_md5` 保留（其它模块会 import 它们），
但不再参与任何判据。
"""
from opendbc.feature_compat import environment_value
import hashlib
import os
import subprocess
import time
from dataclasses import dataclass, field
from enum import IntFlag, StrEnum
from typing import Dict, List, Union

from cereal import car
from panda import Panda

from opendbc.can import CANDefine, CANParser
from opendbc.car import (AngleSteeringLimits, Bus, CanBusBase, CarSpecs, DbcDict,
                         PlatformConfig, Platforms)
from opendbc.car.docs_definitions import CarDocs, CarHarness
from opendbc.car.fw_query_definitions import FwQueryConfig, Request, StdQueries

Ecu = car.CarParams.Ecu
NetworkLocation = car.CarParams.NetworkLocation
TransmissionType = car.CarParams.TransmissionType
GearShifter = car.CarState.GearShifter

HUD_MULTIPLIER = 0.718


# ---------------------------------------------------------------- L27
def get_combined_serial_md5():
  """设备指纹：md5(磁盘序列号 + panda 序列号)。只用于原版的激活码判据。

  注意 `wlan` 那行是 vendor 的遗留，算出来的值没进 md5（字节码里 BUILD_STRING
  只有两个占位）。这里照原样保留，不"修"。
  """
  try:
    serial = subprocess.getoutput("lsblk -d -o NAME,SERIAL | awk 'NR==2 {print $2}'").strip()
    panda_cnt = subprocess.getoutput('lsusb | grep "comma.ai panda" | wc -l')
    panda_type = 'unknow'
    panda = ''
    if panda_cnt == '0':
      panda_type = 'C3XL'
      panda = Panda.list()[0]
    if panda_cnt == '2' or panda_cnt == '1':
      panda_type = 'C3L'
      panda = subprocess.getoutput(
        ' sudo udevadm info -q property -n /dev/bus/usb/001/'
        '$(lsusb | grep "Bus 001.*comma.ai panda" | awk \'{gsub(":","",$4); print $4}\') '
        '| grep ID_SERIAL_SHORT | cut -d= -f2 ').strip()
    wlan = subprocess.getoutput(
      "cat /sys/class/net/wlan0/address || ifconfig wlan0 | grep ether | awk '{print $2}'").strip()
    combined = f'{serial}{panda}'
    return hashlib.md5(combined.encode('utf-8')).hexdigest()
  except subprocess.CalledProcessError:
    return None


# ---------------------------------------------------------------- L30
def read_dbc_file(dbc_path):
  """读 DBC 文件内容，并保持 atime/mtime 不变（CarController 的激活码判据用它）。

  Args:
      dbc_path (str): DBC 文件路径（绝对或相对）

  Returns:
      str: 文件内容（失败时返回 None）

  注意：`os.utime` 要求「文件属主或 root」。属主不是跑 openpilot 的用户时，
  这里会抛 PermissionError 然后返回 None —— 调用方拿到 None 就等于「文件不存在」。
  凡是拿它当车型判据的地方（原版 CanBus 的 c3l 判定）都会因此静默降级，别这么用。
  """
  try:
    st = os.stat(dbc_path)
    atime, mtime = st.st_atime, st.st_mtime
    with open(dbc_path, 'r', encoding='utf-8', errors='ignore') as f:
      content = f.read()
    os.utime(dbc_path, (atime, mtime))
    return content
  except Exception:
    return None


def read_text_quiet(path):
  """纯读文本，不做 utime（不依赖文件属主/权限），失败返回 None。只用于诊断。"""
  try:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
      return f.read().strip()
  except Exception:
    return None


BUS_OFFSET_FILE = environment_value('NETA_BUS_OFFSET_PATH', os.environ) or '/data/data/neta_bus_offset'
REDPANDA_FILE = '/data/data/redpanda.txt'


def neta_bus_offset():
  """总线基准偏移，默认 0（本车实测就是 0/1/2）。

  历史坑：原版按 /data/data/redpanda.txt 内容是否为 'c3l' 决定 +4（4/5/6），
  而判据函数 read_dbc_file 用 os.utime 保时间戳 —— 属主不是运行用户时返回 None，
  于是「文件写着 c3l、实际按非 c3l 跑」，控车成功依赖的是这个异常。
  一旦有人 chown 修好权限，总线立刻变 4/5/6，而本车 redPanda 的 safety_neta.h
  把 TX 白名单/fwd_hook/rx_hook 全按 0/2 写死 -> 帧全被拒、车当场不动。
  所以这里不再猜，只认显式文件：
    没有 /data/data/neta_bus_offset 或内容 0 -> 0/1/2（与 safety 表一致，本车正确）
    内容 4                              -> 4/5/6（必须先同步改 safety_neta.h 的表）
  """
  try:
    with open(BUS_OFFSET_FILE, 'r', encoding='utf-8') as f:
      v = int(f.read().strip())
    return v if v >= 0 else 0
  except Exception:
    return 0


# ---------------------------------------------------------------- L90
class CruiseButtons:
  RESUME = 5
  ACCEL = 4
  DECEL = 3
  CANCEL = 2
  SET = 1


# ---------------------------------------------------------------- L99
class RADAR:
  ARS410 = 'ars410_radar'
  ARS513 = 'ars513_radar'
  ChuHangRadar = 'ars513ch_radar'


# ---------------------------------------------------------------- L105
class CarControllerParams:
  STEER_STEP = 1
  ACC_CONTROL_STEP = 1
  STEER_MAX = 300
  STEER_DRIVER_MULTIPLIER = 3
  STEER_DRIVER_FACTOR = 1
  STEER_TIME_MAX = 360
  STEER_TIME_ALERT = STEER_TIME_MAX - 10
  STEER_TIME_STUCK_TORQUE = 1.9

  ACC_limit_scale = 1
  # feature history: 0x08E ACCEL_CMD 是 11 位字段，物理能力边界 ±1.62 m/s²
  #（R165 ②；R203 第三方 enc 范围 [-156,+149] counts ×0.01）。
  # 原 3.0 / -3.5 超界，EPS 会裁剪或拒收 —— 实车 accel 最低 -2.79 正是这段。
  ACCEL_MAX = 3.0 * ACC_limit_scale   # 回 C3L 原版
  ACCEL_MIN = -3.5 * ACC_limit_scale  # 回 C3L 原版

  ANGLE_LIMITS: AngleSteeringLimits = AngleSteeringLimits(
    450,
    ([0, 5, 25], [2.5, 1.5, 0.2]),
    ([0, 5, 25], [5, 2, 0.3]),
  )
  MAX_STEER_ANGLE = 360

  def __init__(self, CP):
    dv = CANDefine(DBC[CP.carFingerprint][Bus.pt])
    self.STEER_DRIVER_TAKEROVER = 2
    if CP.carFingerprint in NETA_CARS:
      self.LDW_STEP = 5
      self.ACC_HUD_STEP = 4
      self.STEER_DRIVER_ALLOWANCE = 2.0   # 0.8 过小: EPS 扭杆力矩含 ADAS 电机出力, 会自激误判驾驶员接管导致方向盘反复被抢
      self.STEER_DRIVER_TAKEROVER = 3.5
      self.STEER_DELTA_UP = 6
      self.STEER_DELTA_DOWN = 10
      self.shifter_values = dv.dv['VCU_Fr05_0E3']['VCU5_ActGear']


# ---------------------------------------------------------------- L170
class BydFlags(IntFlag):
  GEN1 = 1


# ---------------------------------------------------------------- L175
@dataclass
class NetaPlatformConfig(PlatformConfig):
  dbc_dict: DbcDict = field(
    default_factory=lambda: {Bus.pt: 'neta_s_canfd', Bus.radar: 'ars513_radar'})


# ---------------------------------------------------------------- L180
@dataclass(frozen=True, kw_only=True)
class NetaCarSpecs(CarSpecs):
  centerToFrontRatio: float = 0.45
  steerRatio: float = 15.6
  mass: float = 2100


# ---------------------------------------------------------------- L190
class CAR(Platforms):
  config: NetaPlatformConfig

  NETA_L_ARS513 = NetaPlatformConfig(
    [CarDocs('NETA L ARS513', 'All')],
    CarSpecs(mass=2070, wheelbase=2.81, steerRatio=15.84),
  )
  NETA_L_CH = NetaPlatformConfig(
    [CarDocs('NETA L CH', 'All')],
    CarSpecs(mass=2070, wheelbase=2.81, steerRatio=15.84),
  )
  NETA_L_VISION = NetaPlatformConfig(
    [CarDocs('NETA L VISION', 'All')],
    CarSpecs(mass=2070, wheelbase=2.81, steerRatio=15.84),
  )


NETA_CARS = {CAR.NETA_L_ARS513, CAR.NETA_L_CH, CAR.NETA_L_VISION}
CANFD_CAR = NETA_CARS


# ---------------------------------------------------------------- L225
FW_QUERY_CONFIG = FwQueryConfig(
  requests=[
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.UDS_VERSION_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.UDS_VERSION_RESPONSE],
      whitelist_ecus=[Ecu.eps],
      bus=0,
    ),
    Request(
      [StdQueries.TESTER_PRESENT_REQUEST, StdQueries.UDS_VERSION_REQUEST],
      [StdQueries.TESTER_PRESENT_RESPONSE, StdQueries.UDS_VERSION_RESPONSE],
      whitelist_ecus=[Ecu.adas, Ecu.electricBrakeBooster, Ecu.fwdRadar],
      bus=0,
    ),
  ],
)


# ---------------------------------------------------------------- L250
class CanBus(CanBusBase):
  """pt=0 / a=1 / cam=2，可被 /data/data/neta_bus_offset 显式覆盖（默认不偏移）。

  源码合同：原车 0x193 从 bus2 接收；主机 0x08E/0x193 仅向 bus0 发送。
  safety_neta.h 的 TX 表、RX 表和转发规则须与解析器/控制门控一起核对，
  不能把接收 bus2 解释成主机获准向 bus2 发送纵向请求。当前纵向保持关闭。
  默认 0/1/2；其它 offset 未经本套 safety 验证，ControlGuard 会拒绝授权。
  这些是当前源码约束，不代表相同源码已进入实体 Panda 或完成车辆验收。
  """

  def __init__(self, CP):
    super().__init__(CP, CP.carFingerprint)
    self.offset = neta_bus_offset()
    self.pt = 0 + self.offset
    self.a = 1 + self.offset
    self.cam = 2 + self.offset
    # 仅诊断，不参与任何判据
    self.redpanda = read_text_quiet(REDPANDA_FILE)
    if self.redpanda == 'c3l' and self.offset == 0:
      print('[neta_bus_offset] redpanda.txt=c3l，但本车总线固定 0/1/2（safety_neta.h 同源）；'
            '若要 4/5/6 请写 %s=4 并同步改 safety 表' % BUS_OFFSET_FILE)

  ECAN = property(lambda self: self.pt)
  ACAN = property(lambda self: self.a)
  CAM = property(lambda self: self.cam)


# ---------------------------------------------------------------- L275
# 原版：key_content == key_content2 才建 DBC，否则给假字典（第三处硬件锁）。
DBC = CAR.create_dbc_map()
