# -*- coding: utf-8 -*-
"""横向避让(独立层). 重建版: 只有 1 个场景(邻道大车避让) + 注入测试.

分层(和旧版一致, 这套骨架已验证过):
  build_context(读消息) -> 各场景(自己的判据/状态机) -> 仲裁(优先级/veto) -> 整形(平滑+限速)

符号约定: 设备坐标系, 米, **+y 向右**(与 path_xyz[:,1] / lane_planner_2 一致)。

===== 这几轮实车核过的事实, 别再踩 =====
1. 雷达 yRel 是"左正右负"(相对本车中心线); modelV2 的 laneLines.y 是"右正"
   -> radard 的 dPath = yRel + 车道中心y, **幅值可用、符号不可用**
   -> 判定"在哪一侧"一律只用 yRel 的符号。
2. 车型(typeclass)可用, 实测 40s 内 小车(1) 出现 1453 次、摩托(4) 出现过;
   但雷达对相当多目标报 0=点目标(护栏/墙/未分类)。
   typeclass 只在 liveTracks 里有(radarState 的 LeadData 没有这个字段)。
3. radarState 的 leadLeft/leadRight(单数)带 |vLead|>2.8m/s 过滤, 慢车/静止车看不到;
   要看邻道全部目标请用列表 leadsLeft/leadsRight(实测 2/6 条), 或直接扫 liveTracks。
4. planner 的 v_ego 被 clip 到 >=1.0m/s, 判断"真的停车"必须用 carState.vEgo。
5. carrotMan 没有 atc_active 字段(实测), 真信号是 atcType/activeCarrot;
   carState 的 leftBlindspot/rightBlindspot 本车没有接(恒 False), 该用
   carrotMan.leftBlind/rightBlind + modelV2.meta.left/rightFrontBlind。
6. 面板文本每帧变化会让 UI 卡: 诊断只放进"状态性"的 block 原因码, 不要累计计数。
"""

import re

import numpy as np

from cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
# 车辆类型/车道判定统一参照 radar_speed_lib (全车同一套标准)
from openpilot.selfdrive.controls.lib.radar_speed_lib import TARGET_TYPE_CONFIG, LANE_PARAMS

# how often params are re-read, in planner ticks (planner runs at modelV2 rate)
PARAM_PERIOD_TICKS = 20

# 车辆类型 id (与 radar_speed_lib.TARGET_TYPE_CONFIG 的 key 一致)
TYPE_POINT, TYPE_CAR, TYPE_TRUCK, TYPE_PED, TYPE_MOTO, TYPE_BIKE, TYPE_WIDE, TYPE_UNKNOWN = range(8)
LARGE_TYPES = (TYPE_TRUCK, TYPE_WIDE)   # 卡车 / 宽目标 = "大车"

SCENARIO_CN = {
  "cut_in": "邻道切入避让",
  "lane_obstacle": "本车道障碍绕行",
  "slow_lead": "高速慢车绕行",
  "straddle": "前车贴线防守",
  "adj_large": "邻道大车避让",
  "curve_obstacle": "弯道内绕行",
  "follow_offset": "跟车错位(大车)",
  "narrow_target": "窄目标余量",
  "narrow_lane": "窄道通过",
  "debug": "注入测试",
}


def scenario_sort_key(name):
  """面板/调试行排序: Sxx 数字优先, 注入测试排最后, 其它 900"""
  if str(name) == "debug":
    return 999
  m = re.match(r'^s(\d+)$', str(name))
  return int(m.group(1)) if m else 900


def type_desc(type_id):
  config = TARGET_TYPE_CONFIG.get(int(type_id))
  return config[2] if config else "未知"


def classify_lane(y_rel):
  """按 radar_speed_lib 的车道阈值判定, 返回 (lane_type, side)。

  约定与 radar_speed_lib / blindspot_radar_lib 一致: yRel 左正右负。
  same < 1.8m <= adjacent < 2.8m <= far < 5.0m <= very_far
  """
  dist = abs(y_rel)
  if dist < LANE_PARAMS['same_lane_threshold']:
    return 'same', 'center'
  side = 'left' if y_rel > 0 else 'right'
  if dist < LANE_PARAMS.get(f'{side}_adjacent_threshold', 2.8):
    return 'adjacent', side
  if dist < LANE_PARAMS.get(f'{side}_far_threshold', 5.0):
    return 'far', side
  return 'very_far', side


def read_param(params, key, default=0.0):
  """Defensive param read: never raises (未知 key / 未设置都返回默认值)"""
  try:
    raw = params.get(key)
  except Exception:
    return default
  if raw is None:
    return default
  try:
    text = raw.decode() if isinstance(raw, (bytes, bytearray)) else str(raw)
    return float(text)
  except Exception:
    return default


def block_cn(code):
  """把场景的未触发原因翻成中文(仅面板显示, 不参与决策)"""
  text = str(code)
  fixed = {
    "off": "未启用", "ok": "条件已满足", "on": "正在执行",
    "holding": "条件成立, 计时中",
    "atc": "ATC 介入中, 暂停避让", "desire": "变道中, 暂停避让",
    "side": "绕行侧不安全", "release": "条件已消失", "passing": "正在超越",
    "holdMax": "保持超时", "noLead": "本车道没有前车",
    "carMoving": "仅停车时有效", "inj": "正在注入固定偏移",
    "noAdj": "邻道没有车", "both": "两侧都有大车, 不动",
    "noLane": "车道线不足, 不猜方向",
    "noStraddle": "前车没贴线", "noCutIn": "没有切入目标",
    "noLaneLine": "无车道线, 切入检测停用",
    "noBigLead": "本道前方没有大车", "noNarrow": "没有窄目标",
    "noType": "类型识别关闭", "noLaneWidth": "车道宽未知",
    "noObstacle": "本道前方没有障碍", "noSlowLead": "本道前方没有明显慢车",
  }
  if text in fixed:
    return fixed[text]
  m = re.match(r'^gap([0-9.]+)$', text)
  if m:
    return "只比前车快 %.1fm/s(需≥4 或前车近静止)" % float(m.group(1))
  m = re.match(r'^cool([0-9.]+)$', text)
  if m:
    return "冷却中 %.1fs" % float(m.group(1))
  m = re.match(r'^curve([0-9.]+)$', text)
  if m:
    return "弯道曲率 %.4f 不够(需≥0.0035)" % float(m.group(1))
  m = re.match(r'^noBig:(.+)$', text)
  if m:
    return "邻道有车但不算大车(%s)" % m.group(1)
  m = re.match(r'^hold([0-9.]+)/([0-9.]+)$', text)
  if m:
    return "条件成立, 计时 %.1f/%.1fs" % (float(m.group(1)), float(m.group(2)))
  m = re.match(r'^lane([0-9.]+)$', text)
  if m:
    return "车道 %.1fm, 余量不够" % float(m.group(1))
  # 注意: 停车时 carState.vEgo 会在 -0.0/+0.0 之间抖, "%.0f" % -0.0 = "-0",
  # 于是原因码会变成 "v-0" -> 旧正则只认数字、匹配不上就露出原文 ->
  # 面板上这一行会在 "v-0" 和 "车速 0km/h 未到门槛" 之间来回闪(实车复现)。
  # 正则容忍负号 + 取绝对值, 两种零都归一成同一句。
  m = re.match(r'^v(-?[0-9.]+)$', text)
  if m:
    return "车速 %.0fkm/h 未到门槛" % abs(float(m.group(1)))
  return text


# ---------------------------------------------------------------- 消息读取
def _num(src, name, default=0.0):
  try:
    return float(getattr(src, name))
  except Exception:
    return default


def _flag(src, name):
  try:
    return bool(getattr(src, name))
  except Exception:
    return False


def _lead(src, name):
  """单数前车字段: 只在 status=True 时返回"""
  try:
    lead = getattr(src, name)
  except Exception:
    return None
  try:
    return lead if lead.status else None
  except Exception:
    return None


def _lead_list(radar, name):
  """radard 的列表型前车(leadsCenter / leadsLeft / leadsRight)。

  这三张表 radard 已按车道分好组(判据 in_lane_prob > 0.1):
    leadsCenter     -> 车心仍在我道内(含轻度骑线)
    leadsLeft/Right -> 车心已越过我车道线(侵入我道的重车在这里)
  单数版 leadLeft/leadRight 带 |vLead| > 2.8m/s 过滤(慢车/静止车看不到), 所以用列表。
  """
  if radar is None:
    return []
  try:
    items = getattr(radar, name)
  except Exception:
    return []
  out = []
  for item in items:
    try:
      if float(item.dRel) <= 0.0:
        continue
    except Exception:
      continue
    out.append(item)
  return out


def _extract_cut_ins(radar):
  """radarState.leadsCutIn 是列表: 取出所有 status=True 的切入目标"""
  out = []
  if radar is None:
    return out
  try:
    items = radar.leadsCutIn
  except Exception:
    return out
  for item in items:
    try:
      if item.status:
        out.append(item)
    except Exception:
      continue
  return out


def _extract_targets(sm):
  """liveTracks 原始雷达点 -> 统一目标字典(唯一带 typeclass 的来源)

  注意 dRel: 雷达解析层做了 max(0, x + install_offset), 所以"正好并排/略靠后"的
  目标会报 dRel = 0(不是负数)。这些点对"邻道大车避让"很关键(并行那一刻), 所以只
  丢填充点(trackId=255/无效), 保留 dRel=0 的有效跟踪。
  """
  try:
    points = sm['liveTracks'].points
  except Exception:
    return []
  targets = []
  for i in range(len(points)):
    try:
      point = points[i]
      d_rel = float(point.dRel)
      y_rel = float(point.yRel)
    except Exception:
      continue
    track_id = int(_num(point, 'trackId', -1))
    if d_rel < 0.0:
      d_rel = 0.0
    if d_rel <= 0.0 and not (0 <= track_id < 255):
      continue          # 填充点/无效跟踪
    lane, side = classify_lane(y_rel)
    targets.append({
      'd': d_rel,
      'y': y_rel,
      'v': _num(point, 'vLead', 0.0),
      'a': _num(point, 'aLead', 0.0),
      'type': int(_num(point, 'typeclass', TYPE_UNKNOWN)),
      'id': track_id,
      'measured': bool(_num(point, 'measured', 0.0)),
      'lane': lane,
      'side': side,
    })
  return targets


def _road_edge_valid(md):
  """道路边界是否可信: 看 roadEdgeStds(越小越可信)。

  默认不可信 -> 场景就不拿边界去收紧限幅(只用车道线/车道宽), 宁可保守。
  实测车位时 stds ≈ 3.7/2.7(明显不可信), 所以阈值取 1.5。
  """
  try:
    stds = [float(x) for x in md.roadEdgeStds]
  except Exception:
    return False
  return len(stds) >= 2 and max(stds) < 1.5


class AvoidContext:
  """Read only snapshot handed to the scenarios, rebuilt every planner tick."""

  def __init__(self, v_ego=0.0, dt=DT_MDL, t_idxs=None, path_xyz=None,
               lane_width=0.0, lane_width_left=0.0, lane_width_right=0.0,
               lead_one=None, lead_left=None, lead_right=None, cut_in=None, cut_ins=None,
               leads_center=None, leads_left=None, leads_right=None,
               blindspot_left=False, blindspot_right=False,
               oem_blind_left=False, oem_blind_right=False,
               front_blind_left=False, front_blind_right=False,
               desire=None, atc_active=False, curve_speed=0.0,
               curvature=0.0, lane_line_probs=None,
               road_edge_left=0.0, road_edge_right=0.0, road_edge_valid=False,
               targets=None, type_filter=True, v_ego_car=None):
    self.v_ego = float(v_ego)
    self.dt = float(dt)
    self.t_idxs = np.zeros(0) if t_idxs is None else t_idxs
    self.path_xyz = np.zeros((0, 3)) if path_xyz is None else path_xyz

    self.lane_width = float(lane_width)
    self.lane_width_left = float(lane_width_left)
    self.lane_width_right = float(lane_width_right)

    self.lead_one = lead_one
    self.lead_left = lead_left
    self.lead_right = lead_right
    self.cut_in = cut_in
    self.cut_ins = [] if cut_ins is None else list(cut_ins)
    if self.cut_in is None and self.cut_ins:
      self.cut_in = self.cut_ins[0]
    # radard 按车道分好组的三张列表(见 _lead_list)
    self.leads_center = [] if leads_center is None else list(leads_center)
    self.leads_left = [] if leads_left is None else list(leads_left)
    self.leads_right = [] if leads_right is None else list(leads_right)

    self.blindspot_left = bool(blindspot_left)
    self.blindspot_right = bool(blindspot_right)
    # 本车原厂 ADAS 的侧向警告(变道辅助 LCA / 开门预警 DOW): 只采集/显示, **不参与决策**。
    # 行驶中是否真会被赋值还没验证(可能是常 0, 也可能是无效非 0) -> 验证通过前不接入判断。
    self.oem_blind_left = bool(oem_blind_left)
    self.oem_blind_right = bool(oem_blind_right)
    self.front_blind_left = bool(front_blind_left)
    self.front_blind_right = bool(front_blind_right)

    self.desire = desire
    self.atc_active = bool(atc_active)
    # curve_speed = carrotMan.vTurnSpeed: 实测语义是导航转弯限速(停车时也有 -39),
    # **不是**弯道曲率 -> 保留只为诊断兼容, 任何判断都不要用它。
    self.curve_speed = float(curve_speed)
    # 真曲率: modelV2.action.desiredCurvature (1/m, 直道实测 0)。正=左弯。
    self.curvature = float(curvature)
    # 车道线质量: modelV2.laneLineProbs。radard 的切入检测要求 [1]>0.5 且 [2]>0.5,
    # 所以这里也用它来判断"切入检测是否在线"(否则永远分不清"没车"和"检测停用")。
    probs = [] if lane_line_probs is None else [float(x) for x in lane_line_probs]
    self.lane_line_probs = probs
    self.lane_line_available = len(probs) > 2 and probs[1] > 0.5 and probs[2] > 0.5
    # 道路边界(模型给的到边界距离): 只在模型自己说可信时才用来收紧限幅
    self.road_edge_left = float(road_edge_left)
    self.road_edge_right = float(road_edge_right)
    self.road_edge_valid = bool(road_edge_valid)

    self.targets = [] if targets is None else targets
    self.type_filter = bool(type_filter)
    # 原始车速: planner 的 v_ego 有 1.0m/s 下限, 判断"是否真的静止"要用 carState.vEgo
    self.v_ego_car = self.v_ego if v_ego_car is None else float(v_ego_car)

  @property
  def v_ego_kph(self):
    return self.v_ego * 3.6

  @property
  def v_ego_car_kph(self):
    return self.v_ego_car * 3.6

  def is_large(self, type_id):
    """雷达明确判定为卡车/宽目标(类型识别关闭时一律 False, 不臆测)"""
    return bool(self.type_filter) and int(type_id) in LARGE_TYPES

  @staticmethod
  def lead_right_pos(lead):
    """前车相对"本车中心线"的横向位置, 右正左负(与 path_xyz[:,1] / 偏移同一套约定)。

    雷达 yRel 是"左正右负"(见 radar_speed_lib / blindspot_radar_lib), 这里取负号换算。
    不要用 dPath 判左右: fork 的 dPath = yRel + 车道中心y 把两套符号相加了,
    幅值可信、符号不可信(实测 dPath = yRel + 中心, 正好是真实值的相反数)。
    只有拿不到 yRel 时才退回 dPath。
    """
    if lead is None:
      return 0.0
    try:
      raw = lead.get('yRel', None) if isinstance(lead, dict) else getattr(lead, 'yRel', None)
      if raw is not None:
        return -float(raw)
    except Exception:
      pass
    return AvoidContext.lead_value(lead, 'dPath', 0.0)

  @staticmethod
  def lead_active(lead):
    if lead is None:
      return False
    try:
      if isinstance(lead, dict):
        return bool(lead.get('status', False))
      return bool(lead.status)
    except Exception:
      return False

  @staticmethod
  def lead_value(lead, name, default=0.0):
    if lead is None:
      return default
    try:
      if isinstance(lead, dict):
        return float(lead.get(name, default))
      return float(getattr(lead, name))
    except Exception:
      return default

  def type_of_lead(self, lead, tol=2.0):
    """LeadData 里**没有** typeclass(实测), 车型只在 liveTracks 里有。

    所以只能按纵向距离去 liveTracks 里找同一个目标(容差 tol 米), 找不到就返回
    UNKNOWN —— 需要"只对某类车生效"的场景用这个方法, 不要凭空假设类型。
    """
    if lead is None:
      return TYPE_UNKNOWN
    d_rel = self.lead_value(lead, 'dRel', -1.0)
    if d_rel < 0.0:
      return TYPE_UNKNOWN
    best = TYPE_UNKNOWN
    best_diff = tol
    for target in self.targets:
      diff = abs(target['d'] - d_rel)
      if diff <= best_diff and abs(target['y']) < 2.8:      # 只匹配本道附近的目标
        best = int(target['type'])
        best_diff = diff
    return best


def build_context(sm, carrot, v_ego, t_idxs, path_xyz,
                  lane_width=0.0, lane_width_left=0.0, lane_width_right=0.0,
                  curve_speed=0.0, dt=DT_MDL, type_filter=True):
  """Assemble the snapshot from the message bus. 纯读消息, 不做任何判断。"""
  md = sm['modelV2']
  cs = sm['carState']
  meta = md.meta

  try:
    radar = sm['radarState']
  except Exception:
    radar = None

  cut_ins = _extract_cut_ins(radar)

  # ATC: carrotMan 没有 atc_active 字段(实测), 真信号是 atcType/activeCarrot
  atc_type = ""
  try:
    atc_type = str(getattr(carrot, 'atcType', '') or '')
  except Exception:
    atc_type = ""
  atc_active = (atc_type not in ('', 'none')) or (_num(carrot, 'activeCarrot', 0) != 0)

  return AvoidContext(
    v_ego=v_ego,
    dt=dt,
    t_idxs=t_idxs,
    path_xyz=path_xyz,
    lane_width=lane_width,
    lane_width_left=lane_width_left,
    lane_width_right=lane_width_right,
    lead_one=_lead(radar, 'leadOne') if radar is not None else None,
    lead_left=_lead(radar, 'leadLeft') if radar is not None else None,
    lead_right=_lead(radar, 'leadRight') if radar is not None else None,
    leads_center=_lead_list(radar, 'leadsCenter'),
    leads_left=_lead_list(radar, 'leadsLeft'),
    leads_right=_lead_list(radar, 'leadsRight'),
    cut_in=cut_ins[0] if cut_ins else None,
    cut_ins=cut_ins,
    # 侧向盲区: carState 的两个开关本车没接(恒 False), 用 carrotMan + 模型前盲区
    blindspot_left=_flag(carrot, 'leftBlind') or _num(meta, 'leftFrontBlind', 0) > 0,
    blindspot_right=_flag(carrot, 'rightBlind') or _num(meta, 'rightFrontBlind', 0) > 0,
    # 本车原厂 ADAS: 变道辅助(LCA) / 开门预警(DOW) 的左右警告 —— 只采集, 给验证脚本显示用;
    # 未上路验证前不参与任何决策(oem_blind_* 目前没有任何场景读它)。
    oem_blind_left=(_num(cs, 'aDCS8LCALeftWarnSt', 0) != 0 or _num(cs, 'aDCS8DOWLeftWarnState', 0) != 0),
    oem_blind_right=(_num(cs, 'aDCS8LCARightWarnSt', 0) != 0 or _num(cs, 'aDCS8DOWRightWarnState', 0) != 0),
    front_blind_left=_num(meta, 'leftFrontBlind', 0) > 0,
    front_blind_right=_num(meta, 'rightFrontBlind', 0) > 0,
    desire=getattr(meta, 'desire', None),
    atc_active=atc_active,
    curve_speed=curve_speed,
    # 真曲率用 modelV2.action.desiredCurvature (直道实测 0, 正=左弯);
    # carrotMan.vTurnSpeed 语义是导航转弯限速, 只能看不能算 -> 见 AvoidContext 注释
    curvature=_num(getattr(md, 'action', None), 'desiredCurvature', 0.0),
    lane_line_probs=[float(x) for x in getattr(md, 'laneLineProbs', [])],
    road_edge_left=_num(meta, 'distanceToRoadEdgeLeft', 0.0),
    road_edge_right=_num(meta, 'distanceToRoadEdgeRight', 0.0),
    road_edge_valid=_road_edge_valid(md),
    targets=_extract_targets(sm),
    type_filter=type_filter,
    v_ego_car=_num(cs, 'vEgo', v_ego),
  )


# ------------------------------------------------------------------ 场景基类
class Scenario:
  """One self contained avoidance case.

  Subclasses own all of their conditions, limits, exit criteria and interlocks.
  """

  name = "base"
  priority = 0
  enable_key = None

  def __init__(self):
    self.enabled = False
    # 本拍没触发的原因(纯调试显示, 不参与任何决策)
    self.block = "off"

  def _block(self, reason):
    """记录原因并返回 0.0, 便于写成 `return self._block("...")`"""
    self.block = reason
    return 0.0

  def update_params(self, params):
    if self.enable_key is not None:
      self.enabled = int(read_param(params, self.enable_key, 0)) != 0

  def reset(self):
    pass

  def target(self, ctx):
    """Desired lateral offset in meters (+ = right). 0.0 means 'not active'."""
    return 0.0

  def veto(self, ctx):
    """True -> drop every offset this tick (hard escape hatch)."""
    return False


class DebugConstantScenario(Scenario):
  """注入测试: 输出一个固定偏移, 用来验证"偏移到底有没有作用到方向盘"。

  硬安全: 只在车真的静止时有效(否则一个忘记关的开关会一直偏)。
  """

  name = "debug"
  priority = 1
  enable_key = "LateralAvoidDebugMode"

  MAX_SPEED_KPH = 1.0

  def __init__(self):
    super().__init__()
    self.offset = 0.0

  def update_params(self, params):
    super().update_params(params)
    self.offset = read_param(params, "LateralAvoidDebug", 0.0) * 0.01

  def target(self, ctx):
    if not self.enabled:
      self.block = "off"
      return 0.0
    # 用原始车速判断是否真的静止(planner 的 v_ego 有 1.0m/s 下限, 不能用来判断)
    if ctx.v_ego_car_kph > self.MAX_SPEED_KPH:
      return self._block("carMoving")
    self.block = "inj"
    return self.offset


class LaneObstacleScenario(Scenario):
  """本车道障碍绕行: 本车道前方有"近似静止的车"或"明显比我慢的车"时, 向空闲侧绕开。

  这是原来两个场景(静止车绕行 / 高速慢车绕行)的合并版: 动作、安全、退出完全一样,
  只有"什么算障碍"不同, 所以用一个类 + 两条判据, 而不是两份状态机各写一遍。

  目标来源: radarState.leadsCenter(车心仍在我道内的目标, radard 已按车道分好组)
            + leadOne(模型/视觉前车兜底)。不用单数 leadLeft/leadRight(带
            |vLead|>2.8m/s 过滤, 慢车/静止车看不到)。

  障碍判据(满足其一):
    a) 近似静止: vLead <= V_LEAD_MAX(3m/s)                    -> 进入计时 0.6s(更紧急)
    b) 明显更慢: vLead > 3m/s 且 v_ego - vLead >= V_GAP_MIN(4m/s) -> 进入计时 1.5s

  进入(需持续 ENTER_HOLD):
    * 前车 dRel 在 D_MIN..D_MAX, 车速在 SPEED_MIN..SPEED_MAX
    * 非 ATC / 非变道, 车道 >= MIN_LANE_WIDTH
    * 绕行侧安全(无盲区/前盲区, 该侧邻道 NEIGHBOUR_NEAR_D 内无车), 车道余量 >= MIN_USEFUL_OFFSET

  动作: 向"远离前车横向位置"的一侧偏 OFFSET(默认 45cm), 受车道余量限制;
        前车居中时偏向更宽的一侧; 首选侧不安全且 Swap=1 时换另一侧(仅前车居中时)。
  退出: 正在超越(前车近于 PASS_D 且我在动) -> 退出 + 冷却 RECHECK_S
        条件消失持续 RELEASE_HOLD_S -> 退出; 保持超过 HOLD_MAX_S -> 退出
  安全: 每拍复查绕行侧, 不安全立即放弃(保持零输出)
  参数: LateralAvoidS01(开关) / S01Offset(cm) / S01Dir(-1左 0自动 1右) / Swap(换边)
  """

  name = "lane_obstacle"
  priority = 80
  enable_key = "LateralAvoidS01"

  SPEED_MIN_KPH = 30.0
  SPEED_MAX_KPH = 130.0
  D_MIN = 12.0
  D_MAX = 80.0
  V_LEAD_MAX = 3.0            # m/s: 近似静止
  CROSS_EXTRA = 0.35          # m: Cross=1(允许压线)时限幅的放宽量
  V_GAP_MIN = 4.0             # m/s: 明显比我慢
  ENTER_HOLD_STATIC = 0.6
  ENTER_HOLD_SLOW = 1.5
  RELEASE_HOLD_S = 1.5
  RECHECK_S = 4.0
  HOLD_MAX_S = 25.0
  PASS_D = 8.0                # 前车近于此且我在动 => 正在超越
  MIN_PASS_KPH = 8.0
  MIN_LANE_WIDTH = 3.0
  CAR_HALF_WIDTH = 0.9
  CLEARANCE = 0.30
  MIN_USEFUL_OFFSET = 0.30
  NEIGHBOUR_NEAR_D = 15.0
  LEAD_LATERAL_DEADBAND = 0.3

  def __init__(self):
    super().__init__()
    self.offset = 0.45
    self.direction = 0
    self.swap_lane = True
    self.engaged = False
    self.direction_locked = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.hold_elapsed = 0.0
    self.cooldown = 0.0
    self.held_offset = 0.0

  def update_params(self, params):
    super().update_params(params)
    self.offset = abs(read_param(params, "LateralAvoidS01Offset", 45.0)) * 0.01
    self.direction = int(read_param(params, "LateralAvoidS01Dir", 0))
    self.swap_lane = int(read_param(params, "LateralAvoidSwap", 1)) != 0
    # 允许压线: 打开后限幅放宽 CROSS_EXTRA(一侧车轮可越过车道线)。
    # UI 上一直有这个控件, 但重写后没人读了 -> 重新接上。
    self.allow_cross = int(read_param(params, "LateralAvoidCross", 0)) != 0

  def reset(self):
    self.engaged = False
    self.direction_locked = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.hold_elapsed = 0.0
    self.cooldown = 0.0
    self.held_offset = 0.0

  def _disengage(self):
    self.engaged = False
    self.direction_locked = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.hold_elapsed = 0.0
    self.cooldown = self.RECHECK_S
    self.held_offset = 0.0

  # ---- 判据 ------------------------------------------------------------
  def _leads(self, ctx):
    """本车道的候选前车: leadsCenter + leadOne(去重)

    leadsCenter 是 radard 判"车心仍在我道内"的一组(含轻度骑线);
    leadOne 可能是纯视觉前车(模型给的目标), 去重后一起看。
    """
    out = list(ctx.leads_center)
    if ctx.lead_active(ctx.lead_one):
      d_one = ctx.lead_value(ctx.lead_one, 'dRel', -999.0)
      if not any(abs(ctx.lead_value(lead, 'dRel', -998.0) - d_one) < 1.5 for lead in out):
        out.append(ctx.lead_one)
    return out

  def _find(self, ctx):
    """选一个"值得绕"的障碍前车。返回 (lead 或 None, 不动的原因, 需要的进入时间)"""
    if not (self.SPEED_MIN_KPH <= ctx.v_ego_car_kph <= self.SPEED_MAX_KPH):
      return None, "v%.0f" % max(0.0, ctx.v_ego_car_kph), 0.0
    if ctx.atc_active:
      return None, "atc", 0.0
    if ctx.desire is not None and ctx.desire != log.Desire.none:
      return None, "desire", 0.0
    if ctx.lane_width < self.MIN_LANE_WIDTH:
      return None, "lane%.1f" % ctx.lane_width, 0.0

    nearest = None
    best = None
    for lead in self._leads(ctx):
      d_rel = ctx.lead_value(lead, 'dRel', 0.0)
      if d_rel <= 0.0:
        continue
      if nearest is None or d_rel < ctx.lead_value(nearest, 'dRel', 1e9):
        nearest = lead
      if not (self.D_MIN <= d_rel <= self.D_MAX):
        continue
      v_lead = ctx.lead_value(lead, 'vLead', ctx.v_ego_car)
      if v_lead <= self.V_LEAD_MAX:
        need = self.ENTER_HOLD_STATIC
      elif (ctx.v_ego_car - v_lead) >= self.V_GAP_MIN:
        need = self.ENTER_HOLD_SLOW
      else:
        continue
      if best is None or d_rel < ctx.lead_value(best[0], 'dRel', 1e9):
        best = (lead, need)

    if best is not None:
      return best[0], "ok", best[1]
    if nearest is None:
      return None, "noLead", 0.0
    d_rel = ctx.lead_value(nearest, 'dRel', 0.0)
    if not (self.D_MIN <= d_rel <= self.D_MAX):
      return None, "d%.0f" % d_rel, 0.0
    gap = ctx.v_ego_car - ctx.lead_value(nearest, 'vLead', ctx.v_ego_car)
    return None, "gap%.1f" % gap, 0.0

  def _is_passing(self, ctx):
    """已经在超越障碍: 本车道有目标近于 PASS_D 且我在动"""
    for lead in self._leads(ctx):
      if ctx.lead_value(lead, 'dRel', 999.0) < self.PASS_D:
        return ctx.v_ego_car_kph > self.MIN_PASS_KPH
    return False

  def _offset_limit(self, ctx):
    """车道余量允许的最大偏移(m); Cross=1 时放宽到允许一侧车轮压线"""
    room = (ctx.lane_width - 2.0 * self.CAR_HALF_WIDTH) / 2.0
    extra = self.CROSS_EXTRA if getattr(self, 'allow_cross', False) else 0.0
    return max(0.0, room + extra - self.CLEARANCE)

  def _choose_direction(self, ctx, lead):
    if self.direction != 0:
      return self.direction
    lead_y = ctx.lead_right_pos(lead)            # 右正左负
    if abs(lead_y) > self.LEAD_LATERAL_DEADBAND:
      return -1 if lead_y > 0 else 1             # 障碍偏右 -> 向左绕
    left = ctx.lane_width_left if ctx.lane_width_left > 0 else ctx.lane_width
    right = ctx.lane_width_right if ctx.lane_width_right > 0 else ctx.lane_width
    return -1 if left >= right else 1

  def _side_clear(self, ctx, direction):
    # 只用 fork 盲区 + 模型前盲区; 原厂 LCA/DOW(ctx.oem_blind_*) 还在验证, 不参与决策
    if direction < 0:
      if ctx.blindspot_left or ctx.front_blind_left:
        return False
      neighbours = ctx.leads_left
    else:
      if ctx.blindspot_right or ctx.front_blind_right:
        return False
      neighbours = ctx.leads_right
    for lead in neighbours:
      if ctx.lead_active(lead) and ctx.lead_value(lead, 'dRel', 999.0) < self.NEIGHBOUR_NEAR_D:
        return False
    return True

  def _pick_side(self, ctx, lead):
    """首选方向; Swap 打开且障碍居中时, 首选侧不安全则换另一侧。

    障碍明显偏在一侧时绝不翻到另一侧去, 那等于朝障碍走。
    """
    first = self._choose_direction(ctx, lead)
    if self._side_clear(ctx, first) and self._offset_limit(ctx) >= self.MIN_USEFUL_OFFSET:
      return first
    if not self.swap_lane:
      return 0
    if abs(ctx.lead_right_pos(lead)) > self.LEAD_LATERAL_DEADBAND:
      return 0
    other = -first
    if self._side_clear(ctx, other) and self._offset_limit(ctx) >= self.MIN_USEFUL_OFFSET:
      return other
    return 0

  # ---- 输出 ------------------------------------------------------------
  def target(self, ctx):
    if not self.enabled:
      self.reset()
      self.block = "off"
      return 0.0

    dt = ctx.dt
    self.cooldown = max(0.0, self.cooldown - dt)

    lead, reason, enter_need = self._find(ctx)
    want = lead is not None

    if want:
      self.enter_timer = min(self.enter_timer + dt, enter_need)
      self.release_timer = 0.0
    else:
      self.enter_timer = 0.0
      self.release_timer = min(self.release_timer + dt, self.RELEASE_HOLD_S)

    # 已经在超越障碍 -> 硬退出(此时继续偏反而危险)
    if self.engaged and self._is_passing(ctx):
      self.block = "passing"
      self._disengage()
      return 0.0

    if not self.engaged:
      if want and self.cooldown <= 0.0 and self.enter_timer >= enter_need:
        direction = self._pick_side(ctx, lead)
        if direction != 0:
          self.engaged = True
          self.direction_locked = direction
          self.hold_elapsed = 0.0
      if not self.engaged:
        self.held_offset = 0.0
        if want:
          self.block = "hold%.1f/%.1f" % (self.enter_timer, enter_need)
        elif self.cooldown > 0.0:
          self.block = "cool%.1f" % self.cooldown
        else:
          self.block = reason
        return 0.0

    # ---- engaged: 每拍复查, 不安全就保持零输出 ----
    self.hold_elapsed += dt
    if self.release_timer >= self.RELEASE_HOLD_S:
      self.block = "release"
      self._disengage()
      return 0.0
    if self.hold_elapsed > self.HOLD_MAX_S:
      self.block = "holdMax"
      self._disengage()
      return 0.0
    if not self._side_clear(ctx, self.direction_locked):
      self.block = "side"
      self.held_offset = 0.0
      return 0.0
    limit = self._offset_limit(ctx)
    if limit < self.MIN_USEFUL_OFFSET:
      self.block = "lane%.1f" % ctx.lane_width
      self.held_offset = 0.0
      return 0.0

    self.held_offset = self.direction_locked * min(self.offset, limit)
    self.block = "on"
    return self.held_offset


class AdjacentLargeVehicleScenario(Scenario):
  """邻道大车避让: 与邻道的大型车并行(或它略在我前侧)时向另一侧留余量(防守型)。

  为什么用 liveTracks: 只有它带 typeclass(车型), 这是"认出大车"的唯一来源。

  进入(需持续 ENTER_HOLD_S):
    * 邻道(横向 1.8~5.0m, 即同一侧第一条相邻车道)有目标, dRel <= D_MAX
    * 该目标是大型车(typeclass = 2 卡车 / 6 宽目标);
      LateralAvoidBigOnly=0 时任意邻道车都算(调试用, 因为雷达对很多目标报 0=点目标)
    * |vLead - v_ego| <= VDIFF_MAX(同一节奏的车, 超车/被超不算并排)
    * 车速 >= MIN_SPEED_KPH, 非 ATC / 非变道, 车道 >= MIN_LANE_WIDTH
    * 躲避侧无盲区(含前盲区)且该侧邻道 NEIGHBOUR_NEAR_D 内无车
  动作: 向"非大车侧"偏 OFFSET(默认 30cm), 受车道余量限制
  退出: 并排车离开持续 RELEASE_HOLD_S
  安全: 每拍复查躲避侧, 变不安全立即放弃(保持零输出)
  参数: LateralAvoidS04(开关) / S04Offset(cm) / S04Dir(-1左 0自动 1右) / BigOnly(1=只避大车)
  """

  name = "adj_large"
  priority = 60
  # 参数键沿用历史已注册的名字(S04 本来就是"邻道大车防守", UI 里也有对应条目):
  # fork 的 Params.put/get 会校验 params_keys.h 里的键, 新增键必须重编才能生效。
  enable_key = "LateralAvoidS04"

  MIN_SPEED_KPH = 30.0
  D_MAX = 14.0            # "并行或略前": 再远就不算并排了
  VDIFF_MAX = 2.5         # m/s
  ENTER_HOLD_S = 1.5
  RELEASE_HOLD_S = 1.0
  MIN_LANE_WIDTH = 2.7
  CAR_HALF_WIDTH = 0.9
  CLEARANCE = 0.30
  MIN_USEFUL_OFFSET = 0.15
  NEIGHBOUR_NEAR_D = 12.0

  def __init__(self):
    super().__init__()
    self.offset = 0.30
    self.direction = 0
    self.any_vehicle = False
    self.engaged = False
    self.locked_direction = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.held_offset = 0.0

  def update_params(self, params):
    super().update_params(params)
    self.offset = abs(read_param(params, "LateralAvoidS04Offset", 30.0)) * 0.01
    self.direction = int(read_param(params, "LateralAvoidS04Dir", 0))
    # BigOnly=1(默认): 只避大车(typeclass 2 卡车 / 6 宽目标) —— 白名单。
    # 用户实测雷达车型分类可用(小车=1 稳定出现、摩托=4 出现过), 所以按类型认大车是可靠的;
    # 之所以用白名单而不是"排除小车", 是因为 0=点目标(护栏/墙/未分类)占比很高, 排除法会漏。
    # =0 时对邻道任何车都生效(调试档, 用来单独验证"偏移有没有真的生效")。
    self.any_vehicle = int(read_param(params, "LateralAvoidBigOnly", 1)) == 0

  def reset(self):
    self.engaged = False
    self.locked_direction = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.held_offset = 0.0

  # ---- 判据 ------------------------------------------------------------
  def _scan(self, ctx):
    """扫邻道目标, 返回 (最近的左侧大车, 最近的右侧大车, 最近的邻道目标[诊断用])

    只看"同一侧第一条相邻车道"(adjacent + far = 1.8~5.0m):
    更近的是本车道(含压线, 交给别的场景), 更远的是第二条车道, 都不算并排。
    """
    left = right = None
    other = None
    for target in ctx.targets:
      if target['lane'] not in ('adjacent', 'far'):
        continue
      if target['d'] > self.D_MAX:
        continue
      if abs(target['v'] - ctx.v_ego_car) > self.VDIFF_MAX:
        continue          # 明显在超车/被超, 不是并行
      if not (self.any_vehicle or ctx.is_large(target['type'])):
        if other is None or target['d'] < other['d']:
          other = target
        continue
      if target['side'] == 'left':
        if left is None or target['d'] < left['d']:
          left = target
      else:
        if right is None or target['d'] < right['d']:
          right = target
    return left, right, other

  def _side_clear(self, ctx, direction):
    """要躲去的那一侧必须安全: 无盲区/前盲区, 且该侧邻道近距离没有车。

    盲区 = fork 的 carrotMan.leftBlind/rightBlind + 模型前盲区。
    (本车原厂 LCA/DOW 警告 ctx.oem_blind_* 目前只采集/显示, 不参与决策:
     它还没上路验证过, 万一是非 0 的无效值会把避让永久挡住。)
    """
    if direction < 0:
      if ctx.blindspot_left or ctx.front_blind_left:
        return False
      neighbours = ctx.leads_left
    else:
      if ctx.blindspot_right or ctx.front_blind_right:
        return False
      neighbours = ctx.leads_right
    for lead in neighbours:
      if ctx.lead_active(lead) and ctx.lead_value(lead, 'dRel', 999.0) < self.NEIGHBOUR_NEAR_D:
        return False
    return True

  def _limit(self, ctx):
    """车道余量允许的最大偏移(m)"""
    room = (ctx.lane_width - 2.0 * self.CAR_HALF_WIDTH) / 2.0
    return max(0.0, room - self.CLEARANCE)

  def _want(self, ctx):
    """本拍想要的方向(+1 右 / -1 左 / 0 不动) 和"不动"的原因"""
    if ctx.v_ego_car_kph < self.MIN_SPEED_KPH:
      return 0, "v%.0f" % max(0.0, ctx.v_ego_car_kph)
    if ctx.atc_active:
      return 0, "atc"
    if ctx.desire is not None and ctx.desire != log.Desire.none:
      return 0, "desire"
    if ctx.lane_width < self.MIN_LANE_WIDTH:
      return 0, "lane%.1f" % ctx.lane_width

    left, right, other = self._scan(ctx)
    if left is None and right is None:
      return 0, ("noBig:%s" % type_desc(other['type'])) if other is not None else "noAdj"
    if left is not None and right is not None:
      return 0, "both"          # 两侧都有大车 -> 不动

    # 只有一侧有大车 -> 向另一侧让
    direction = self.direction if self.direction != 0 else (1 if left is not None else -1)
    if not self._side_clear(ctx, direction):
      return 0, "side"
    if self._limit(ctx) < self.MIN_USEFUL_OFFSET:
      return 0, "lane%.1f" % ctx.lane_width
    return direction, "ok"

  # ---- 输出 ------------------------------------------------------------
  def target(self, ctx):
    if not self.enabled:
      self.reset()
      self.block = "off"
      return 0.0

    dt = ctx.dt
    direction, reason = self._want(ctx)

    if direction != 0:
      self.enter_timer = min(self.enter_timer + dt, self.ENTER_HOLD_S)
      self.release_timer = 0.0
      self.locked_direction = direction
    else:
      self.enter_timer = 0.0
      self.release_timer = min(self.release_timer + dt, self.RELEASE_HOLD_S)

    if not self.engaged and self.enter_timer >= self.ENTER_HOLD_S:
      self.engaged = True
    elif self.engaged and self.release_timer >= self.RELEASE_HOLD_S:
      self.engaged = False

    if not self.engaged:
      self.held_offset = 0.0
      self.block = "hold%.1f/%.1f" % (self.enter_timer, self.ENTER_HOLD_S) if direction != 0 else reason
      return 0.0

    # 已进入: 每拍复查躲避侧, 不安全就保持零输出(不立即退出, 方便安全后立刻恢复)
    if not self._side_clear(ctx, self.locked_direction):
      self.held_offset = 0.0
      self.block = "side"
      return 0.0
    limit = self._limit(ctx)
    if limit < self.MIN_USEFUL_OFFSET:
      self.held_offset = 0.0
      self.block = "lane%.1f" % ctx.lane_width
      return 0.0

    self.held_offset = self.locked_direction * min(self.offset, limit)
    self.block = "on"
    return self.held_offset


class TimedOffsetScenario(Scenario):
  """通用"防守型偏移"骨架: 计时进入 -> 锁定方向 -> 每拍复查 -> 滞回退出。

  子类只实现 _want(ctx) -> (direction, reason, need_s):
    direction: +1 右 / -1 左 / 0 本拍不想要偏移
    reason:    不动的原因码(只用于面板显示)
    need_s:    要求的"连续满足"秒数(可随情况变化, 如静止障碍 0.6s / 慢车 1.5s)

  子类可覆盖 _side_clear()/_offset_limit() 收紧安全检查。公共互锁走 _gate()。
  面板原因码里**不要放每拍变化的秒数**: 面板文本每帧变会让 UI 卡(实测过)。
  """

  ENTER_HOLD_S = 1.5
  RELEASE_HOLD_S = 1.0
  MIN_LANE_WIDTH = 2.7
  CAR_HALF_WIDTH = 0.9
  CLEARANCE = 0.30
  CROSS_EXTRA = 0.35
  MIN_USEFUL_OFFSET = 0.15
  NEIGHBOUR_NEAR_D = 12.0
  param_prefix = None

  def __init__(self):
    super().__init__()
    self.offset = 0.30
    self.direction = 0
    self.engaged = False
    self.locked_direction = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.held_offset = 0.0
    self.allow_cross = False

  def update_params(self, params):
    super().update_params(params)
    if self.param_prefix:
      self.offset = abs(read_param(params, self.param_prefix + "Offset", self.offset * 100.0)) * 0.01
      self.direction = int(read_param(params, self.param_prefix + "Dir", 0))
    # 全局: 允许压线(一侧车轮越过车道线), UI 上一直有这个控件
    self.allow_cross = int(read_param(params, "LateralAvoidCross", 0)) != 0

  def reset(self):
    self.engaged = False
    self.locked_direction = 0
    self.enter_timer = 0.0
    self.release_timer = 0.0
    self.held_offset = 0.0

  # ---- 公共检查 ----
  def _gate(self, ctx, min_kph, min_lane=None, max_kph=200.0):
    """公共互锁: 真实车速 / ATC / 变道 / 车道宽。通过返回 None, 否则返回原因码。

    ATC 用 carrotMan.atcType+activeCarrot(build_context 里算好的 ctx.atc_active):
    实测 carrotMan 根本没有 atc_active 字段, 直接读那个恒 False = 互锁失效。
    """
    if not (min_kph <= ctx.v_ego_car_kph <= max_kph):
      return "v%.0f" % max(0.0, ctx.v_ego_car_kph)
    if ctx.atc_active:
      return "atc"
    if ctx.desire is not None and ctx.desire != log.Desire.none:
      return "desire"
    if ctx.lane_width < (self.MIN_LANE_WIDTH if min_lane is None else min_lane):
      return "lane%.1f" % ctx.lane_width
    return None

  def _offset_limit(self, ctx, direction=0):
    """车道余量 + (模型说可信时)道路边界 共同允许的最大偏移(m)

    LateralAvoidCross=1 时放宽 CROSS_EXTRA: 允许一侧车轮压线(而不是死守车道内)。
    """
    room = (ctx.lane_width - 2.0 * self.CAR_HALF_WIDTH) / 2.0
    limit = room + (self.CROSS_EXTRA if self.allow_cross else 0.0) - self.CLEARANCE
    if ctx.road_edge_valid and direction != 0:
      edge = ctx.road_edge_left if direction < 0 else ctx.road_edge_right
      if edge > 0.0:
        limit = min(limit, edge - self.CAR_HALF_WIDTH - 0.20)
    return max(0.0, limit)

  def _side_clear(self, ctx, direction):
    """绕行侧必须安全: 无盲区/前盲区, 且该侧邻道 NEIGHBOUR_NEAR_D 内无车。

    盲区 = carrotMan.leftBlind/rightBlind + 模型前盲区(实测有值);
    不用 carState.leftBlindspot/rightBlindspot(本车没接, 恒 False)。
    """
    if direction < 0:
      if ctx.blindspot_left or ctx.front_blind_left:
        return False
      neighbours = ctx.leads_left
    else:
      if ctx.blindspot_right or ctx.front_blind_right:
        return False
      neighbours = ctx.leads_right
    for lead in neighbours:
      if ctx.lead_active(lead) and ctx.lead_value(lead, 'dRel', 999.0) < self.NEIGHBOUR_NEAR_D:
        return False
    return True

  def _wider_side(self, ctx):
    """障碍居中时: 走更宽的一侧"""
    left = ctx.lane_width_left if ctx.lane_width_left > 0 else ctx.lane_width
    right = ctx.lane_width_right if ctx.lane_width_right > 0 else ctx.lane_width
    return -1 if left >= right else 1

  def _want(self, ctx):
    raise NotImplementedError

  # ---- 通用状态机 ----
  def target(self, ctx):
    if not self.enabled:
      self.reset()
      self.block = "off"
      return 0.0

    dt = ctx.dt
    direction, reason, need = self._want(ctx)
    need = max(float(need), 0.01)

    if direction != 0:
      self.enter_timer = min(self.enter_timer + dt, need)
      self.release_timer = 0.0
    else:
      self.enter_timer = 0.0
      self.release_timer = min(self.release_timer + dt, self.RELEASE_HOLD_S)

    if not self.engaged and direction != 0 and self.enter_timer >= need:
      self.engaged = True
      self.locked_direction = direction
    elif self.engaged and self.release_timer >= self.RELEASE_HOLD_S:
      self.engaged = False
      self.locked_direction = 0

    if not self.engaged:
      self.held_offset = 0.0
      self.block = "holding" if direction != 0 else reason
      return 0.0

    # 已进入: 每拍复查绕行侧, 不安全就保持零输出(不退出, 安全后立刻恢复)
    if not self._side_clear(ctx, self.locked_direction):
      self.held_offset = 0.0
      self.block = "side"
      return 0.0
    limit = self._offset_limit(ctx, self.locked_direction)
    if limit < self.MIN_USEFUL_OFFSET:
      self.held_offset = 0.0
      self.block = "lane%.1f" % ctx.lane_width
      return 0.0

    self.held_offset = self.locked_direction * min(self.offset, limit)
    self.block = "on"
    return self.held_offset


class CutInScenario(TimedOffsetScenario):
  """S07 邻道切入避让: radard 报了 leadsCutIn -> 短时向另一侧让。

  数据来源: radarState.leadsCutIn(radard 自己算的)。
  ⚠️ radard 只在 laneLineProbs[1]>0.5 且 [2]>0.5 时才做切入判断 —— 所以
  ctx.lane_line_available 为假时必须说"无车道线, 切入检测停用", 否则永远分不清
  "没有切入车" 和 "检测整个停用"。
  """

  name = "cut_in"
  priority = 90
  enable_key = "LateralAvoidS07"
  param_prefix = "LateralAvoidS07"

  D_MAX = 25.0
  CENTERED_M = 0.2          # 已经基本居中(|dPath|<0.2)= 已经切进来了, 交给前车场景
  MIN_LANE_WIDTH = 2.7
  ENTER_HOLD_S = 0.5
  RELEASE_HOLD_S = 1.0

  def __init__(self):
    super().__init__()
    self.offset = 0.35

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.MIN_LANE_WIDTH)
    if reason:
      return 0, reason, 0
    if not ctx.lane_line_available:
      return 0, "noLaneLine", 0
    best = None
    for lead in list(ctx.cut_ins):
      d_rel = ctx.lead_value(lead, 'dRel', -1.0)
      if not (0.0 < d_rel <= self.D_MAX):
        continue
      if abs(ctx.lead_value(lead, 'dPath', 0.0)) < self.CENTERED_M:
        continue
      if best is None or d_rel < best[0]:
        best = (d_rel, lead)
    if best is None:
      return 0, "noCutIn", 0
    lead = best[1]
    lead_y = ctx.lead_right_pos(lead)          # 右正左负
    direction = self.direction if self.direction != 0 else (-1 if lead_y > 0 else 1)
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


class StraddleScenario(TimedOffsetScenario):
  """S05 前车贴线/侵入防守: 前车贴着我车道线(或已越线侵入) -> 向另一侧留余量。

  数据来源(逐个实测过, 别改成别的):
    * 候选 = leadsCenter(车心仍在我道内 = 轻度骑线) + leadsLeft/Right(车心已越线
      = 重度侵入) + leadOne。radard 按 in_lane_prob>0.1 分组, 这两类**分别落在两组**,
      只看一组必漏(实测: 轻骑线在 Center, 越线侵入在 Left/Right)。
    * "离我车道线的距离" = |dPath| - 车道半宽。dPath = 前车距车道中心,
      fork 里 = yRel + 车道中心(两套符号相加), **幅值可信、符号不可信** -> 只用幅值。
      负 = 车心还压在我道内; 0~0.5 = 车心刚越线(车身必然侵入我道)。
    * 往哪让: 用 yRel 的符号(车相对, 符号可信)。
  """

  name = "straddle"
  priority = 70
  enable_key = "LateralAvoidS05"
  param_prefix = "LateralAvoidS05"

  D_MIN = 8.0
  D_MAX = 60.0
  STRADDLE_M = 0.5          # 车心离我车道线 <0.5m 算贴线/侵入
  MIN_LANE_WIDTH = 3.0
  ENTER_HOLD_S = 1.0
  RELEASE_HOLD_S = 1.5

  def __init__(self):
    super().__init__()
    self.offset = 0.25

  def _candidates(self, ctx):
    out = list(ctx.leads_center) + list(ctx.leads_left) + list(ctx.leads_right)
    if ctx.lead_active(ctx.lead_one):
      d_one = ctx.lead_value(ctx.lead_one, 'dRel', -999.0)
      if not any(abs(ctx.lead_value(x, 'dRel', -998.0) - d_one) < 1.5 for x in out):
        out.append(ctx.lead_one)
    return out

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.MIN_LANE_WIDTH)
    if reason:
      return 0, reason, 0
    half = max(0.5, ctx.lane_width / 2.0)
    best = None
    for lead in self._candidates(ctx):
      d_rel = ctx.lead_value(lead, 'dRel', -1.0)
      if not (self.D_MIN <= d_rel <= self.D_MAX):
        continue
      # "车心离我车道线的距离", **两侧都算**(取绝对值):
      #   |dPath| - half < 0  = 车心还在我道内(轻度骑线)
      #   |dPath| - half > 0  = 车心已越线(0 附近 = 正好压线, 车身必然侵入我道)
      # 必须取绝对差: 只用 |dPath|-half 会把"居中车"也算成贴线, 只用 half-|dPath|
      # 又会把"完全在邻道"的车算进来(那是 S04 的活)。
      to_line = abs(abs(ctx.lead_value(lead, 'dPath', 0.0)) - half)
      if to_line >= self.STRADDLE_M:
        continue
      if best is None or d_rel < best[0]:
        best = (d_rel, lead)
    if best is None:
      return 0, "noStraddle", 0
    lead = best[1]
    lead_y = ctx.lead_right_pos(lead)
    if self.direction != 0:
      direction = self.direction
    elif abs(lead_y) > 0.2:
      direction = -1 if lead_y > 0 else 1       # 贴线车在右 -> 向左让
    else:
      direction = self._wider_side(ctx)
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


class CurveObstacleScenario(TimedOffsetScenario):
  """S09 弯道内绕行: 弯道里本道前方有障碍 -> 向弯道**外侧**留余量(避免切内侧压线)。

  数据来源: **真曲率** = modelV2.action.desiredCurvature (1/m, 正=左弯, 直道实测 0)。
  ⚠️ 千万不要用 carrotMan.vTurnSpeed: 实测语义是"导航转弯限速"(停车时也有 -39),
  旧版 S09 就是拿它当曲率 -> 永远判错。障碍判据与 lane_obstacle 一致(静止/明显更慢)。
  """

  name = "curve_obstacle"
  priority = 50
  enable_key = "LateralAvoidS09"
  param_prefix = "LateralAvoidS09"

  CURVE_MIN = 0.0035        # 1/m, 约 R < 285m 算弯道
  D_MIN = 12.0
  D_MAX = 60.0
  V_LEAD_MAX = 3.0
  V_GAP_MIN = 4.0
  MIN_LANE_WIDTH = 3.0
  ENTER_HOLD_S = 1.0
  RELEASE_HOLD_S = 1.5

  def __init__(self):
    super().__init__()
    self.offset = 0.30

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.MIN_LANE_WIDTH)
    if reason:
      return 0, reason, 0
    if abs(ctx.curvature) < self.CURVE_MIN:
      return 0, "curve%.4f" % abs(ctx.curvature), 0

    leads = list(ctx.leads_center)
    if ctx.lead_active(ctx.lead_one):
      leads.append(ctx.lead_one)
    found = False
    for lead in leads:
      d_rel = ctx.lead_value(lead, 'dRel', -1.0)
      if not (self.D_MIN <= d_rel <= self.D_MAX):
        continue
      v_lead = ctx.lead_value(lead, 'vLead', ctx.v_ego_car)
      if v_lead <= self.V_LEAD_MAX or (ctx.v_ego_car - v_lead) >= self.V_GAP_MIN:
        found = True
        break
    if not found:
      return 0, "noObstacle", 0

    # 正曲率 = 左弯 -> 内侧在左 -> 向外侧(右)让
    direction = self.direction if self.direction != 0 else (1 if ctx.curvature > 0 else -1)
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


class FollowOffsetScenario(TimedOffsetScenario):
  """S03 跟车错位(大车): 跟在大车后面时向一侧错开, 便于观察前方。

  车型来源: LeadData **没有** typeclass(实测), 只能靠 ctx.type_of_lead() 按纵向距离
  去 liveTracks 里匹配同一个目标; 匹配不到算未知 -> big_only 打开时不臆测(宁可不介入)。
  """

  name = "follow_offset"
  priority = 40
  enable_key = "LateralAvoidS03"
  param_prefix = "LateralAvoidS03"

  D_MIN = 15.0
  D_MAX = 50.0
  VDIFF_MAX = 2.0
  MIN_LANE_WIDTH = 3.0
  ENTER_HOLD_S = 2.0
  RELEASE_HOLD_S = 1.5

  def __init__(self):
    super().__init__()
    self.offset = 0.30
    self.big_only = True

  def update_params(self, params):
    super().update_params(params)
    self.big_only = int(read_param(params, "LateralAvoidBigOnly", 1)) != 0
    # S03Auto: 1 = 躲开前车优先(默认), 0 = 选更宽一侧优先
    self.auto_policy = int(read_param(params, "LateralAvoidS03Auto", 1)) != 0

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.MIN_LANE_WIDTH)
    if reason:
      return 0, reason, 0
    leads = list(ctx.leads_center)
    if ctx.lead_active(ctx.lead_one):
      leads.append(ctx.lead_one)
    best = None
    for lead in leads:
      d_rel = ctx.lead_value(lead, 'dRel', -1.0)
      if not (self.D_MIN <= d_rel <= self.D_MAX):
        continue
      if abs(ctx.lead_value(lead, 'vLead', ctx.v_ego_car) - ctx.v_ego_car) > self.VDIFF_MAX:
        continue
      if self.big_only and not ctx.is_large(ctx.type_of_lead(lead)):
        continue
      if best is None or d_rel < best[0]:
        best = (d_rel, lead)
    if best is None:
      return 0, "noBigLead", 0
    lead = best[1]
    lead_y = ctx.lead_right_pos(lead)
    if self.direction != 0:
      direction = self.direction
    elif getattr(self, 'auto_policy', True) and abs(lead_y) > 0.3:
      direction = -1 if lead_y > 0 else 1        # S03Auto=1: 躲开前车
    else:
      direction = self._wider_side(ctx)          # S03Auto=0 / 前车居中: 选更宽一侧
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


class SlowLeadScenario(TimedOffsetScenario):
  """S02 高速慢车绕行: 前车在动、但明显比我慢(我在快速接近) -> 小幅绕行。

  和 S01 的分界(实测雷达数据都取得到):
    S01: vLead <= 3m/s        = 静止/极慢车, 12~80m, 进入计时 0.6s(更紧急)
    S02: vLead >  3m/s 且我比它快 >= 4m/s = "在动但我在快速接近"(25~80m)
  数据来源: leadsCenter + leadOne(与其它前车场景一致)。
  UI 上 S02 的三个控件(S02/S02Offset/S02Dir)之前是死控件(代码里没有这个场景), 现在接上。
  """

  name = "slow_lead"
  priority = 75
  enable_key = "LateralAvoidS02"
  param_prefix = "LateralAvoidS02"

  D_MIN = 25.0
  D_MAX = 80.0
  V_LEAD_MIN = 3.0          # > 这个速度 = 在动(否则属于 S01)
  V_GAP_MIN = 4.0           # 我比它快这么多才算"快速接近"
  MIN_LANE_WIDTH = 3.0
  ENTER_HOLD_S = 1.5
  RELEASE_HOLD_S = 1.5

  def __init__(self):
    super().__init__()
    self.offset = 0.60

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.MIN_LANE_WIDTH)
    if reason:
      return 0, reason, 0
    leads = list(ctx.leads_center)
    if ctx.lead_active(ctx.lead_one):
      leads.append(ctx.lead_one)
    best = None
    for lead in leads:
      d_rel = ctx.lead_value(lead, 'dRel', -1.0)
      if not (self.D_MIN <= d_rel <= self.D_MAX):
        continue
      v_lead = ctx.lead_value(lead, 'vLead', ctx.v_ego_car)
      if v_lead <= self.V_LEAD_MIN:
        continue                                # 近似静止 -> 归 S01
      if (ctx.v_ego_car - v_lead) < self.V_GAP_MIN:
        continue                                # 没在快速接近 -> 正常跟车
      if best is None or d_rel < best[0]:
        best = (d_rel, lead)
    if best is None:
      return 0, "noSlowLead", 0
    lead = best[1]
    lead_y = ctx.lead_right_pos(lead)
    if self.direction != 0:
      direction = self.direction
    elif abs(lead_y) > 0.3:
      direction = -1 if lead_y > 0 else 1        # 躲开前车
    else:
      direction = self._wider_side(ctx)          # 前车居中: 选更宽一侧
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


class NarrowTargetScenario(TimedOffsetScenario):
  """S10 窄目标(行人/两轮车)额外余量: 本道前方有窄目标时向另一侧多留一点。

  数据来源: liveTracks 的 typeclass(实测出现过 摩托=4)。
  只认雷达**明确判定**的 {行人,摩托,自行车} —— 认不出/类型识别关闭就不介入(不臆测)。
  所以它天生不会乱触发, 但也只有在雷达真分类时才有用。
  """

  name = "narrow_target"
  priority = 35
  enable_key = "LateralAvoidS10"
  param_prefix = "LateralAvoidS10"

  NARROW_TYPES = (TYPE_PED, TYPE_MOTO, TYPE_BIKE)
  D_MIN = 12.0
  D_MAX = 60.0
  Y_MAX = 2.8               # 本道 + 紧邻
  MIN_LANE_WIDTH = 2.7
  ENTER_HOLD_S = 1.0
  RELEASE_HOLD_S = 1.5

  def __init__(self):
    super().__init__()
    self.offset = 0.35

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.MIN_LANE_WIDTH)
    if reason:
      return 0, reason, 0
    if not ctx.type_filter:
      return 0, "noType", 0
    best = None
    for target in ctx.targets:
      if int(target['type']) not in self.NARROW_TYPES:
        continue
      if not (self.D_MIN <= target['d'] <= self.D_MAX):
        continue
      if abs(target['y']) > self.Y_MAX:
        continue
      if best is None or target['d'] < best['d']:
        best = target
    if best is None:
      return 0, "noNarrow", 0
    lead_y = -float(best['y'])                 # 雷达 yRel 左正 -> 右正
    direction = self.direction if self.direction != 0 else (-1 if lead_y > 0 else 1)
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


class NarrowLaneScenario(TimedOffsetScenario):
  """S12 窄道通过: 车道很窄时靠更宽的一侧走, 两侧都留出余量。

  数据来源: lane_width(lateralPlan) + lane_width_left/right(我车到左右车道线的距离)。
  实测这两个都有值(2.1/1.8); 没有值时不介入(不猜方向)。
  """

  name = "narrow_lane"
  priority = 20
  enable_key = "LateralAvoidS12"
  param_prefix = "LateralAvoidS12"

  LANE_MIN = 2.5
  LANE_MAX = 3.0
  ENTER_HOLD_S = 1.0
  RELEASE_HOLD_S = 1.5

  def __init__(self):
    super().__init__()
    self.offset = 0.25
    self.MIN_LANE_WIDTH = self.LANE_MIN

  def _want(self, ctx):
    reason = self._gate(ctx, 30.0, self.LANE_MIN)
    if reason:
      return 0, reason, 0
    if ctx.lane_width > self.LANE_MAX:
      return 0, "lane%.1f" % ctx.lane_width, 0     # 车道够宽, 不需要
    if ctx.lane_width_left <= 0.0 or ctx.lane_width_right <= 0.0:
      return 0, "noLaneWidth", 0
    direction = self.direction if self.direction != 0 else self._wider_side(ctx)
    if not self._side_clear(ctx, direction):
      return 0, "side", 0
    return direction, "ok", self.ENTER_HOLD_S


# --------------------------------------------------------------- 全局仲裁层
class LateralAvoider:
  """Global layer: collect -> arbitrate -> shape. It makes no decisions."""

  MIN_OFFSET = 1e-4

  def __init__(self, params=None):
    self.params = params if params is not None else Params()

    self.debug_scenario = DebugConstantScenario()
    self.cut_in_scenario = CutInScenario()
    self.lane_obstacle_scenario = LaneObstacleScenario()
    self.slow_lead_scenario = SlowLeadScenario()
    self.straddle_scenario = StraddleScenario()
    self.adj_large_scenario = AdjacentLargeVehicleScenario()
    self.curve_obstacle_scenario = CurveObstacleScenario()
    self.follow_offset_scenario = FollowOffsetScenario()
    self.narrow_target_scenario = NarrowTargetScenario()
    self.narrow_lane_scenario = NarrowLaneScenario()
    # 列表顺序 = 面板显示顺序(都按优先级从高到低排, debug 排最后)
    self.scenarios = [self.cut_in_scenario,
                      self.lane_obstacle_scenario,
                      self.slow_lead_scenario,
                      self.straddle_scenario,
                      self.adj_large_scenario,
                      self.curve_obstacle_scenario,
                      self.follow_offset_scenario,
                      self.narrow_target_scenario,
                      self.narrow_lane_scenario,
                      self.debug_scenario]

    self.enabled = False
    self.max_rate = 0.4       # m/s, output shaping only
    self.smoothing_tau = 0.4  # s,   output shaping only
    self.type_filter = True   # 车辆类型识别总开关(参照 radar_speed_lib)
    self.flip = False         # 方向整体翻转(现场发现方向相反时用)

    self.offset = 0.0
    self.raw_target = 0.0
    self.active_name = "off"
    self.active_priority = 0

    self.filter = FirstOrderFilter(0.0, self.smoothing_tau, DT_MDL)
    self.tick = 0

    self._read_params()

  # ------------------------------------------------------------------ config
  def _read_params(self):
    self.enabled = int(read_param(self.params, "LateralAvoidMode", 0)) != 0
    self.max_rate = max(0.05, read_param(self.params, "LateralAvoidMaxRate", 40) * 0.01)
    self.type_filter = int(read_param(self.params, "LateralAvoidTypeFilter", 1)) != 0
    self.flip = int(read_param(self.params, "LateralAvoidFlip", 0)) != 0
    for scenario in self.scenarios:
      scenario.update_params(self.params)

  # ------------------------------------------------------------------ update
  def update(self, ctx):
    self.tick += 1
    if self.tick % PARAM_PERIOD_TICKS == 0:
      self._read_params()

    # 类型开关由全局层统一下发给各场景 (场景只读 ctx)
    ctx.type_filter = self.type_filter

    if not self.enabled:
      self.active_name = "off"
      self.active_priority = 0
      target = 0.0
    else:
      wants = []
      veto = False
      for scenario in self.scenarios:
        if not scenario.enabled:
          continue
        if scenario.veto(ctx):
          veto = True
        wanted = float(scenario.target(ctx))
        if abs(wanted) > self.MIN_OFFSET:
          wants.append((scenario.priority, scenario.name, wanted))

      if veto or not wants:
        self.active_name = "veto" if veto else "none"
        self.active_priority = 0
        target = 0.0
      else:
        self.active_priority, self.active_name, target = max(wants, key=lambda w: (w[0], abs(w[2])))

    # 方向整体翻转(现场发现左右相反时打开, 不用改代码)
    if self.flip:
      target = -target

    self.raw_target = target

    # shaping only: never let a scenario produce a step, in or out.
    # smooth first, then rate limit the final output so that max_rate is the
    # binding constraint (rate limiting before the filter would hide the rate
    # limit behind the filter lag).
    smoothed = float(self.filter.update(target))
    max_step = self.max_rate * ctx.dt
    self.offset = float(np.clip(smoothed, self.offset - max_step, self.offset + max_step))

    # settle exactly on zero once nothing wants to move the car
    if abs(target) < self.MIN_OFFSET and abs(self.offset) < 5e-3:
      self.offset = 0.0
      self.filter.x = 0.0

    return self.offset

  # ------------------------------------------------------------------- debug
  def debug_lines(self):
    """HUD 中文面板: 第 1 行总览, 之后每个场景一行(仅显示, 不参与决策)"""
    lines = []
    if not self.enabled:
      lines.append("横向避让: 总开关关闭")
      return lines

    if self.active_name in ("none", "veto", "off"):
      head = "横向避让: 未触发"
    else:
      head = "横向避让: %s 正在执行" % SCENARIO_CN.get(self.active_name, self.active_name)
    lines.append("%s 输出%+.0fcm" % (head, self.offset * 100.0))

    for scenario in sorted(self.scenarios, key=lambda s: scenario_sort_key(s.name)):
      name = SCENARIO_CN.get(scenario.name, scenario.name)
      if not scenario.enabled:
        lines.append("%s: 关闭" % name)
      else:
        lines.append("%s: %s" % (name, block_cn(scenario.block)))
    return lines

  def debug_text(self):
    """面板第 1 行(画在屏幕底部), UI 直接从这行解析要显示的内容。

    ⚠️ 这行的格式被 carrot.cc 的 drawAvoidDebug 解析, 不能随便动:
      * 必须以 "AV:" 开头(UI 用它定位);
      * 没有动作时必须以 none/veto/off 开头 -> UI 会直接 return, 否则会误画红字;
      * 有动作时, 红字取 '(' 之前的部分 -> 中文场景名放这里, 屏幕上就是中文;
      * 必须保留 "tgt=..cm" "out=..cm"(UI 靠它算箭头方向);
      * 这行会被 sprintf 进 256 字节缓冲, 而中文 3 字节/字, 所以必须短
        (所以这里不再逐场景粘原因码 —— 面板 11 行已经把那部分用中文写清楚了)。
    """
    if not self.enabled:
      return "AV:off 避让已关闭"
    flags = ""
    if self.flip:
      flags += " 方向翻转"
    if not self.type_filter:
      flags += " 类型识别关"
    if self.active_name in ("none", "veto", "off"):
      # 必须包含 "off": 还没跑过 update() 时 active_name 就是 "off",
      # 漏了它会掉到下面按"正在执行"格式化, 输出 AV:off(0) tgt=+0cm out=+0cm
      state = {"none": "避让未触发", "veto": "避让被抑制",
               "off": "避让已关闭"}[self.active_name]
      return "AV:%s %s%s" % (self.active_name, state, flags)
    name_cn = SCENARIO_CN.get(self.active_name, self.active_name)
    return ("AV:%s(%d) tgt=%+.0fcm out=%+.0fcm%s"
            % (name_cn, self.active_priority,
               self.raw_target * 100.0, self.offset * 100.0, flags))

  @property
  def active(self):
    return abs(self.offset) > self.MIN_OFFSET or abs(self.raw_target) > self.MIN_OFFSET
