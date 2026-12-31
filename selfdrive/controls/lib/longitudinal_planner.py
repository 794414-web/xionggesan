#!/usr/bin/env python3
import math
import numpy as np

import cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.conversions import Conversions as CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, N
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_speed_error, get_accel_from_plan
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params

#new
from openpilot.selfdrive.controls.lib.dec.longitudinal_planner import LongitudinalPlannerSP
from openpilot.selfdrive.experience.config import FeatureParams
from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
# 雷达速度模块
from openpilot.selfdrive.controls.lib.radar_speed_lib import RadarSpeed
from openpilot.selfdrive.controls.lib.vision_follow import effective_radar_state
LON_MPC_STEP = 0.2  # first step is 0.2s
A_CRUISE_MIN = -2.0 #-1.2
A_CRUISE_MAX_VALS = [1.6, 1.2, 0.8, 0.6]
A_CRUISE_MAX_BP = [0., 10.0, 25., 40.]
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]
ALLOW_THROTTLE_THRESHOLD = 0.5
MIN_ALLOW_THROTTLE_SPEED = 2.5

_diagnostics_enabled = False

# Lookup table for turns
_A_TOTAL_MAX_V = [1.7, 3.2]
_A_TOTAL_MAX_BP = [20., 40.]


def get_max_accel(v_ego):
  return np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS)

def get_coast_accel(pitch):
  return np.sin(pitch) * -5.65 - 0.3  # fitted from data using xx/projects/allow_throttle/compute_coast_accel.py


def _processing_delay_seconds(publish_ns, source_ns):
  """Return same-clock model age in seconds, or the wire's unknown sentinel.

  Event.logMonoTime is nanoseconds. A zero/missing/future/non-integer stamp is
  not a measured delay; -1.0 is the existing Float32 diagnostic sentinel.
  This does not change longitudinalPlan.valid or modelMonoTime.
  """
  if (type(publish_ns) is not int or publish_ns <= 0 or
      type(source_ns) is not int or source_ns <= 0 or source_ns > publish_ns):
    return -1.0
  return (publish_ns - source_ns) * 1e-9


def _lead_inputs(state, car_speed, model_speeds):
  """Copy both selected slots without a second decision or an inferred sensor type."""
  def finite(value):
    return float(value) if value is not None and math.isfinite(value) else None

  def slot(lead):
    if lead is None or not lead.status:
      return None
    fields = ('dRel', 'vRel', 'vLead', 'aLeadK', 'aLeadTau', 'jLead', 'modelProb')
    return dict(radar=lead.radar, **{key: finite(getattr(lead, key, None)) for key in fields})

  return dict(one=slot(state.leadOne), two=slot(getattr(state, 'leadTwo', None)),
              car_ego_mps=finite(car_speed), model_ego_mps=finite(model_speeds[0]) if len(model_speeds) else None)


def limit_accel_in_turns(v_ego, angle_steers, a_target, CP):
  """
  This function returns a limited long acceleration allowed, depending on the existing lateral acceleration
  this should avoid accelerating when losing the target in turns
  """
  # FIXME: This function to calculate lateral accel is incorrect and should use the VehicleModel
  # The lookup table for turns should also be updated if we do this
  steer_abs = abs(angle_steers)
  if v_ego < 20 or (v_ego > 25 and steer_abs < 3.0):
    return a_target
  a_total_max = np.interp(v_ego, _A_TOTAL_MAX_BP, _A_TOTAL_MAX_V)
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  a_x_allowed = math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.))

  return [a_target[0], min(a_target[1], a_x_allowed)]


class LongitudinalPlanner(LongitudinalPlannerSP): #new
  def __init__(self, CP, init_v=0.0, init_a=0.0, dt=DT_MDL, *,
               sys_params=None, navigation_params_adapter=None, radar_speed=None):
    self.CP = CP
    self.mpc = LongitudinalMpc(dt=dt)
    #new
    self.mpc.mode = 'acc'
    LongitudinalPlannerSP.__init__(self, self.CP, self.mpc)
    #new
    self.fcw = False
    self.dt = dt
    self.allow_throttle = True

    self.a_desired = init_a
    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.prev_accel_clip = [ACCEL_MIN, ACCEL_MAX]
    self.output_a_target = 0.0
    self.output_v_target_now = 0.0
    self.output_j_target_now = 0.0
    self.output_should_stop = False
    self.effective_radar_state = None

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)
    self.solverExecutionTime = 0.0

    self.vCluRatio = 1.0

    self.v_cruise_kph = 0.0

    self.sys_params = Params() if sys_params is None else sys_params
    #new
    nav_backend = (NavigationParamsAdapter() if navigation_params_adapter is None
                   else navigation_params_adapter)
    self.params = FeatureParams(backend=nav_backend)
    self.frame = 0
    self.DynamicExperimentalSpeed = -1
    self.DynamicExperimentalLatA = 0.0
    self.UserExperimentalMode = False
    # ===== 动态实验模式迟滞参数 =====
    self._exp_latched = False  # 当前是否被动态逻辑锁定为实验模式
    self._exp_on_counter = 0  # 连续满足进入条件的帧数
    self._exp_off_counter = 0  # 连续满足退出条件的帧数
    self._exp_on_frames = 10  # 连续10帧才进入（比如 20Hz ≈ 0.5s）
    self._exp_off_frames = 20  # 连续20帧才退出（更保守）
    self._exp_hyst_speed = 5.0  # km/h 迟滞
    self._exp_hyst_latA = 0.5  # m/s^2 迟滞
    #new
    # ===== 雷达速度限制器 =====
    self.radar_speed = RadarSpeed() if radar_speed is None else radar_speed
    self.radar_fusion_enabled = 0  # 是否启用雷达速度融合

  @staticmethod
  def replay_vision_follow(model_events):
    """Score a finite, recorded modelV2 clip without changing live planner state.

    The result is diagnostic only; it must never be forwarded to publish().
    """
    from openpilot.selfdrive.controls.lib.vision_follow import replay
    return replay(model_events)

  @staticmethod
  def parse_model(model_msg):
    if (len(model_msg.position.x) == ModelConstants.IDX_N and
      len(model_msg.velocity.x) == ModelConstants.IDX_N and
      len(model_msg.acceleration.x) == ModelConstants.IDX_N):
      x = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.position.x)
      v = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.velocity.x)
      a = np.interp(T_IDXS_MPC, ModelConstants.T_IDXS, model_msg.acceleration.x)
      j = np.zeros(len(T_IDXS_MPC))
    else:
      x = np.zeros(len(T_IDXS_MPC))
      v = np.zeros(len(T_IDXS_MPC))
      a = np.zeros(len(T_IDXS_MPC))
      j = np.zeros(len(T_IDXS_MPC))
    if len(model_msg.meta.disengagePredictions.gasPressProbs) > 1:
      throttle_prob = model_msg.meta.disengagePredictions.gasPressProbs[1]
    else:
      throttle_prob = 1.0
    return x, v, a, j, throttle_prob

  def update(self, sm, carrot):
    #self.mpc.mode = 'blended' if sm['selfdriveState'].experimentalMode else 'acc'
    #new
    if self.frame % 100 == 0:
      self.DynamicExperimentalSpeed = self.params.get_int("DynamicExperimentalSpeed")
      self.DynamicExperimentalLatA = self.params.get_float("DynamicExperimentalLatA")*0.1
      self.radar_fusion_enabled = self.params.get_int("DynamicCruiseSpeedEnabled")
      self.radar_v_off = self.params.get_int("DynamicCruiseSpeedMaxKph")
      self.radar_v_poff = self.params.get_int("DynamicCruiseSpeedMaxPercent")*0.01
    self.frame += 1

    modelData = sm['modelV2']
    orientation_rate = np.array(modelData.orientationRate.z)
    velocity = np.array(modelData.velocity.x)
    max_pred_lat_acc = np.amax(np.abs(orientation_rate) * velocity)
    v_ego = sm['carState'].vEgo
    v_ego_kph = v_ego * 3.6

    self.mpc.mode = 'blended' if sm['selfdriveState'].experimentalMode else 'acc'

    # ===============================
    # 动态实验模式（进阶迟滞版）
    # ===============================

    # 条件开（进入实验模式）
    cond_speed_on = (
      self.DynamicExperimentalSpeed > 0 and
      5 < v_ego_kph < max(10, self.DynamicExperimentalSpeed)
    )

    cond_lat_on = (
      0 < self.DynamicExperimentalLatA < max_pred_lat_acc
    )

    # 条件关（退出实验模式，加迟滞）
    cond_speed_off = (
      self.DynamicExperimentalSpeed > 0 and
      (v_ego_kph < 2 or v_ego_kph > self.DynamicExperimentalSpeed + self._exp_hyst_speed)
    )

    cond_lat_off = (
      self.DynamicExperimentalLatA > 0 and
      max_pred_lat_acc <= max(0.3, self.DynamicExperimentalLatA - self._exp_hyst_latA)
    )

    enter_exp = cond_speed_on or cond_lat_on
    exit_exp = cond_speed_off and cond_lat_off

    # ========= 时间确认（防抖）=========
    if enter_exp:
      self._exp_on_counter += 1
    else:
      self._exp_on_counter = 0
    if exit_exp:
      self._exp_off_counter += 1
    else:
      self._exp_off_counter = 0

    # ========= 模式切换 =========
    # 设定值为0表示动态实验模式
    if self.DynamicExperimentalSpeed == 0 and self.DynamicExperimentalLatA == 0:
      LongitudinalPlannerSP.update(self, sm)
      if dec_mpc_mode := self.get_mpc_mode():
        self.mpc.mode = dec_mpc_mode

    # 设置值大于0表示条件实验模式
    elif self._exp_on_counter >= self._exp_on_frames and not self._exp_latched:
      # 进入实验模式
      #if not sm['selfdriveState'].experimentalMode and not self.UserExperimentalMode:
      #  self.sys_params.put_bool_nonblocking("ExperimentalMode", True)
      self.sys_params.put_bool_nonblocking("ExperimentalMode", True)

      self.mpc.mode = 'blended'
      self._exp_latched = True
      self.UserExperimentalMode = True
      self._exp_off_counter = 0

    elif self._exp_off_counter >= self._exp_off_frames and self._exp_latched:
      # 退出实验模式
      #if sm['selfdriveState'].experimentalMode:
      #  self.sys_params.put_bool_nonblocking("ExperimentalMode", False)
      self.sys_params.put_bool_nonblocking("ExperimentalMode", False)

      self._exp_latched = False
      self.UserExperimentalMode = False
      self._exp_on_counter = 0
    #new

    if len(sm['carControl'].orientationNED) == 3:
      accel_coast = get_coast_accel(sm['carControl'].orientationNED[1])
    else:
      accel_coast = ACCEL_MAX

    v_ego = sm['carState'].vEgo
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    # ===== 雷达速度融合 =====
    if self.radar_fusion_enabled == 1:
      self.radar_speed.update()                     # 更新雷达数据
      radar_limit_kph = self.radar_speed.get_speed_limit_kph()  # 获取雷达限速
      if radar_limit_kph is not None:               # 只有雷达限速有效时才进行约束
        # 计算设定车速百分比限速（按你给的公式）
        percent_limit = v_cruise_kph * self.radar_v_poff + v_cruise_kph
        # 取最高雷达限速与百分比限速的最小值作为最终上限
        upper_limit = min(self.radar_v_off, percent_limit)
        if radar_limit_kph>=upper_limit:
          radar_limit_kph=upper_limit
        if v_ego_kph<=upper_limit:
          v_cruise_kph = radar_limit_kph
        # 将 v_cruise_kph 钳制在该上限之下
        #min(v_cruise_kph, upper_limit)
        #v_cruise_kph = min(v_cruise_kph, radar_limit_kph)
    radar_state = sm['radarState']
    effective_radar = effective_radar_state(radar_state, sm['modelV2'], sm['carState'].vEgo)
    self.effective_radar_state = effective_radar
    if _diagnostics_enabled:
      try:
        # Software selection before either consumer. radarState can itself contain vision.
        if not effective_radar.leadOne.status:
          selected = 'none'
        elif effective_radar is radar_state:
          selected = 'radarState'
        else:
          selected = 'modelV2' if not radar_state.leadOne.status else 'unknown'
        self._selection = dict(frame=self.frame, input_frame=sm.frame, selected=selected,
                               radar_status=radar_state.leadOne.status, radar_flag=radar_state.leadOne.radar,
                               model_slots=len(modelData.leadsV3),
                               lead_inputs=_lead_inputs(effective_radar, v_ego, modelData.velocity.x))
      except Exception:
        self._selection = None
    self.v_cruise_kph = carrot.update(sm, v_cruise_kph, self.mpc.mode,
                                      radar_state=effective_radar)
    self.mpc.mode = carrot.mode
    v_cruise = self.v_cruise_kph * CV.KPH_TO_MS

    vCluRatio = sm['carState'].vCluRatio
    if vCluRatio > 0.5:
      self.vCluRatio = vCluRatio
      v_cruise *= vCluRatio

    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off
    force_slow_decel = sm['controlsState'].forceDecel

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    reset_state = reset_state or not v_cruise_initialized or carrot.soft_hold_active

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    if self.mpc.mode == 'acc':
      #accel_limits = [A_CRUISE_MIN, get_max_accel(v_ego)]
      accel_limits = [A_CRUISE_MIN, carrot.get_carrot_accel(v_ego)]
      steer_angle_without_offset = sm['carState'].steeringAngleDeg - sm['liveParameters'].angleOffsetDeg
      accel_limits_turns = limit_accel_in_turns(v_ego, steer_angle_without_offset, accel_limits, self.CP)
    else:
      accel_limits = [ACCEL_MIN, ACCEL_MAX]
      accel_limits_turns = [ACCEL_MIN, ACCEL_MAX]

    if reset_state:
      self.v_desired_filter.x = v_ego
      # Clip aEgo to cruise limits to prevent large accelerations when becoming active
      self.a_desired = np.clip(sm['carState'].aEgo, accel_limits[0], accel_limits[1])

      self.mpc.prev_a = np.full(N+1, self.a_desired) ## carrot
      accel_limits_turns[0] = accel_limits_turns[0] = 0.0 ## carrot

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))
    x, v, a, j, throttle_prob = self.parse_model(sm['modelV2'])
    # Don't clip at low speeds since throttle_prob doesn't account for creep
    if self.params.get_int("CommaLongAcc") > 0:
      self.allow_throttle = throttle_prob > ALLOW_THROTTLE_THRESHOLD or v_ego <= MIN_ALLOW_THROTTLE_SPEED
    else:
      self.allow_throttle = True

    if not self.allow_throttle:
      clipped_accel_coast = max(accel_coast, accel_limits_turns[0])
      clipped_accel_coast_interp = np.interp(v_ego, [MIN_ALLOW_THROTTLE_SPEED, MIN_ALLOW_THROTTLE_SPEED*2], [accel_limits_turns[1], clipped_accel_coast])
      accel_limits_turns[1] = min(accel_limits_turns[1], clipped_accel_coast_interp)

    if force_slow_decel:
      v_cruise = 0.0
    # clip limits, cannot init MPC outside of bounds
    accel_limits_turns[0] = min(accel_limits_turns[0], self.a_desired + 0.05)
    accel_limits_turns[1] = max(accel_limits_turns[1], self.a_desired - 0.05)

    self.mpc.set_weights(prev_accel_constraint, personality=sm['selfdriveState'].personality, jerk_factor = carrot.jerk_factor_apply)
    self.mpc.set_accel_limits(accel_limits_turns[0], accel_limits_turns[1])
    self.mpc.set_cur_state(self.v_desired_filter.x, self.a_desired)
    self.mpc.update(carrot, reset_state, effective_radar, v_cruise, x, v, a, j, personality=sm['selfdriveState'].personality)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill and not reset_state
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Interpolate 0.05 seconds and save as starting point for next iteration
    a_prev = self.a_desired
    self.a_desired = float(np.interp(self.dt, CONTROL_N_T_IDX, self.a_desired_trajectory))
    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.a_desired + a_prev) / 2.0

    longitudinalActuatorDelay = self.params.get_float("LongActuatorDelay")*0.01
    vEgoStopping = self.params.get_float("VEgoStopping") * 0.01
    action_t =  longitudinalActuatorDelay + DT_MDL

    output_a_target_mpc, output_should_stop_mpc, output_v_target_mpc, _ = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                                                        action_t=action_t, vEgoStopping=vEgoStopping)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration
    output_should_stop_e2e = sm['modelV2'].action.shouldStop
    output_v_target_now_e2e = sm['modelV2'].action.desiredVelocity

    if self.mpc.mode == 'acc':
      output_a_target = output_a_target_mpc
      output_v_target_now = output_v_target_mpc
      self.output_should_stop = output_should_stop_mpc
    else:
      output_a_target = min(output_a_target_mpc, output_a_target_e2e)
      output_v_target_now = min(output_v_target_mpc, output_v_target_now_e2e)
      self.output_should_stop = output_should_stop_e2e or output_should_stop_mpc

    #for idx in range(2):
    #  accel_clip[idx] = np.clip(accel_clip[idx], self.prev_accel_clip[idx] - 0.05, self.prev_accel_clip[idx] + 0.05)
    #self.output_a_target = np.clip(output_a_target, accel_clip[0], accel_clip[1])
    #self.prev_accel_clip = accel_clip
    self.output_a_target = output_a_target
    self.output_v_target_now = output_v_target_now
    self.output_j_target_now = self.j_desired_trajectory[0]

  def publish(self, sm, pm, carrot):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks(service_list=['carState', 'controlsState', 'selfdriveState'])

    longitudinalPlan = plan_send.longitudinalPlan
    model_mono_time = sm.logMonoTime.get('modelV2', 0)
    longitudinalPlan.modelMonoTime = model_mono_time
    longitudinalPlan.processingDelay = _processing_delay_seconds(plan_send.logMonoTime, model_mono_time)
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    lead_state = self.effective_radar_state if self.effective_radar_state is not None else sm['radarState']
    longitudinalPlan.hasLead = lead_state.leadOne.status
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.vTargetNow = float(self.output_v_target_now)
    longitudinalPlan.jTargetNow = float(self.output_j_target_now)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True
    longitudinalPlan.allowThrottle = bool(self.allow_throttle)

    longitudinalPlan.xState = carrot.xState.value
    longitudinalPlan.trafficState = carrot.trafficState.value
    longitudinalPlan.cruiseTarget = self.v_cruise_kph
    longitudinalPlan.tFollow = float(self.mpc.t_follow)
    longitudinalPlan.desiredDistance = float(self.mpc.desired_distance)
    longitudinalPlan.events = carrot.events.to_msg()
    longitudinalPlan.myDrivingMode = carrot.myDrivingMode.value

    pm.send('longitudinalPlan', plan_send)
    if _diagnostics_enabled:
      try:
        self.perception_diagnostics = self._plan_snapshot(sm, carrot, plan_send)
      except Exception:
        self.perception_diagnostics = None
    else:
      self.perception_diagnostics = None

  def _plan_snapshot(self, sm, carrot, msg):
    plan = msg.longitudinalPlan
    result = dict(sample_mono_ns=msg.logMonoTime, plan_valid=msg.valid, selected='unknown',
                  lead_source='unknown', traffic_source='unknown', has_lead=plan.hasLead,
                  traffic_state=plan.trafficState, x_state=plan.xState, should_stop=plan.shouldStop,
                  mpc_source=str(plan.longitudinalPlanSource))
    selection = getattr(self, '_selection', None)
    if not selection or selection['frame'] != self.frame or selection['input_frame'] != sm.frame:
      return result  # Never pair a cached selection with metadata from another tick.
    result.update(selection)
    for name in ('radarState', 'modelV2', 'carState', 'carrotMan'):
      seen = sm.seen.get(name)
      stamp = sm.logMonoTime.get(name) if seen else None
      age = _processing_delay_seconds(msg.logMonoTime, stamp)
      result[name] = dict(seen=seen, valid=sm.valid.get(name), alive=sm.alive.get(name),
                          updated=sm.updated.get(name), log_ns=stamp, age_s=age if age >= 0 else None)
    # Embedded references describe radard's inputs, not plannerd's carState or model.
    radar = result['radarState']
    result['radar_refs'] = {}
    for name, field in (('modelV2', 'mdMonoTime'), ('carState', 'carStateMonoTime')):
      ref = getattr(sm['radarState'], field, None) if radar['seen'] else None
      usable = radar['age_s'] is not None and _processing_delay_seconds(radar['log_ns'], ref) >= 0
      comparable = usable and result[name]['age_s'] is not None
      result['radar_refs'][name] = dict(log_ns=ref, age_at_radar_ns=radar['log_ns'] - ref if usable else None,
                                        same_as_plan=ref == result[name]['log_ns'] if comparable else None)
    # Policy caches are not a trace of which lamp (if any) caused trafficState.
    now = msg.logMonoTime * 1e-9
    app_t = carrot.extTrafficStateT
    result.update(app_report=sm['carrotMan'].trafficState, app_cached_state=carrot.extTrafficState,
                  app_cached_age_s=now - app_t if 0 < app_t <= now else None,
                  vision_cached_state=carrot.visTrafficState, vision_cached_age_s=carrot.visTrafficAge,
                  vision_cached_source='camera_live' if carrot.visTrafficSourceKind == 'camera_live' else 'unknown',
                  model_stop_count=carrot.stopSignCount, fusion_mode=carrot.tlFusionMode,
                  traffic_gate_open=carrot.tlGateOpenPrev, traffic_cap_present=carrot.trafficLightSpeedCap is not None)
    return result
