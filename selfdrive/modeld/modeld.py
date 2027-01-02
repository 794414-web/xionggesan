#!/usr/bin/env python3
from __future__ import annotations

import os
import atexit
import sys
import time
import numpy as np
from pathlib import Path
from openpilot.selfdrive.modeld.model_state import InputQueues, ModelState


PROCESS_NAME = "selfdrive.modeld.modeld"
SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

VISION_PKL_PATH = Path(__file__).parent / 'models/driving_vision_tinygrad.pkl'
POLICY_PKL_PATH = Path(__file__).parent / 'models/driving_policy_tinygrad.pkl'
VISION_METADATA_PATH = Path(__file__).parent / 'models/driving_vision_metadata.pkl'
POLICY_METADATA_PATH = Path(__file__).parent / 'models/driving_policy_metadata.pkl'

# ---- 商家版 modelid 模型选择（原版 cp-pc 缺失，移植自 comma-c3l_full）----
MODEL_NAMES = [
  "0-tr16",      # modelid = 0
  "1-dtr",       # modelid = 1
  "2-firehose",  # modelid = 2
  "3-gwm",       # modelid = 3
  "4-pp",        # modelid = 4
  "5-ds",        # modelid = 5
  "6-dsv2",      # modelid = 6
  "7-wmi",       # modelid = 7
  "8-cd210",     # modelid = 8
]


def get_model_paths(params=None, *, expected_device=None, resource_root=None):
  """Select a complete four-artifact bundle through the models API."""
  from openpilot.selfdrive.modeld.model_artifacts import bundle_preflight, ModelArtifactError
  if params is None:
    from openpilot.common.params import Params
    params = Params()
  modelid_raw = params.get("modelid")
  modelid = -1
  if modelid_raw not in (None, b"", ""):
    try:
      modelid = int(modelid_raw.decode("utf8") if isinstance(modelid_raw, bytes) else str(modelid_raw).strip())
    except (TypeError, ValueError, UnicodeError):
      modelid = -1
  default_base = Path(resource_root) if resource_root is not None else Path(__file__).parent / "models"
  usb_gpu = "USBGPU" in os.environ
  tici = os.path.isfile('/TICI')
  expected_device = ("AMD" if usb_gpu else ("QCOM" if tici else "GPU")) if expected_device is None else expected_device
  candidate_base = default_base / MODEL_NAMES[modelid] if 0 <= modelid < len(MODEL_NAMES) else default_base
  candidate = bundle_preflight(candidate_base, expected_device,
                               default_base if candidate_base != default_base else None,
                               profile_id="modeld-candidate")
  selected = candidate
  selected_base = candidate_base
  if candidate.profile is None and candidate_base != default_base:
    selected = bundle_preflight(default_base, expected_device, profile_id="modeld-default")
    selected_base = default_base
  if selected.profile is None:
    reasons = "; ".join(selected.reasons) or "complete model bundle preflight failed"
    raise ModelArtifactError(reasons)
  return tuple(selected_base / row.filename for row in selected.profile.artifacts)


def get_action_from_model(model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                          lat_action_t: float, long_action_t: float, v_ego: float, lat_smooth_seconds: float, vEgoStopping: float) -> log.ModelDataV2.Action:
    from cereal import log
    from openpilot.selfdrive.modeld.constants import ModelConstants, Plan, LONG_SMOOTH_SECONDS
    from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, smooth_value, get_curvature_from_plan
    MIN_LAT_CONTROL_SPEED = 0.3
    plan = model_output['plan'][0]
    desired_accel, should_stop, _, desired_velocity_now = get_accel_from_plan(plan[:,Plan.VELOCITY][:,0],
                                                     plan[:,Plan.ACCELERATION][:,0],
                                                     ModelConstants.T_IDXS,
                                                     action_t=long_action_t,
                                                     vEgoStopping=vEgoStopping)
    desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)
    desired_velocity_now = smooth_value(desired_velocity_now, prev_action.desiredVelocity, LONG_SMOOTH_SECONDS)

    desired_curvature = get_curvature_from_plan(plan[:,Plan.T_FROM_CURRENT_EULER][:,2],
                                                plan[:,Plan.ORIENTATION_RATE][:,2],
                                                ModelConstants.T_IDXS,
                                                v_ego,
                                                lat_action_t)
    if v_ego > MIN_LAT_CONTROL_SPEED:
      desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, lat_smooth_seconds)
    else:
      desired_curvature = prev_action.desiredCurvature

    return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature),
                                  desiredAcceleration=float(desired_accel),
                                  shouldStop=bool(should_stop),
                                  desiredVelocity=float(desired_velocity_now))

class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


def _trace_boot_ns() -> int | None:
  # Match webcam nanos_since_boot(); never substitute monotonic/logMonoTime after suspend.
  try:
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  except (AttributeError, OSError, ValueError):
    return None


def _flush_frame_trace(rows):
  from openpilot.common.swaglog import cloudlog
  cloudlog.event("webcam_model", clock="boottime_ns", rows=rows,
                 columns="main_stream,main_pair,main_vipc,wide_pair,wide_vipc,output,modelV2_sent")
  rows.clear()


def main(demo=False):
  from openpilot.system.hardware import TICI
  usb_gpu = "USBGPU" in os.environ
  os.environ['DEV'] = 'AMD' if usb_gpu else ('QCOM' if TICI else 'GPU')
  if usb_gpu:
    os.environ['AMD_IFACE'] = 'USB'
  import cereal.messaging as messaging
  from cereal import car, log
  from setproctitle import setproctitle
  from cereal.messaging import PubMaster, SubMaster
  from msgq.visionipc import VisionIpcClient, VisionStreamType
  from opendbc.car.car_helpers import get_demo_car_params
  from openpilot.common.swaglog import cloudlog
  from openpilot.common.params import Params
  from openpilot.common.filter_simple import FirstOrderFilter
  from openpilot.common.realtime import config_realtime_process, DT_MDL
  from openpilot.common.transformations.camera import DEVICE_CAMERAS
  from openpilot.common.transformations.model import get_warp_matrix
  from openpilot.system import sentry
  from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
  from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, fill_pose_msg, PublishState
  from openpilot.selfdrive.modeld.constants import ModelConstants
  from openpilot.selfdrive.modeld.models.commonmodel_pyx import CLContext
  cloudlog.warning("modeld init")

  # Pass one selected artifact set to the loader; function-local paths do not change module globals.
  model_paths = get_model_paths()

  sentry.set_tag("daemon", PROCESS_NAME)
  cloudlog.bind(daemon=PROCESS_NAME)
  setproctitle(PROCESS_NAME)
  if not usb_gpu:
    # USB GPU currently saturates a core so can't do this yet,
    # also need to move the aux USB interrupts for good timings
    config_realtime_process(7, 54)

  st = time.monotonic()
  cloudlog.warning("setting up CL context")
  cl_context = CLContext()
  cloudlog.warning("CL context ready; loading model")
  model = None
  frame_trace = [] if os.getenv("CAMERAD_FRAME_TRACE") == "1" else None
  try:
    model = ModelState(cl_context, model_paths)
    atexit.register(model.close)
    if model._dsp_required:
      from openpilot.selfdrive.modeld.dsp_worker import install_dsp_worker
      try:
        if install_dsp_worker(model, Path(model_paths[0]).parent, model._model_profile) is None:
          raise RuntimeError('DSP not installed')
        cloudlog.warning('Q8B DSP/HTP candidate installed')
      except Exception:
        cloudlog.exception('Q8B DSP/HTP candidate rejected before first frame')
        raise
    cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting")

    # visionipc clients
    while True:
      available_streams = VisionIpcClient.available_streams("camerad", block=False)
      if available_streams:
        use_extra_client = VisionStreamType.VISION_STREAM_WIDE_ROAD in available_streams and VisionStreamType.VISION_STREAM_ROAD in available_streams
        if model._dsp_required and not use_extra_client:
          raise RuntimeError('DSP requires both camera streams')
        main_wide_camera = VisionStreamType.VISION_STREAM_ROAD not in available_streams
        break
      time.sleep(.1)

    vipc_client_main_stream = VisionStreamType.VISION_STREAM_WIDE_ROAD if main_wide_camera else VisionStreamType.VISION_STREAM_ROAD
    vipc_client_main = VisionIpcClient("camerad", vipc_client_main_stream, True, cl_context)
    vipc_client_extra = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, True, cl_context)
    cloudlog.warning(f"vision stream set up, main_wide_camera: {main_wide_camera}, use_extra_client: {use_extra_client}")

    while not vipc_client_main.connect(False):
      time.sleep(0.1)
    while use_extra_client and not vipc_client_extra.connect(False):
      time.sleep(0.1)

    cloudlog.warning(f"connected main cam with buffer size: {vipc_client_main.buffer_len} ({vipc_client_main.width} x {vipc_client_main.height})")
    if use_extra_client:
      cloudlog.warning(f"connected extra cam with buffer size: {vipc_client_extra.buffer_len} ({vipc_client_extra.width} x {vipc_client_extra.height})")

    # messaging
    pm = PubMaster(["modelV2", "drivingModelData", "cameraOdometry"])
    sm = SubMaster(["deviceState", "carState", "roadCameraState", "liveCalibration", "driverMonitoringState", "carControl", "liveDelay", "carrotMan", "radarState", "amapNavi"])

    publish_state = PublishState()
    params = Params()

    # setup filter to track dropped frames
    frame_dropped_filter = FirstOrderFilter(0., 10., 1. / ModelConstants.MODEL_RUN_FREQ)
    frame_id = 0
    last_vipc_frame_id = 0
    run_count = 0

    model_transform_main = np.zeros((3, 3), dtype=np.float32)
    model_transform_extra = np.zeros((3, 3), dtype=np.float32)
    live_calib_seen = False
    buf_main, buf_extra = None, None
    meta_main = FrameMeta()
    meta_extra = FrameMeta()


    if demo:
      CP = get_demo_car_params()
    else:
      CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
    cloudlog.info("modeld got CarParams: %s", CP.brand)

    prev_action = log.ModelDataV2.Action()

    DH = DesireHelper()

    frame = 0
    while True:
        # Read the configured delays on the first iteration too, not after 99 default ticks.
        if frame % 100 == 0:
          custom_lat_delay = params.get_float("SteerActuatorDelay") * 0.01
          lat_smooth_seconds = params.get_float("LatSmoothSec") * 0.01
          long_delay = params.get_float("LongActuatorDelay") * 0.01
          vEgoStopping = params.get_float("VEgoStopping") * 0.01
        frame += 1

        if model._dsp_required:
          buf_main = vipc_client_main.recv()
          buf_extra = vipc_client_extra.recv()
          meta_main = FrameMeta(vipc_client_main)
          meta_extra = FrameMeta(vipc_client_extra)
          if buf_main is None or buf_extra is None:
            continue
          for _ in range(4):
            if meta_main.frame_id == meta_extra.frame_id: break
            if meta_extra.frame_id < meta_main.frame_id:
              buf_extra = vipc_client_extra.recv()
              meta_extra = FrameMeta(vipc_client_extra)
            else:
              buf_main = vipc_client_main.recv()
              meta_main = FrameMeta(vipc_client_main)
            if buf_main is None or buf_extra is None: break
          if buf_main is None or buf_extra is None:
            continue
          if (meta_main.frame_id != meta_extra.frame_id or
              meta_main.frame_id <= last_vipc_frame_id or
              meta_main.timestamp_sof <= 0 or meta_main.timestamp_eof <= 0 or
              meta_main.timestamp_sof != meta_extra.timestamp_sof or
              meta_main.timestamp_eof != meta_extra.timestamp_eof):
            raise RuntimeError('missing, nonmonotonic or inconsistent dual-camera pair')
        else:
          # Keep receiving frames until we are at least 1 frame ahead of previous extra frame
          while meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
            buf_main = vipc_client_main.recv()
            meta_main = FrameMeta(vipc_client_main)
            if buf_main is None:
              break

          if buf_main is None:
            cloudlog.debug("vipc_client_main no frame")
            continue

          if use_extra_client:
            # Keep receiving extra frames until frame id matches main camera
            while True:
              buf_extra = vipc_client_extra.recv()
              meta_extra = FrameMeta(vipc_client_extra)
              if buf_extra is None or meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
                break

            if buf_extra is None:
              cloudlog.debug("vipc_client_extra no frame")
              continue
            if abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > 10000000:
              cloudlog.error(f"frames out of sync! main: {meta_main.frame_id} ({meta_main.timestamp_sof / 1e9:.5f}),\
                               extra: {meta_extra.frame_id} ({meta_extra.timestamp_sof / 1e9:.5f})")
          else:
            buf_extra = buf_main
            meta_extra = meta_main

        sm.update(0)
        steer_delay = custom_lat_delay if custom_lat_delay > 0.0 else sm["liveDelay"].lateralDelay
        lat_delay = steer_delay + lat_smooth_seconds + 0.1
        desire = DH.desire
        is_rhd = sm["driverMonitoringState"].isRHD
        frame_id = sm["roadCameraState"].frameId
        v_ego = max(sm["carState"].vEgo, 0.)
        #lateral_control_params = np.array([v_ego, lat_delay], dtype=np.float32)
        if sm.updated["liveCalibration"] and sm.seen['roadCameraState'] and sm.seen['deviceState']:
          device_from_calib_euler = np.array(sm["liveCalibration"].rpyCalib, dtype=np.float32)
          dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['roadCameraState'].sensor))]
          model_transform_main = get_warp_matrix(device_from_calib_euler, dc.ecam.intrinsics if main_wide_camera else dc.fcam.intrinsics, False).astype(np.float32)
          model_transform_extra = get_warp_matrix(device_from_calib_euler, dc.ecam.intrinsics, True).astype(np.float32)
          live_calib_seen = True

        traffic_convention = np.zeros(2, dtype=np.float32)
        traffic_convention[int(is_rhd)] = 1

        vec_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
        if desire >= 0 and desire < ModelConstants.DESIRE_LEN:
          vec_desire[desire] = 1

        # tracked dropped frames
        vipc_dropped_frames = max(0, meta_main.frame_id - last_vipc_frame_id - 1)
        frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
        if run_count < 10: # let frame drops warm up
          frame_dropped_filter.x = 0.
          frames_dropped = 0.
        run_count = run_count + 1

        frame_drop_ratio = frames_dropped / (1 + frames_dropped)
        prepare_only = vipc_dropped_frames > 0
        if prepare_only:
          cloudlog.error(f"skipping model eval. Dropped {vipc_dropped_frames} frames")

        bufs = {name: buf_extra if 'big' in name else buf_main for name in model.vision_input_names}
        transforms = {name: model_transform_extra if 'big' in name else model_transform_main for name in model.vision_input_names}
        inputs:dict[str, np.ndarray] = {
          'desire_pulse': vec_desire,
          'traffic_convention': traffic_convention,
        }

        mt1 = time.perf_counter()
        model_output = model.run(bufs, transforms, inputs, prepare_only)
        mt2 = time.perf_counter()
        model_execution_time = mt2 - mt1

        if model_output is not None:
          if frame_trace is not None:
            output_ns = _trace_boot_ns()
          modelv2_send = messaging.new_message('modelV2')
          drivingdata_send = messaging.new_message('drivingModelData')
          posenet_send = messaging.new_message('cameraOdometry')

          action = get_action_from_model(model_output, prev_action, lat_delay + DT_MDL, long_delay + DT_MDL, v_ego, lat_smooth_seconds, vEgoStopping)
          prev_action = action
          fill_model_msg(drivingdata_send, modelv2_send, model_output, action,
                         publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                         frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, live_calib_seen)

          desire_state = modelv2_send.modelV2.meta.desireState
          l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
          r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
          lane_change_prob = l_lane_change_prob + r_lane_change_prob
          # amapNavi 在 services.py 里频率是 0（on-demand），SubMaster 对这类服务的 alive
          # 恒为 True（cereal/messaging/__init__.py:155），用它判断「有没有数据」永远成立，
          # carrot_man 没发布时也会塞一个全 0 的默认结构进 DesireHelper。
          # 改成按接收时间判新鲜度：发布侧 20Hz，0.5s 没更新就当没有。
          now = time.monotonic()
          amap_fresh = (sm.seen['amapNavi'] and sm.valid['amapNavi'] and
                        0 <= now - sm.recv_time['amapNavi'] < 0.5 and
                        0 <= now - sm.logMonoTime['amapNavi'] * 1e-9 < 0.5)
          amap_navi = sm['amapNavi'] if amap_fresh else None
          DH.update(sm['carState'], modelv2_send.modelV2, sm['carControl'].latActive, lane_change_prob, sm['carrotMan'], sm['radarState'], amap_navi)
          modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
          modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction
          modelv2_send.modelV2.meta.desireLog = DH.desireLog #carrot
          drivingdata_send.drivingModelData.meta.laneChangeState = DH.lane_change_state
          drivingdata_send.drivingModelData.meta.laneChangeDirection = DH.lane_change_direction

          modelv2_send.modelV2.meta.laneWidthLeft = float(DH.left.lane_width)
          modelv2_send.modelV2.meta.laneWidthRight = float(DH.right.lane_width)
          modelv2_send.modelV2.meta.distanceToRoadEdgeLeft = float(DH.left.dist_to_edge)
          modelv2_send.modelV2.meta.distanceToRoadEdgeRight = float(DH.right.dist_to_edge)
          modelv2_send.modelV2.meta.desire = DH.desire
          modelv2_send.modelV2.meta.laneChangeProb = DH.lane_change_ll_prob
          modelv2_send.modelV2.meta.modelTurnSpeed = float(DH.model_turn_speed)
          modelv2_send.modelV2.meta.laneChangeAvailableLeft = DH.lane_change_available_left
          modelv2_send.modelV2.meta.laneChangeAvailableRight = DH.lane_change_available_right

          fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, live_calib_seen)
          pm.send('modelV2', modelv2_send)
          if frame_trace is not None:
            sent_ns = _trace_boot_ns()
          pm.send('drivingModelData', drivingdata_send)
          pm.send('cameraOdometry', posenet_send)
          if frame_trace is not None:
            # Record the actual VIPC inputs, not the latest roadCameraState or a synthetic second camera.
            frame_trace.append(["wide" if main_wide_camera else "road", meta_main.frame_id, meta_main.timestamp_eof,
                                meta_extra.frame_id if use_extra_client else None, meta_extra.timestamp_eof if use_extra_client else None,
                                output_ns, sent_ns])
            if len(frame_trace) == 20:
              _flush_frame_trace(frame_trace)
        last_vipc_frame_id = meta_main.frame_id
  finally:
    if model is not None:
      primary_error = sys.exc_info()[1]
      try:
        model.close()
      except Exception as cleanup:
        if primary_error is None:
          raise
        primary_error.add_note('model cleanup: ' + str(cleanup))
    if frame_trace:
      _flush_frame_trace(frame_trace)

if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    from openpilot.common.swaglog import cloudlog
    cloudlog.warning(f"child {PROCESS_NAME} got SIGINT")
  except Exception as exc:
    try:
      from openpilot.system import sentry
      sentry.capture_exception()
    except Exception as reporting:
      exc.add_note('exception reporting: ' + str(reporting))
    raise
