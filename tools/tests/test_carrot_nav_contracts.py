#!/usr/bin/env python3
"""Offline contracts for real Carrot methods; no cereal imports, IPC or device access.

The navigation methods are AST-extracted unchanged from their production classes.
Vision's module is imported without calling main; cv2 image primitives/video are
controlled substitutes. These checks are not App, model accuracy or vehicle tests.
"""
import ast
import contextlib
from enum import Enum
import importlib.util
import io
import math
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(os.environ.get('CARROT_TEST_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
CARROT = ROOT / 'selfdrive' / 'carrot'


def extract(filename, class_name, methods, namespace, enums=(), constants=()):
  path = CARROT / filename
  tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
  got = set()
  for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets):
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    if isinstance(node, ast.ClassDef) and node.name in enums:
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    if isinstance(node, ast.ClassDef) and node.name == class_name:
      for method in node.body:
        if isinstance(method, ast.FunctionDef) and method.name in methods:
          exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
          got.add(method.name)
  if got != set(methods):
    raise AssertionError(f'missing production methods: {set(methods) - got}')
  return namespace


class Clock:
  CLOCK_BOOTTIME = 7

  def __init__(self, now=1000.5):
    self.now = now
  def clock_gettime(self, _clock_id):
    return self.now
  def monotonic(self):
    return self.now
  def time(self):
    return self.now + 1700000000.0
  def sleep(self, sec):
    self.now += sec


class SubMasterFixture(dict):
  def __init__(self, state=1, source=1000.0, valid=True, alive=True, left=False, index=1, command="DETECT"):
    super().__init__(carrotMan=SimpleNamespace(trafficState=state, atcType='', activeCarrot=0,
                     carrotCmd=command, carrotCmdIndex=index,
                     xDistToTurn=0.0, desiredSpeed=80.0),
                     carState=SimpleNamespace(leftBlinker=left))
    self.alive = {'carrotMan': alive}
    self.valid = {'carrotMan': valid}
    self.logMonoTime = {'carrotMan': int(source * 1e9)}
    self.updated = {'carrotMan': False}
    self.recv_time = {'carrotMan': 1000.5}


class CarrotSourceTimeTests(unittest.TestCase):
  def setUp(self):
    self.clock = Clock()
    self.ns = extract('carrot_functions.py', 'CarrotPlanner', ['_update_carrot_man'],
                      {'time': self.clock, 'Enum': Enum, 'math': math, 'DT_MDL': 0.05,
                       'EventName': SimpleNamespace(trafficSignChanged='changed')},
                      enums=('XState',), constants=('TL_EXT_STALE_SEC',))
    self.p = SimpleNamespace(trafficState_carrot=0, extTrafficState=0, extTrafficStateT=0.0,
                             carrot_stay_stop=False, soft_hold_active=0, tlFusionMode=0, _tlAppFreshAfter=0.0,
                             _tlAppLastDetectIndex=None, _tlAppNeedsBaseline=False, _tlAppGreenFirstSourceT=None,
                             xState=self.ns['XState'].e2eStopped,
                             traffic_starting_count=0, events=set(), trafficLightDetectMode=2)

  def update(self, sm):
    return self.ns['_update_carrot_man'](self.p, sm, 0.0, 90.0)

  def test_cached_state_retains_producer_time(self):
    sm = SubMasterFixture()
    self.update(sm)
    self.assertEqual(self.p.extTrafficState, 1)
    self.assertEqual(self.p.extTrafficStateT, 1000.0)
    self.clock.now = 1000.9
    self.update(sm)
    self.assertEqual(self.p.extTrafficStateT, 1000.0, 'cache reads cannot renew source age')

  def test_republished_detect_and_display_do_not_renew_green(self):
    self.update(SubMasterFixture(state=2, index=7))
    for index, command in ((7, "DETECT"), (107, "DISPLAY")):
      self.clock.now = 1000.9
      self.update(SubMasterFixture(state=2, source=self.clock.now, index=index, command=command))
      self.assertEqual(self.p.extTrafficStateT, 1000.0)
    self.clock.now = 1001.0
    self.update(SubMasterFixture(state=2, source=1001.0, index=7))
    self.assertEqual(self.p.extTrafficState, 0)
    self.assertIsNone(self.p._tlAppStart)

  def test_source_age_rejects_boundary_future_invalid_and_absent_metadata(self):
    cases = [('boundary', 999.5, True), ('older', 998.0, True),
             ('future', 1000.6, True), ('zero', 0.0, True), ('invalid', 1000.0, False)]
    for name, source, valid in cases:
      with self.subTest(name=name):
        sm = SubMasterFixture(source=source, valid=valid)
        self.update(sm)
        self.assertEqual(self.p.extTrafficState, 0, name)
    sm = SubMasterFixture()
    sm.logMonoTime = {}
    self.update(sm)
    self.assertEqual(self.p.extTrafficState, 0)

  def test_stale_green_cannot_trigger_start_from_cached_red(self):
    self.p.trafficState_carrot = 1
    self.update(SubMasterFixture(state=2, source=998.0))
    self.assertEqual(self.p.xState, self.ns['XState'].e2eStopped)
    self.assertEqual(self.p.traffic_starting_count, 0)

  def test_fresh_green_is_only_a_candidate_before_fusion(self):
    self.update(SubMasterFixture(state=1, source=999.8))
    self.update(SubMasterFixture(index=2, state=2))
    self.assertTrue(self.p._tlAppStart)
    self.assertEqual(self.p.xState, self.ns['XState'].e2eStopped)
    self.assertEqual(self.p.traffic_starting_count, 0)

  def test_old_or_same_stamp_red_cannot_arm_transition(self):
    self.update(SubMasterFixture(state=1))
    self.update(SubMasterFixture(index=2, state=2))
    self.assertIsNone(self.p._tlAppStart)
    self.update(SubMasterFixture(index=3, state=1, source=1000.1))
    self.clock.now = 1001.2
    self.update(SubMasterFixture(index=4, state=2, source=1001.2))
    self.assertIsNone(self.p._tlAppStart)

  def test_old_red_before_mode_switch_cannot_arm_green(self):
    self.p._tlAppFreshAfter = 1000.1
    self.update(SubMasterFixture(state=1))
    self.update(SubMasterFixture(index=2, state=2, source=1000.2))
    self.assertFalse(self.p._tlAppStart)
    self.p.tlFusionMode = 3
    self.update(SubMasterFixture(index=3, state=1, source=1000.3, left=True))
    self.assertFalse(self.p.carrot_stay_stop)
    self.assertEqual(self.p.extTrafficState, 0)

  def test_disabled_and_stop_only_modes_cannot_trigger_start(self):
    for mode in (0, 1):
      with self.subTest(mode=mode):
        self.p.trafficLightDetectMode = mode
        self.p.trafficState_carrot = 1
        self.p.xState = self.ns['XState'].e2eStopped
        self.update(SubMasterFixture(state=2))
        self.assertEqual(self.p.xState, self.ns['XState'].e2eStopped)
        self.assertEqual(self.p.traffic_starting_count, 0)

  def test_dead_source_clears_left_turn_hold(self):
    self.p.carrot_stay_stop = True
    self.p.extTrafficState = 1
    self.update(SubMasterFixture(alive=False, left=True))
    self.assertFalse(self.p.carrot_stay_stop)
    self.assertEqual(self.p.extTrafficState, 0)


class AtcContractsTests(unittest.TestCase):
  def setUp(self):
    names = ['compute_delta_v_for_front', 'compute_delta_v_for_rear',
             'compute_delta_v_for_front_rear', 'update_auto_turn', 'calculate_current_speed']
    ns = extract('carrot_serv.py', 'CarrotServ', names,
                 {'np': np, 'math': math},
                 constants=('DT_NAV', 'RESTORE_UP_ACCEL_LIMIT', 'RESTORE_DOWN_ACCEL_LIMIT'))
    self.s = SimpleNamespace()
    for name in names:
      setattr(self.s, name, MethodType(ns[name], self.s))
    self.s.__dict__.update(autoTurnControlSpeedTurn=20, nRoadLimitSpeed=60,
      autoTurnControlTurnEnd=5, roadcate=2, autoForkDistOffset=0,
      autoDoForkBlinkerDist=0, autoDoForkDecalDist=0, autoForkDecalRate=0.8,
      autoForkSpeedMin=25, autoDoForkNavDist=0, autoKeepForkSpeed=5,
      nTBTNextRoadWidth=8, autoTurnDistOffset=0, xDistToTurnMax=1000,
      atc_activate_count=0, autoTurnMapChange=0, atc_paused=False,
      atc_speed_decal=0, fork_speed_keep_time=-1, autoNaviSpeedDecelRate=1,
      lidar_rvalid=False, lidar_lvalid=False, atc_speed_delta=5.0,
      bsd_v_ego_kph=60.0, atc_speed_delta_new=5.0, bsd_speed_keep_time=2,
      active_carrot=0, showDebugLog=0)
    self.sm = {'carState': SimpleNamespace(vCruise=80.0, vEgoCluster=55.0 / 3.6,
                                          steeringPressed=False, steeringTorque=0.0),
               'modelV2': SimpleNamespace(meta=SimpleNamespace(atcBsd=0)),
               'radarState': SimpleNamespace(leadOne=SimpleNamespace(status=False))}

  def test_front_rear_uses_front_obligation_numeric_witness(self):
    # 30m front at -2m/s: front=-5, wrong rear=0.
    # 10m rear at +2m/s: rear=-3. Existing merge of two negatives is min.
    self.assertEqual(self.s.compute_delta_v_for_front_rear(30000, -2, 10000, 2,
                                                         20.0, False, False), -5.0)

  def test_combined_front_and_rear_have_distinct_production_obligations(self):
    self.assertEqual(self.s.compute_delta_v_for_front(30000, -2, 20, False, False), -5.0)
    self.assertEqual(self.s.compute_delta_v_for_rear(30000, -2, 20, False, False), 0.0)
    self.assertEqual(self.s.compute_delta_v_for_rear(10000, 2, 20, False, False), -3.0)

  def test_keep_ticks_are_reachable_and_expire(self):
    ticks, speeds = [], []
    with contextlib.redirect_stdout(io.StringIO()):
      for _ in range(3):
        result = self.s.update_auto_turn(55, self.sm, -1, 1000, check_steer=True)
        ticks.append(self.s.bsd_speed_keep_time)
        speeds.append(result[0])
    self.assertEqual(ticks, [1, 0, -1])
    self.assertEqual(speeds[:2], [65.0, 65.0])
    self.assertLess(speeds[2], 65.0)

  def test_no_check_steer_does_not_advance_keep(self):
    with contextlib.redirect_stdout(io.StringIO()):
      self.s.update_auto_turn(55, self.sm, -1, 1000, check_steer=False)
    self.assertEqual(self.s.bsd_speed_keep_time, 2)

  def test_expired_counter_saturates_at_minus_one(self):
    self.s.bsd_speed_keep_time = -1
    with contextlib.redirect_stdout(io.StringIO()):
      self.s.update_auto_turn(55, self.sm, -1, 1000, check_steer=True)
    self.assertEqual(self.s.bsd_speed_keep_time, -1)


class ImagePrimitives:
  """Synthetic HSV primitive fixture, not a substitute for real cv2 inference."""
  COLOR_BGR2HSV = 40
  def __init__(self, hue=0):
    self.hsv = np.zeros((120, 160, 3), np.uint8)
    self.hsv[30:50, 70:90] = [hue, 255, 255]
    self.released = False
  def cvtColor(self, bgr, kind):
    return self.hsv.copy()
  def inRange(self, hsv, lo, hi):
    return (np.all((hsv >= lo) & (hsv <= hi), axis=2) * 255).astype(np.uint8)
  def connectedComponentsWithStats(self, mask, connectivity):
    yy, xx = np.where(mask)
    if len(xx) == 0:
      return 1, None, np.zeros((1, 5), int), None
    stats = np.array([[0, 0, 0, 0, 0], [min(xx), min(yy), max(xx)-min(xx)+1,
                      max(yy)-min(yy)+1, len(xx)]])
    return 2, None, stats, None
  def VideoCapture(self, _path):
    primitive = self
    class Capture:
      def isOpened(self):
        return True
      def read(self):
        return True, np.zeros((120, 160, 3), np.uint8)
      def release(self):
        primitive.released = True
    return Capture()


class VisionFallbackTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    spec = importlib.util.spec_from_file_location('carrot_vision_contract_fixture',
                                                CARROT / 'trafficlight_vision.py')
    cls.vision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cls.vision)

  def test_red_hsv_maps_to_red_semantics(self):
    with patch.dict(sys.modules, {'cv2': ImagePrimitives(hue=0)}):
      dets = self.vision.HeuristicBackend().infer(np.zeros((120, 160, 3), np.uint8))
    self.assertEqual(len(dets), 1)
    self.assertEqual(self.vision.CLS_TO_STATE[dets[0][0]], 1, 'red HSV must not become green')

  def test_green_hsv_maps_to_green_semantics(self):
    with patch.dict(sys.modules, {'cv2': ImagePrimitives(hue=60)}):
      dets = self.vision.HeuristicBackend().infer(np.zeros((120, 160, 3), np.uint8))
    self.assertEqual(len(dets), 1)
    self.assertEqual(self.vision.CLS_TO_STATE[dets[0][0]], 2, 'green HSV must not become red')

  def test_fallback_one_frame_publishes_without_backend_attribute_error(self):
    args = SimpleNamespace(force=True, hz=3.0, model='missing.onnx', imgsz=0,
      conf=0.35, iou=0.45, resize='letterbox', window=0.8, video='synthetic',
      stream='road', audit='', audit_max=10, state_path='capture-only', verbose=False,
      lat_limit=150.0, once=True, snapshot='', allow_heuristic=True)
    outputs = []
    with patch.dict(sys.modules, {'cv2': ImagePrimitives()}), \
         patch.object(self.vision, 'YoloBackend', side_effect=RuntimeError('forced unavailable')), \
         patch.object(self.vision, 'param_num', return_value=0), \
         patch.object(self.vision, 'nav_gate', return_value=(None, False)), \
         patch.object(self.vision, 'Nv12Source', side_effect=AssertionError('no camera allowed')), \
         patch.object(self.vision, 'publish', side_effect=lambda *a: outputs.append(a)), \
         contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(self.vision.run_loop(args), 0)
    self.assertTrue(outputs)
    self.assertEqual(outputs[0][1], 0, 'startup invalidates any old state')
    frame_outputs = [o for o in outputs if 'rz' in o[3]]
    self.assertEqual(len(frame_outputs), 1)
    self.assertEqual(frame_outputs[0][3]['kind'], 'heuristic')
    self.assertEqual(frame_outputs[0][3]['rz'], 'none')
    self.assertEqual(outputs[-1][1], 0, 'exit clears the published state')
  def test_default_missing_model_publishes_unknown_without_camera(self):
    args = SimpleNamespace(force=True, hz=3.0, model='missing.onnx', imgsz=0,
      conf=0.35, iou=0.45, resize='letterbox', window=0.8, video='',
      stream='road', audit='', audit_max=10, state_path='capture-only', verbose=False,
      lat_limit=150.0, once=True, snapshot='')
    outputs = []
    with patch.object(self.vision, 'YoloBackend', side_effect=RuntimeError('missing model')), \
         patch.object(self.vision, 'param_num', return_value=0), \
         patch.object(self.vision, 'Nv12Source', side_effect=AssertionError('must not open camera')), \
         patch.object(self.vision, 'publish', side_effect=lambda *a: outputs.append(a)), \
         contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(self.vision.run_loop(args), 2)
    self.assertTrue(outputs)
    self.assertTrue(all(o[1] == 0 for o in outputs))
    self.assertEqual(outputs[-1][3]['reason'], 'backend_unavailable')

  def test_camera_initialization_failure_publishes_unknown(self):
    args = SimpleNamespace(force=True, hz=3.0, model='model.onnx', imgsz=0,
      conf=0.35, iou=0.45, resize='letterbox', window=0.8, video='',
      stream='road', audit='', audit_max=10, state_path='capture-only', verbose=False,
      lat_limit=150.0, once=True, snapshot='')
    outputs = []
    backend = SimpleNamespace(kind='fixture', resize='none')
    with patch.object(self.vision, 'YoloBackend', return_value=backend), \
         patch.object(self.vision, 'param_num', return_value=0), \
         patch.object(self.vision, 'Nv12Source', side_effect=RuntimeError('no stream')), \
         patch.object(self.vision, 'publish', side_effect=lambda *a: outputs.append(a)), \
         contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(self.vision.run_loop(args), 2)
    self.assertTrue(outputs)
    self.assertEqual(outputs[-1][1], 0)
    self.assertEqual(outputs[-1][3]['reason'], 'source_unavailable')

  def test_stream_timeout_publishes_unknown_and_clears_previous_votes(self):
    args = SimpleNamespace(force=True, hz=3.0, model='fixture', imgsz=0,
      conf=0.35, iou=0.45, resize='letterbox', window=0.8, video='',
      stream='road', audit='', audit_max=10, state_path='capture-only', verbose=False,
      lat_limit=150.0, once=False, snapshot='')
    clock = Clock(now=1000.1)
    frame = np.zeros((120, 160, 3), np.uint8)
    sequence = iter([frame, frame, None, frame])
    next_fid = [0]
    def read(_timeout):
      try:
        current = next(sequence)
      except StopIteration:
        raise KeyboardInterrupt
      if current is None:
        return None
      next_fid[0] += 1
      return current, next_fid[0], clock.monotonic() - 0.01
    backend = SimpleNamespace(kind='fixture', resize='none',
                              infer=lambda bgr: [(2, 0.9, 70, 30, 90, 50)])
    outputs = []
    with patch.object(self.vision, 'YoloBackend', return_value=backend), \
         patch.object(self.vision, 'param_num', return_value=0), \
         patch.object(self.vision, 'nav_gate', return_value=(None, False)), \
         patch.object(self.vision, 'Nv12Source', return_value=SimpleNamespace(read=read)), \
          patch.object(self.vision, 'time', clock), \
         patch.object(self.vision, 'publish', side_effect=lambda *a: outputs.append(a)), \
         contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(self.vision.run_loop(args), 0)
    self.assertIn(1, [o[1] for o in outputs], 'two initial frames must establish a red vote')
    timeout_index = next(i for i, o in enumerate(outputs) if o[3].get('reason') == 'source_timeout')
    self.assertTrue(all(o[1] == 0 for o in outputs[timeout_index:]),
                    'a lone post-timeout frame cannot reuse old votes')

  def test_duplicate_frame_id_is_rejected_without_reusing_votes(self):
    args = SimpleNamespace(force=True, hz=3.0, model='fixture', imgsz=0,
      conf=0.35, iou=0.45, resize='letterbox', window=0.8, video='',
      stream='road', audit='', audit_max=10, state_path='capture-only', verbose=False,
      lat_limit=150.0, once=False, snapshot='')
    clock = Clock(now=1000.1)
    frame = np.zeros((120, 160, 3), np.uint8)
    sequence = iter([(frame, 7), (frame, 7), None, (frame, 8)])
    def read(_timeout):
      try:
        item = next(sequence)
      except StopIteration:
        raise KeyboardInterrupt
      if item is None:
        return None
      bgr, fid = item
      return bgr, fid, clock.monotonic() - 0.01
    backend = SimpleNamespace(kind='fixture', resize='none',
                              infer=lambda bgr: [(2, 0.9, 70, 30, 90, 50)])
    outputs = []
    with patch.object(self.vision, 'YoloBackend', return_value=backend), \
         patch.object(self.vision, 'param_num', return_value=0), \
         patch.object(self.vision, 'nav_gate', return_value=(None, False)), \
         patch.object(self.vision, 'Nv12Source', return_value=SimpleNamespace(read=read)), \
         patch.object(self.vision, 'time', clock), \
         patch.object(self.vision, 'publish', side_effect=lambda *a: outputs.append(a)), \
         contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(self.vision.run_loop(args), 0)
    self.assertIn('frame_duplicate', [o[3].get('reason') for o in outputs])
    self.assertTrue(all(o[1] == 0 for o in outputs),
                    'duplicate frame id cannot establish or preserve a vote')

  def test_main_accepts_manager_entry_without_required_arguments(self):
    with patch.object(sys, 'argv', ['manager', '--unrelated-manager-option']), \
         patch.object(self.vision, 'param_str', side_effect=lambda key, default: default), \
         patch.object(self.vision, 'run_loop', return_value=0) as run:
      self.assertEqual(self.vision.main(), 0)
    run.assert_called_once()
    self.assertFalse(run.call_args.args[0].force)
    self.assertFalse(run.call_args.args[0].allow_heuristic)

  def test_probe_without_explicit_camera_flag_never_opens_stream(self):
    args = SimpleNamespace(model='fixture', imgsz=0, conf=0.35, iou=0.45,
                           resize='letterbox', stream='road', state_path='capture-only')
    backend = SimpleNamespace(kind='fixture', infer=lambda img: [])
    with patch.object(self.vision, 'YoloBackend', return_value=backend), \
         patch.object(self.vision, 'Nv12Source', side_effect=AssertionError('camera forbidden')) as source, \
         contextlib.redirect_stdout(io.StringIO()):
      self.assertEqual(self.vision.probe(args), 0)
    source.assert_not_called()


class ActualVisionFusionConsumerTests(unittest.TestCase):
  """Normal CarrotPlanner construction + actual producer JSON publish/read."""
  @classmethod
  def setUpClass(cls):
    if not sys.platform.startswith('linux'):
      raise unittest.SkipTest('normal CarrotPlanner Params/native fusion requires the private Linux profile')
    cls._owned = __import__('tempfile').TemporaryDirectory(prefix='i3-vision-')
    cls.root = Path(cls._owned.name)
    cls.params_root = cls.root / 'params-native'
    cls.public_params_root = cls.root / 'params-public'
    cls.params_root.mkdir()
    cls.public_params_root.mkdir()
    cls.vision_file = cls.root / 'vision.json'
    cls.nav_file = cls.root / 'nav.json'
    cls._saved_env = {name: os.environ.get(name) for name in (
      'PARAMS_ROOT', 'OP_PARAM_DIR', 'OPENPILOT_PREFIX',
      'OP_TRAFFIC_LIGHT_STATE_PATH', 'OP_NAV_LIGHT_AHEAD_PATH')}
    os.environ.update({
      'PARAMS_ROOT': str(cls.params_root),
      'OP_PARAM_DIR': str(cls.public_params_root),
      'OPENPILOT_PREFIX': 'i3-vision-' + str(os.getpid()),
    })
    from common.params import Params
    Params().put_int('MyDrivingMode', 3)
    from openpilot.selfdrive.carrot import carrot_functions as carrot_module
    from openpilot.selfdrive.carrot.trafficlight_vision import publish
    cls.carrot_module = carrot_module
    cls.CarrotPlanner = carrot_module.CarrotPlanner
    cls.publish = staticmethod(publish)
    # Preserve caller module paths even when this class is pre-imported.
    os.environ.update({
      'OP_TRAFFIC_LIGHT_STATE_PATH': str(cls.vision_file),
      'OP_NAV_LIGHT_AHEAD_PATH': str(cls.nav_file),
    })
    cls.enterClassContext(patch.multiple(carrot_module,
      TL_VIS_STATE_PATH=str(cls.vision_file), TL_NAV_AHEAD_PATH=str(cls.nav_file)))

  @classmethod
  def tearDownClass(cls):
    for name, value in cls._saved_env.items():
      if value is None:
        os.environ.pop(name, None)
      else:
        os.environ[name] = value
    cls._owned.cleanup()

  def setUp(self):
    self.vision_file = self.root / 'vision.json'
    self.vision_file.unlink(missing_ok=True)
    self.nav_file.unlink(missing_ok=True)
    self.p = self.CarrotPlanner()
    self.p.trafficLightDetectMode = 2
    self.p.tlFusionMode = 1
    self.p.myDrivingMode = self.carrot_module.DrivingMode.Normal
    self.p.tlHighway = False
    self.p.tlGateOpenPrev = True
    self.p._tlWarmupPending = False
    self.p.trafficState = self.carrot_module.TrafficState.red
    self.p.extTrafficState = 0
    self.p.extTrafficStateT = 0.0
    self.p.navTlDist = None
    self.p.visTrafficReadT = 0.0
    self.car_state = SimpleNamespace(steeringAngleDeg=0.0)

  def _publish(self, *, state=2, seq=0, source_time_ns=10_000_000_000,
               kind='camera_live', epoch='boot-i3', extra=None):
    payload = {
      'observation_version': 1,
      'source_id': 'owned-camera-fixture',
      'source_kind': kind,
      'source_clock': 'boottime' if kind == 'camera_live' else 'replay',
      'source_time_ns': source_time_ns,
      'sequence': seq,
      'epoch_id': epoch,
      'frame_clock': 'CLOCK_BOOTTIME' if kind == 'camera_live' else 'video_pts',
      'frame_id': seq,
      'frame_ts': source_time_ns / 1e9,
    }
    if extra:
      payload.update(extra)
    # Existing production publisher atomically writes an owned file. Its wall ts
    # remains publication time and is not used to validate camera EOF age.
    self.publish(str(self.vision_file), state, 0.95, payload)

  def _tick(self, now_ns):
    return self.p._apply_ext_traffic_state(self.car_state, 0.0,
                                           now_boottime_ns=now_ns)

  def test_unselected_sources_cannot_release_model_red(self):
    self.p.tlFusionMode = 0
    for seq in range(3):
      stamp = 10_000_000_000 + seq * 100_000_000
      self._publish(state=2, seq=seq, source_time_ns=stamp)
      self._tick(stamp + 10_000_000)
      self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)
    self.p.tlFusionMode = 3
    self.p.extTrafficState = 2
    self.p.extTrafficStateT = self.carrot_module.time.monotonic()
    self.vision_file.unlink()
    self._tick(stamp + 20_000_000)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)

  def test_conflict_never_releases_or_arms_start_in_either_direction(self):
    self.p.xState = self.carrot_module.XState.e2eStopped
    self.p.stopping_count = self.p.soft_hold_active = 0
    self.p.traffic_starting_count = 0
    self.p.events = set()
    with patch.object(self.carrot_module.time, 'monotonic', return_value=1000.5):
      for seq in range(10):
        # Each direction gets more than three distinct confirmed frames.
        camera = 1 if seq < 5 else 2
        stamp = 10_000_000_000 + seq * 100_000_000
        self._publish(state=camera, seq=seq, source_time_ns=stamp, extra={'countdown_s': 3})
        if seq == 0:
          self.p._update_carrot_man(SubMasterFixture(state=1), 0.0, 90.0)
          self._tick(stamp + 10_000_000)  # pending epoch, establish App red
          continue
        self.p.tlFusionMode = 1 if seq == 1 else 2
        self.p._update_carrot_man(SubMasterFixture(index=seq + 1, state=3 - camera, source=1000.0 + seq * .05), 0.0, 90.0)
        self.assertEqual(self.p.xState, self.carrot_module.XState.e2eStopped)
        self.p.trafficState = self.carrot_module.TrafficState.green
        self._tick(stamp + 10_000_000)
        self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)
        self.assertIsNone(self.p._tlAppGreenFirstSourceT)
        self.assertIsNone(self.p._tlVisionGreenFirstSourceNs)
        self.assertEqual(self.p.xState, self.carrot_module.XState.e2eStopped)
        self.assertEqual(self.p.traffic_starting_count, 0)
        self.assertFalse(self.p.events)
        self.p._read_traffic_light_countdown()
        self.assertIsNone(self.p.trafficLightCountdownSec)

  def _switch_modes(self, detect, fusion):
    self.p.params_count = 9
    settings = {'TrafficLightDetectMode': detect, 'MyDrivingMode': self.p.myDrivingMode.value}
    with patch.object(self.p, 'params', SimpleNamespace(get_int=lambda k: settings.get(k, 0))), \
         patch.object(self.carrot_module, '_param_file_int', return_value=fusion):
      self.p._params_update()

  def test_detect_mode_switch_clears_app_history_and_green_votes(self):
    with patch.object(self.carrot_module.time, 'monotonic', return_value=1000.5) as clock:
      self.p._update_carrot_man(SubMasterFixture(state=1), 0., 90.)
      self.assertEqual(self.p.trafficState_carrot, 1)
      self.p._tlAppGreenFirstSourceT = 1000.0
      self.p._tlVisionGreenFirstSourceNs = 10_000_000_000
      self._switch_modes(1, self.p.tlFusionMode)
      self.assertEqual(self.p.trafficLightDetectMode, 1)
      self.assertEqual(self.p.trafficState_carrot, 0)
      self.assertIsNone(self.p._tlAppGreenFirstSourceT)
      self.assertIsNone(self.p._tlVisionGreenFirstSourceNs)
      self.assertFalse(self.p.tlGateOpenPrev)
      for t in (1000.6, 1000.7):
        clock.return_value = t + .001
        self.p._update_carrot_man(SubMasterFixture(state=1, source=t), 0., 90.)
        self.assertEqual(self.p.extTrafficState, 0)
      self.p._update_carrot_man(SubMasterFixture(index=2, state=1, source=1000.7), 0., 90.)
      self.assertEqual(self.p.extTrafficState, 1)

  def test_app_warmup_uses_distinct_detects_and_restarts_after_gap(self):
    with patch.object(self.carrot_module.time, 'monotonic', return_value=1000.0) as clock:
      self.p._update_carrot_man(SubMasterFixture(state=2), 0., 90.)
      self._switch_modes(2, 0)

      def tick(t, index):
        clock.return_value = t + .001
        self.p._update_carrot_man(SubMasterFixture(index=index, state=2, source=t), 0., 90.)
        self._tick(10_000_000_000)

      tick(1000.05, 1)
      tick(1000.1, 1)
      self.assertEqual(self.p.extTrafficState, 0)
      tick(1000.25, 2)
      tick(1000.75, 3)
      # No consumer ticks during the 1s outage. Count 1.5s from the next new DETECT.
      for i in range(30):
        tick(1001.75 + i * .05, 4 + i // 10)
        self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)
      tick(1003.25, 7)
      self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.green)

  def test_camera_warmup_uses_post_switch_eof_and_restarts_after_gap(self):
    source = 10_000_000_000
    for seq in (0, 1):
      stamp = source + seq * 100_000_000
      self._publish(state=1, seq=seq, source_time_ns=stamp)
      self._tick(stamp + 10_000_000)
    self._switch_modes(2, 3)
    self.p.trafficState = self.carrot_module.TrafficState.off
    self._tick(stamp + 20_000_000)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.off)
    self.p.trafficState = self.carrot_module.TrafficState.red
    self._publish(state=2, seq=2, source_time_ns=source + 200_000_000)
    self._tick(source + 210_000_000)
    # 500ms is the EOF expiry boundary, even if no stale tick was processed.
    for i in range(31):
      stamp = source + 700_000_000 + i * 50_000_000
      if i % 5 == 0:
        self._publish(state=2, seq=3 + i // 5, source_time_ns=stamp)
      self._tick(stamp + 10_000_000)
      expected = self.carrot_module.TrafficState.green if i == 30 else self.carrot_module.TrafficState.red
      self.assertEqual(self.p.trafficState, expected)

  def test_app_transition_needs_open_gate_and_fusion(self):
    self.p.tlFusionMode = 0
    self.p.xState = self.carrot_module.XState.e2eStopped
    self.p.stopping_count = self.p.soft_hold_active = 0
    self.p.events = set()
    with patch.object(self.carrot_module.time, 'monotonic', return_value=1000.5):
      self.p._update_carrot_man(SubMasterFixture(state=1), 0.0, 90.0)
      self.p._update_carrot_man(SubMasterFixture(index=2, state=2, source=1000.2), 0.0, 90.0)
      self.assertEqual(self.p.xState, self.carrot_module.XState.e2eStopped)
      self._tick(10_010_000_000)
      self.assertEqual(self.p.xState, self.carrot_module.XState.e2eCruise)
      self.assertEqual(self.p.traffic_starting_count, 200.0)

  def test_warm_red_live_epoch_confirmation_and_eof_rechecked_inside_cache(self):
    source = 10_000_000_000
    self._publish(seq=0, source_time_ns=source)
    self._tick(source + 10_000_000)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red,
                     'warmred cannot be released by the first pending epoch frame')

    self._publish(seq=1, source_time_ns=source + 100_000_000)
    self.p.visTrafficReadT = 0.0
    self._tick(source + 150_000_000)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.green)
    self.assertEqual(self.p.extTrafficState, 0, 'no App source is required for this mode-1 fixture')
    self.assertIsNone(self.p.navTlDist, 'no navigation prior is present')
    self.assertEqual(self.p._visionEvaluation.source_kind, 'camera_live')
    self.assertIsNotNone(self.p._visionEvaluation.watermark)
    self.assertTrue(self.p._visionEvaluation.watermark.confirmed)

    watermark = self.p._visionWatermark
    # No disk reread: every fusion tick still recomputes EOF age on the cached tuple.
    self.p.trafficState = self.carrot_module.TrafficState.red
    self._tick(source + 100_000_000 + 499_999_999)
    self.assertEqual(self.p._visionEvaluation.fusion_state, 2)
    self.assertFalse(self.p._visionEvaluation.new_observation)
    self.assertEqual(self.p._visionWatermark, watermark)

    self.p.trafficState = self.carrot_module.TrafficState.red
    self._tick(source + 100_000_000 + 500_000_000)
    self.assertEqual(self.p._visionEvaluation.fusion_state, 0)
    self.assertIsNotNone(self.p._visionEvaluation.reason)
    self.assertEqual(self.p._visionWatermark.source_id, watermark.source_id)
    self.assertEqual(self.p._visionWatermark.epoch_id, watermark.epoch_id)
    self.assertEqual(self.p._visionWatermark.sequence, watermark.sequence)
    self.assertEqual(self.p._visionWatermark.source_time_ns, watermark.source_time_ns)
    self.assertFalse(self.p._visionWatermark.confirmed,
                     'stale rejection retains source identity but withdraws fusion')

  def test_legacy_replay_and_synthetic_are_diagnostic_only(self):
    cases = [
      ('legacy', {'state': 2, 'conf': 0.95, 'ts': 1700000000.0}),
      ('historical_replay', {'observation_version': 1, 'source_id': 'replay',
         'source_kind': 'historical_replay', 'source_clock': 'replay',
         'source_time_ns': 10_000_000_000, 'sequence': 1, 'epoch_id': 'video',
         'frame_clock': 'video_pts', 'frame_id': 1, 'frame_ts': 10.0,
         'state': 2, 'conf': 0.95, 'ts': 1700000000.0}),
      ('synthetic', {'observation_version': 1, 'source_id': 'fixture',
         'source_kind': 'synthetic', 'source_clock': 'replay',
         'source_time_ns': 10_000_000_000, 'sequence': 1, 'epoch_id': 'synthetic',
         'frame_clock': 'video_pts', 'frame_id': 1, 'frame_ts': 10.0,
         'state': 2, 'conf': 0.95, 'ts': 1700000000.0}),
    ]
    for kind, fields in cases:
      with self.subTest(kind=kind):
        fields = dict(fields)
        state = fields.pop('state')
        conf = fields.pop('conf')
        self.publish(str(self.vision_file), state, conf, fields)
        self.p.visTrafficReadT = 0.0
        self.p.trafficState = self.carrot_module.TrafficState.red
        self._tick(10_100_000_000)
        self.assertEqual(self.p._visionEvaluation.fusion_state, 0)
        self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)
        if kind != 'legacy':
          self.assertEqual(self.p._visionEvaluation.source_kind, kind)
        self.assertIsNotNone(self.p._visionEvaluation.reason)

  def test_missing_and_bad_payload_revoke_cache_without_wall_time_fallback(self):
    self._publish(seq=1)
    self._tick(10_100_000_000)
    self.vision_file.unlink()
    self.p.trafficState = self.carrot_module.TrafficState.red
    self._tick(10_200_000_000)
    self.assertEqual(self.p._visionEvaluation.fusion_state, 0)
    self.assertEqual(self.p._visionEvaluation.reason, 'observation_missing')
    self.vision_file.write_text('{ malformed', encoding='utf-8')
    self.p.visTrafficReadT = 0.0
    self._tick(10_300_000_000)
    self.assertEqual(self.p._visionEvaluation.fusion_state, 0)

  def test_bad_or_empty_in_place_update_withdraws_before_cached_read_interval(self):
    source = 10_000_000_000
    self._publish(seq=0, source_time_ns=source)
    self._tick(source + 10_000_000)
    self._publish(seq=1, source_time_ns=source + 100_000_000)
    self._tick(source + 150_000_000)
    self.assertEqual(self.p._visionEvaluation.fusion_state, 2)

    cached_read_time = self.p.visTrafficReadT
    self.vision_file.write_text('{ malformed', encoding='utf-8')
    self.p.trafficState = self.carrot_module.TrafficState.red
    self._tick(source + 200_000_000)
    self.assertGreaterEqual(self.p.visTrafficReadT, cached_read_time)
    self.assertLess(self.p.visTrafficReadT - cached_read_time,
                    self.carrot_module.TL_VIS_READ_INTERVAL,
                    'file signature change triggers a read before cadence expiry')
    self.assertEqual(self.p._visionEvaluation.reason, 'observation_missing')
    self.assertEqual(self.p._visionEvaluation.fusion_state, 0)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)

    self.vision_file.write_text('', encoding='utf-8')
    self._tick(source + 250_000_000)
    self.assertEqual(self.p._visionEvaluation.reason, 'observation_missing')
    self.assertEqual(self.p._visionEvaluation.fusion_state, 0)

  def test_duplicate_confirmed_green_cannot_accumulate_visual_confirmation_votes(self):
    import json
    import time as wall_time

    self.nav_file.write_text(json.dumps({'ts': wall_time.time(), 'dist': 5.0, 'n': 1}),
                             encoding='utf-8')
    self.p.navTlReadT = 0.0
    source = 10_000_000_000
    self._publish(state=2, seq=0, source_time_ns=source)
    self._tick(source + 10_000_000)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)

    self._publish(state=2, seq=1, source_time_ns=source + 100_000_000)
    self.p.visTrafficReadT = 0.0
    self._tick(source + 150_000_000)
    self.assertTrue(self.p._visionEvaluation.watermark.confirmed)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)
    first_source = self.p._tlVisionGreenFirstSourceNs

    # Re-reading the same accepted tuple before its EOF expires must not advance
    # the source-time confirmation clock or produce a new green vote.
    self.p.visTrafficReadT = 0.0
    self._tick(source + 200_000_000)
    self.assertFalse(self.p._visionEvaluation.new_observation)
    self.assertEqual(self.p._tlVisionGreenFirstSourceNs, first_source)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red)

    self._publish(state=2, seq=2, source_time_ns=source + 400_000_000)
    self.p.visTrafficReadT = 0.0
    self._tick(source + 450_000_000)
    self.assertTrue(self.p._visionEvaluation.new_observation)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red,
                     'unique observations span only 0.3s of the 0.6s nav guard')

    self._publish(state=2, seq=2, source_time_ns=source + 400_000_000)
    self.p.visTrafficReadT = 0.0
    self._tick(source + 490_000_000)
    self.assertFalse(self.p._visionEvaluation.new_observation)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.red,
                     'a duplicate cannot satisfy the remaining confirmation interval')

    self._publish(state=2, seq=3, source_time_ns=source + 700_000_000)
    self.p.visTrafficReadT = 0.0
    self._tick(source + 750_000_000)
    self.assertTrue(self.p._visionEvaluation.new_observation)
    self.assertEqual(self.p.trafficState, self.carrot_module.TrafficState.green)


if __name__ == '__main__':
  unittest.main(verbosity=2)
