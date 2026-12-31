#!/usr/bin/env python3
"""Driving contracts for a read-only, isolated Linux native test tree.

The parent tests create exact owned Params roots and a unique msgq prefix. Any
NETA/Controls constructor which owns a daemon writer runs in a short-lived child;
there is no manager, device fingerprint, Panda, sendcan, or CAN transmission.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
import uuid

ROOT = Path(__file__).resolve().parents[2]
NAV_PATH = 'selfdrive/experience/navigation_config.py'


def _require_isolated_tree():
  # bwrap hides host /proc/1/ns/* from the unprivileged inner user namespace.
  # The external launcher captures its own network/IPC/mount namespace ids
  # before entering bwrap and passes them here. The test compares every inner
  # namespace against that live launcher baseline; this variable alone does not
  # create isolation and must be paired with the documented bwrap command.
  raw_baseline = os.getenv('VERIFICATION_HOST_NAMESPACES')
  if raw_baseline:
    try:
      baseline = json.loads(raw_baseline)
    except (TypeError, ValueError):
      raise RuntimeError('invalid captured launcher namespace identities') from None
    if not isinstance(baseline, dict) or set(baseline) != {'net', 'ipc', 'mnt'} or \
       any(type(value) is not str or not value.startswith(('net:[', 'ipc:[', 'mnt:['))
           for value in baseline.values()):
      raise RuntimeError('incomplete captured launcher namespace identities')
  else:
    baseline = {k: os.readlink('/proc/1/ns/' + k) for k in ('net', 'ipc', 'mnt')}
  current = {k: os.readlink('/proc/self/ns/' + k) for k in ('net', 'ipc', 'mnt')}
  if (not __debug__ or sys.platform != 'linux' or Path.cwd() != ROOT or os.getenv('SIMULATION') != '1'
      or sys.prefix == sys.base_prefix or Path(sys.executable).parent.parent != Path(sys.prefix)
      or any(not (os.statvfs(p).f_flag & os.ST_RDONLY) for p in (ROOT, __file__, ROOT / NAV_PATH))
      or any(current[k] == baseline[k] for k in ('net', 'ipc', 'mnt'))):
    raise RuntimeError('driving tests require an isolated read-only Linux tree and a private venv')


def _expected_adapter():
  path = ROOT / NAV_PATH
  if path.resolve(strict=True) != path:
    raise AssertionError(('expected an in-tree navigation module', path))
  return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def _check_adapter(adapter, planner):
  from openpilot.selfdrive.experience import navigation_config
  module = sys.modules[planner.__module__]
  path = Path(navigation_config.__file__).resolve(strict=True)
  expected = _expected_adapter()
  if (str(path) != expected['path'] or adapter is not navigation_config.NavigationParamsAdapter
      or module.NavigationParamsAdapter is not adapter):
    raise AssertionError((path, 'unexpected planner navigation adapter'))
  return expected


def _owned_environment(root: Path, prefix: str):
  params_native = root / 'params-native'
  params_public = root / 'params-public'
  params_native.mkdir(parents=True, exist_ok=False)
  params_public.mkdir(parents=True, exist_ok=False)
  home = root / 'home'
  home.mkdir()
  (root / 'logs').mkdir()
  (root / 'cache').mkdir()
  ipc = Path('/dev/shm') / prefix
  env = dict(os.environ)
  env.update({
    'PARAMS_ROOT': str(params_native),
    'OP_PARAM_DIR': str(params_public),
    'OPENPILOT_PREFIX': prefix,
    'HOME': str(home),
    'LOG_ROOT': str(root / 'logs'),
    'COMMA_CACHE': str(root / 'cache'),
    'OP_TRAFFIC_LIGHT_STATE_PATH': str(root / 'vision.json'),
    'OP_NAV_LIGHT_AHEAD_PATH': str(root / 'nav.json'),
    'OP_NAV_PARAMS_PATH': str(root / 'navigation-params.json'),
    'NETA_BUS_OFFSET_PATH': str(root / 'neta-bus-offset'),
    'PYTHONDONTWRITEBYTECODE': '1',
    'SIMULATION': '1',
  })
  return env, ipc


class OwnedNativeTestCase(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    if not sys.platform.startswith('linux'):
      raise unittest.SkipTest('complete native driving consumers require a Linux native profile')
    _require_isolated_tree()
    cls._owned = tempfile.TemporaryDirectory(prefix='i3-driving-')
    cls.owned_root = Path(cls._owned.name)
    cls.prefix = 'i3-' + uuid.uuid4().hex
    cls.env, cls.ipc_root = _owned_environment(cls.owned_root, cls.prefix)
    cls._saved_env = {key: os.environ.get(key) for key in cls.env if key in {
        'PARAMS_ROOT', 'OP_PARAM_DIR', 'OPENPILOT_PREFIX', 'HOME', 'LOG_ROOT',
        'COMMA_CACHE', 'OP_TRAFFIC_LIGHT_STATE_PATH', 'OP_NAV_LIGHT_AHEAD_PATH',
        'OP_NAV_PARAMS_PATH', 'NETA_BUS_OFFSET_PATH',
       'PYTHONDONTWRITEBYTECODE', 'SIMULATION', 'VERIFICATION_HOST_NAMESPACES'}}
    os.environ.update({key: cls.env[key] for key in cls._saved_env})
    cls.capture_root = cls.owned_root / 'child-captures'
    cls.capture_root.mkdir()

  @classmethod
  def tearDownClass(cls):
    for key, value in cls._saved_env.items():
      if value is None:
        os.environ.pop(key, None)
      else:
        os.environ[key] = value
    ipc = cls.ipc_root.resolve()
    if ipc.parent == Path('/dev/shm').resolve() and ipc.name.startswith('i3-') and ipc.exists():
      shutil.rmtree(ipc)
    cls._owned.cleanup()

  def _run_owned_child(self, mode):
    from tools.verification.capture import capture_command

    python = Path(sys.executable)
    # /usr/bin/env is a symlink on Q8B. The capture API deliberately refuses
    # symlink executables, so invoke the same coreutils env applet through its
    # regular executable and preserve the candidate venv's lexical Python path.
    argv = ['/usr/bin/coreutils', 'env', '--', str(python), '-B', '-m',
            'tools.tests.test_driving_native_contract', mode]
    capture_path = self.capture_root / (mode.replace('--', '') + '-' + uuid.uuid4().hex)
    inputs = [
        python.resolve(strict=True), python.parent.parent / 'pyvenv.cfg',
        ROOT / 'tools/verification/capture.py',
        ROOT / 'tools/verification/identity.py',
        ROOT / NAV_PATH,
        ROOT / 'selfdrive/experience/config.py',
        ROOT / 'opendbc_repo/opendbc/feature_compat.py',
        ROOT / 'cereal/custom.capnp',
        ROOT / 'cereal/messaging/__init__.py',
        ROOT / 'selfdrive/controls/lib/longitudinal_mpc_lib/long_mpc.py',
        Path(__file__).resolve(),
        ROOT / 'selfdrive/carrot/carrot_functions.py',
        ROOT / 'selfdrive/carrot/trafficlight_vision.py',
        ROOT / 'selfdrive/experience/perception/vision_state.py',
        ROOT / 'selfdrive/experience/motion/vehicle_observations.py',
        ROOT / 'selfdrive/controls/controlsd.py',
        ROOT / 'selfdrive/controls/lib/longcontrol.py',
        ROOT / 'selfdrive/controls/lib/longitudinal_planner.py',
        ROOT / 'opendbc_repo/opendbc/car/neta/carstate.py',
        ROOT / 'opendbc_repo/opendbc/car/neta/interface.py',
        ROOT / 'opendbc_repo/opendbc/car/neta/values.py',
        ROOT / 'opendbc_repo/opendbc/car/neta/control_guard.py',
        ROOT / 'opendbc_repo/opendbc/can/parser.py',
        ROOT / 'opendbc_repo/opendbc/dbc/neta_s_canfd.dbc',
      ]
    record = capture_command(
      argv, output_new=capture_path, cwd=ROOT, env=dict(os.environ), inputs=inputs,
      timeout=180.0, expected_exit=0, execution_kind='child', network='deny',
      isolation='external',
       external_isolation=(
         'Outer launcher enforces bubblewrap read-only root, private net/ipc/mount '
         'namespaces, private /tmp and /dev/shm, and an empty /data overlay. '
         'Launcher namespace ids are read before bwrap and passed as '
         'VERIFICATION_HOST_NAMESPACES; the child independently checks all three '
         'current namespace ids against that baseline. Capture records but does '
         'not itself enforce this outer OS isolation. Capture supplies separate '
        'PARAMS_ROOT and OP_PARAM_DIR, private HOME/log/cache/temp roots, and a '
        'unique OPENPILOT_PREFIX. Native external mode records this profile '
        'but does not enforce an OS sandbox; no kernel isolation is claimed. '
        'The test process itself owns its isolated msgq prefix directory. No '
        'manager, CAN, sendcan, Panda, device, or firmware operation is invoked.'),
    )
    # Capture writes/fsyncs stdout.bin, stderr.bin and receipt.json before this
    # point, so assertions and timeout/launch failures cannot discard raw data.
    stdout = base64.b64decode(record['streams']['stdout']['base64'])
    stderr = base64.b64decode(record['streams']['stderr']['base64'])
    print('I3_CHILD_RECEIPT=' + json.dumps(record, ensure_ascii=True))
    print('I3_CHILD_CAPTURE=' + json.dumps({
        'execution_id': record['execution_id'],
        'actual_exit_code': record['actual_exit_code'],
        'timeout': record['timeout'],
        'status': record['status'],
        'output_paths': record['output_paths'],
        'stdout_bytes': record['streams']['stdout']['bytes'],
        'stdout_sha256': record['streams']['stdout']['sha256'],
        'stderr_bytes': record['streams']['stderr']['bytes'],
        'stderr_sha256': record['streams']['stderr']['sha256'],
        'isolation': record['isolation'],
    }, ensure_ascii=True))
    print('I3_CHILD_STDOUT_B64=' + base64.b64encode(stdout).decode('ascii'))
    print('I3_CHILD_STDERR_B64=' + base64.b64encode(stderr).decode('ascii'))
    self.assertEqual(record['status'], 'passed',
      'child failed; durable capture receipt=%s' % record['output_paths'][2])
    lines = [line for line in stdout.decode('utf-8').splitlines() if line.strip()]
    if not lines:
      self.fail('child returned no JSON result; raw stdout/stderr were captured')
    return json.loads(lines[-1])


class LongControlRealConstructorTests(OwnedNativeTestCase):
  def test_real_pid_off_stop_start_soft_hold_pedals_and_clip(self):
    from common.params import Params
    from cereal import car, log
    from opendbc.car.neta.interface import CarInterface
    from opendbc.car.neta.values import CAR
    from openpilot.selfdrive.controls.lib.longcontrol import LongControl, LongCtrlState

    if Path('/data/data/neta_radar.txt').exists():
      self.fail('offline profile has a device radar flag path; refuse the fixed-path read')
    cp = CarInterface.get_non_essential_params(CAR.NETA_L_ARS513.value)
    self.assertTrue(cp.openpilotLongitudinalControl)
    self.assertEqual([int(s.safetyParam) for s in cp.safetyConfigs], [1, 1])
    params = Params(str(self.owned_root / 'params-native'))
    lo = LongControl(cp, params=params)
    self.assertFalse(lo.command_shaper.enabled)

    cs = car.CarState.new_message()
    cs.vEgo = 0.3
    cs.aEgo = 0.0
    cs.canValid = True
    cs.canTimeout = False
    cs.brakePressed = False
    cs.gasPressed = False
    cs.softHoldActive = 0
    cs.cruiseState.standstill = False
    radar = log.RadarState.new_message()
    radar.leadOne.status = False
    plan = log.LongitudinalPlan.new_message()
    plan.aTarget = 0.2
    plan.vTargetNow = 2.0
    plan.jTargetNow = 0.0
    plan.shouldStop = False

    accel, _, _ = lo.update(False, cs, plan, [-1.0, 0.5], 0.0, radar)
    self.assertEqual(accel, 0.0)
    accel, _, _ = lo.update(True, cs, plan, [-1.0, 0.5], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.starting)
    self.assertLessEqual(accel, 0.5)

    cs.vEgo = 1.0
    accel, _, _ = lo.update(True, cs, plan, [-1.0, 0.5], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.pid)
    self.assertGreaterEqual(accel, -1.0)
    self.assertLessEqual(accel, 0.5)

    plan.shouldStop = True
    accel, _, _ = lo.update(True, cs, plan, [-1.0, 0.5], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.stopping)
    self.assertLessEqual(accel, 0.5)

    plan.shouldStop = False
    cs.softHoldActive = 2
    accel, _, _ = lo.update(True, cs, plan, [-1.0, 0.5], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.stopping)
    self.assertAlmostEqual(accel, cp.stopAccel)

    cs.softHoldActive = 0
    cs.gasPressed = False
    cs.brakePressed = True
    accel, _, _ = lo.update(True, cs, plan, [-0.8, 0.4], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.stopping)
    self.assertGreaterEqual(accel, -0.8)
    self.assertLessEqual(accel, 0.4)

    cs.brakePressed = False
    accel, _, _ = lo.update(True, cs, plan, [-0.8, 0.4], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.starting,
                     'release after stop must re-enter the real starting state')

    cs.gasPressed = True
    for _ in range(100):
      accel, _, _ = lo.update(True, cs, plan, [-0.8, 0.4], 0.0, radar)
      self.assertGreaterEqual(accel, -0.8)
      self.assertLessEqual(accel, 0.4)
      self.assertEqual(lo.last_output_accel, accel)
    self.assertFalse(lo.command_shaper.enabled)
    accel, _, _ = lo.update(False, cs, plan, [-0.8, 0.4], 0.0, radar)
    self.assertEqual(lo.long_control_state, LongCtrlState.off)
    self.assertEqual(accel, 0.0)


class PlannerPublishNativeTests(OwnedNativeTestCase):
  def test_real_planner_publish_cereal_roundtrip_delay_and_unknown(self):
    expected = _expected_adapter()
    result = self._run_owned_child('--planner-publish-child')
    self.assertEqual(result['adapter'], expected)
    self.assertAlmostEqual(result['ordinary']['delay'], 0.05, delta=0.02)
    self.assertEqual(result['ordinary']['modelMonoTime'], result['ordinary']['source_ns'])
    self.assertTrue(result['ordinary']['valid'])
    for case in ('zero', 'missing', 'future'):
      self.assertEqual(result[case]['delay'], -1.0)
      self.assertTrue(result[case]['valid'])
    self.assertEqual(result['duplicate']['modelMonoTime'], result['ordinary']['modelMonoTime'])
    self.assertGreater(result['duplicate']['delay'], result['ordinary']['delay'])
    self.assertIsNone(result['dxs_negative_delay'])

  def test_real_longitudinal_planner_update_runs_mpc_on_full_model_and_radar_inputs(self):
    expected = _expected_adapter()
    result = self._run_owned_child('--planner-update-child')
    self.assertEqual(result['adapter'], expected)
    self.assertEqual(result['solve_returns'], [0])
    self.assertEqual(result['reset_count'], 0)
    self.assertEqual(result['trajectory_lengths'], [13, 13, 12, 17, 17, 17])
    self.assertEqual(result['model_points'], 33)
    self.assertEqual(result['radar_leads'], 1)
    self.assertTrue(result['mpc_constructed'])
    self.assertTrue(result['mpc_solution_finite'])
    self.assertTrue(result['plan_outputs_finite'])
    self.assertGreaterEqual(result['accel_low'], -4.0)
    self.assertLessEqual(result['accel_high'], 2.5)


class NetaYawParserNativeTests(OwnedNativeTestCase):
  def test_real_neta_carstate_and_canparser_preserve_raw_yaw_and_unknown_metadata(self):
    result = self._run_owned_child('--neta-yaw-child')
    self.assertAlmostEqual(result['decoded_yaw_raw'], 10.0, places=2)
    self.assertEqual(result['valid_bit'], 1)
    self.assertEqual(result['view']['raw_unit'], 'deg/s')
    self.assertAlmostEqual(result['view']['radians_per_second'], 0.1745329252, places=10)
    self.assertEqual(result['view']['validity'], 'unknown')
    self.assertEqual(result['view']['axis_status'], 'unknown')
    self.assertIsNone(result['view']['calibration_valid'])
    self.assertFalse(result['view']['fusion_eligible'])
    self.assertEqual(result['source_time_ns'], result['repeated_source_time_ns'],
                     'reading the parser cache cannot renew the accepted frame stamp')
    self.assertEqual(result['stale_view']['source_age_s'], 0.5)
    self.assertFalse(result['stale_view']['fusion_eligible'])


class NetaControlsConstructorTests(OwnedNativeTestCase):
  def test_real_neta_carinterface_and_controlsd_owned_construction(self):
    result = self._run_owned_child('--neta-controls-child')
    self.assertTrue(result['host_longitudinal'])
    self.assertEqual(result['safety_params'], [1, 1])
    self.assertEqual(result['candidate'], 'NETA_L_ARS513')
    self.assertEqual(result['thresholds']['legacy127']['version'], 1)
    self.assertEqual(result['thresholds']['legacy127']['narrow_ego'], 127)
    self.assertEqual(result['thresholds']['wide']['wide'], [18, 128, 140, 360])
    self.assertEqual(result['thresholds']['wide']['narrow'], [0, 0, 0, 0])
    self.assertEqual(result['thresholds']['zero']['version'], 1)
    self.assertEqual(result['thresholds']['zero']['wide'], [0, 0, 0, 0])
    self.assertEqual(result['thresholds']['invalid']['version'], 255)
    self.assertEqual(result['can_sends'], 0)


def _wait_for_subscriptions(pm, services):
  # Native msgq initializes publishers by resetting the reader registry.
  # Wait for the real subscribers to be registered before the first send.
  for service in services:
    if not pm.wait_for_readers_to_update(service, timeout=1):
      raise AssertionError(f'no synchronized subscriber for {service}')


def _planner_publish_child():
  from common.params import Params
  from cereal import car, log, messaging
  from opendbc.car.neta.interface import CarInterface
  from opendbc.car.neta.values import CAR
  from openpilot.selfdrive.carrot.carrot_functions import CarrotPlanner
  from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
  from openpilot.selfdrive.controls.lib.radar_speed_lib import RadarSpeed
  from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
  from openpilot.selfdrive.carrot.dxs import _valid_delay
  adapter = _check_adapter(NavigationParamsAdapter, LongitudinalPlanner)
  if Path('/data/data/neta_radar.txt').exists():
    raise RuntimeError('offline profile has a device radar flag path; refusing fixed-path read')
  candidate = CAR.NETA_L_ARS513.value
  cp = CarInterface.get_non_essential_params(candidate)
  if not cp.openpilotLongitudinalControl:
    raise AssertionError('NETA host longitudinal control must be enabled')
  if [int(s.safetyParam) for s in cp.safetyConfigs] != [1, 1]:
    raise AssertionError('NETA Panda safetyParam bit 0 must enable longitudinal control')
  params = Params(str(Path(os.environ['PARAMS_ROOT'])))
  params.put_int('MyDrivingMode', 3)  # DrivingMode.Normal in this child's own Params
  nav = NavigationParamsAdapter(nav_json_file=os.environ['OP_NAV_PARAMS_PATH'], system_params=params)
  planner = LongitudinalPlanner(cp, sys_params=params,
    navigation_params_adapter=nav, radar_speed=RadarSpeed())
  planner.mpc.solve_time = 0.001
  carrot = CarrotPlanner()
  services = ['carState', 'controlsState', 'selfdriveState', 'radarState', 'modelV2']
  input_pm = messaging.PubMaster(services)
  sm = messaging.SubMaster(services, poll='modelV2')
  _wait_for_subscriptions(input_pm, services)
  stamp = time.monotonic_ns() - 50_000_000
  for service in services:
    event = messaging.new_message(service)
    event.valid = True
    event.logMonoTime = stamp if service == 'modelV2' else time.monotonic_ns()
    if service == 'radarState':
      event.radarState.leadOne.status = False
    input_pm.send(service, event)
  for _ in range(3):
    sm.update(20)
  if not sm.all_checks(['carState', 'controlsState', 'selfdriveState']):
    raise AssertionError('actual SubMaster did not receive valid serialized input events')

  output_pm = messaging.PubMaster(['longitudinalPlan'])
  output_sm = messaging.SubMaster(['longitudinalPlan'], poll='longitudinalPlan')
  _wait_for_subscriptions(output_pm, ['longitudinalPlan'])
  def publish_at(source_ns, *, remove=False):
    if remove:
      sm.logMonoTime.pop('modelV2', None)
    else:
      sm.logMonoTime['modelV2'] = source_ns
    planner.publish(sm, output_pm, carrot)
    output_sm.update(50)
    if (not output_sm.seen['longitudinalPlan'] or not output_sm.updated['longitudinalPlan']
        or output_sm.recv_frame['longitudinalPlan'] != output_sm.frame):
      raise AssertionError('actual cereal SubMaster did not receive published plan')
    plan = output_sm['longitudinalPlan']
    return {'delay': float(plan.processingDelay), 'modelMonoTime': int(plan.modelMonoTime),
            'valid': bool(output_sm.valid['longitudinalPlan']), 'source_ns': source_ns or 0}

  ordinary_source = time.monotonic_ns() - 50_000_000
  ordinary = publish_at(ordinary_source)
  zero = publish_at(0)
  missing = publish_at(None, remove=True)
  future = publish_at(time.monotonic_ns() + 1_000_000_000)
  duplicate = publish_at(ordinary_source)
  return {'candidate': candidate, 'adapter': adapter, 'ordinary': ordinary, 'zero': zero, 'missing': missing,
          'future': future, 'duplicate': duplicate, 'dxs_negative_delay': _valid_delay(-1.0),
          'host_longitudinal': bool(cp.openpilotLongitudinalControl)}


class _SolveTrace:
  """Forward all calls. A failed solve can otherwise be hidden by reset()."""
  def __init__(self, solver):
    self.native = solver
    self.returns = []
    self.resets = 0

  def __getattr__(self, name):
    return getattr(self.native, name)

  def solve(self, *args, **kwargs):
    status = self.native.solve(*args, **kwargs)
    self.returns.append(status)
    return status

  def reset(self, *args, **kwargs):
    self.resets += 1
    return self.native.reset(*args, **kwargs)


def _planner_update_child():
  from cereal import car, log, messaging
  from common.params import Params
  from opendbc.car.neta.interface import CarInterface
  from opendbc.car.neta.values import CAR
  from openpilot.selfdrive.carrot.carrot_functions import CarrotPlanner
  from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
  from openpilot.selfdrive.controls.lib.radar_speed_lib import RadarSpeed
  from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
  from openpilot.selfdrive.modeld.constants import ModelConstants
  from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import AcadosOcpSolverCython, N
  from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
  import numpy as np

  adapter = _check_adapter(NavigationParamsAdapter, LongitudinalPlanner)
  if Path('/data/data/neta_radar.txt').exists():
    raise RuntimeError('offline profile has a device radar flag path; refusing fixed-path read')
  candidate = CAR.NETA_L_ARS513.value
  cp = CarInterface.get_non_essential_params(candidate)
  if not cp.openpilotLongitudinalControl:
    raise AssertionError('NETA host longitudinal control must be enabled')
  if [int(s.safetyParam) for s in cp.safetyConfigs] != [1, 1]:
    raise AssertionError('NETA Panda safetyParam bit 0 must enable longitudinal control')
  params = Params(str(Path(os.environ['PARAMS_ROOT'])))
  params.put_int('MyDrivingMode', 3)
  Path(os.environ['OP_NAV_PARAMS_PATH']).write_text(
    json.dumps({'DynamicExperimentalSpeed': 0, 'DynamicExperimentalLatA': 0}),
    encoding='utf-8')
  nav = NavigationParamsAdapter(nav_json_file=os.environ['OP_NAV_PARAMS_PATH'], system_params=params)
  planner = LongitudinalPlanner(cp, sys_params=params,
    navigation_params_adapter=nav, radar_speed=RadarSpeed())
  carrot = CarrotPlanner()

  services = ['carState', 'controlsState', 'selfdriveState', 'radarState', 'modelV2',
              'liveParameters', 'carControl', 'carrotMan']
  input_pm = messaging.PubMaster(services)
  sm = messaging.SubMaster(services, poll='modelV2')
  _wait_for_subscriptions(input_pm, services)
  now_ns = time.monotonic_ns()
  for service in services:
    event = messaging.new_message(service)
    event.valid = True
    event.logMonoTime = now_ns
    if service == 'carState':
      event.carState.vEgo = 10.0
      event.carState.vEgoCluster = 10.0
      event.carState.vCruise = 60.0
      event.carState.vCluRatio = 1.0
      event.carState.aEgo = 0.0
      event.carState.softHoldActive = 0
      event.carState.canValid = True
      event.carState.canTimeout = False
    elif service == 'controlsState':
      event.controlsState.longControlState = car.CarControl.Actuators.LongControlState.off
      event.controlsState.forceDecel = False
    elif service == 'selfdriveState':
      event.selfdriveState.experimentalMode = False
      event.selfdriveState.enabled = False
      event.selfdriveState.personality = log.LongitudinalPersonality.standard
    elif service == 'radarState':
      event.radarState.leadOne.status = True
      event.radarState.leadOne.dRel = 55.0
      event.radarState.leadOne.vLead = 10.0
      event.radarState.leadOne.aLeadK = 0.0
      event.radarState.leadOne.aLeadTau = 1.5
      event.radarState.leadOne.jLead = 0.0
      event.radarState.leadTwo.status = False
    elif service == 'modelV2':
      n = ModelConstants.IDX_N
      model = event.modelV2
      model.position.x = [200.0 + 5.0 * i for i in range(n)]
      model.position.y = [0.0] * n
      model.velocity.x = [10.0] * n
      model.acceleration.x = [0.0] * n
      model.orientationRate.z = [0.0] * n
      model.action.desiredAcceleration = 0.0
      model.action.desiredVelocity = 10.0
      model.action.shouldStop = False
    elif service == 'liveParameters':
      event.liveParameters.angleOffsetDeg = 0.0
    elif service == 'carControl':
      event.carControl.orientationNED = [0.0, 0.0, 0.0]
    elif service == 'carrotMan':
      event.carrotMan.trafficState = 0
      event.carrotMan.atcType = ''
      event.carrotMan.activeCarrot = 0
      event.carrotMan.xDistToTurn = 0
      event.carrotMan.desiredSpeed = 60
    input_pm.send(service, event)
  for _ in range(3):
    sm.update(20)
    if all(sm.seen[s] and sm.updated[s] and sm.recv_frame[s] == sm.frame for s in services):
      break
  if not all(sm.seen[service] for service in services):
    raise AssertionError('actual SubMaster did not receive all normal-planner inputs')
  received = {s: [sm.valid[s], sm.logMonoTime[s], sm.updated[s], sm.recv_frame[s]] for s in services}
  if len(received) != 8 or now_ns <= 0 or any(row != [True, now_ns, True, sm.frame] for row in received.values()):
    raise AssertionError(('missing, invalid or mixed-frame planner input', sm.frame, received))
  if (sm['carrotMan'].xDistToTurn, sm['carrotMan'].desiredSpeed) != (0, 60):
    raise AssertionError('CarrotMan Int32 sample did not round-trip')

  mpc = planner.mpc
  original = mpc.solver
  if not isinstance(original, AcadosOcpSolverCython):
    raise AssertionError(type(original))
  trace = _SolveTrace(original)
  mpc.solver = trace
  try:
    planner.update(sm, carrot)
    if (planner.mpc is not mpc or mpc.solver is not trace or trace.returns != [0]
        or type(trace.returns[0]) is not int or trace.resets or mpc.solution_status != 0):
      raise AssertionError(('expected one successful native solve without reset', trace.returns, trace.resets))
  finally:
    mpc.solver = original
    print('MPC_TRACE', repr(trace.returns), 'resets', trace.resets, file=sys.stderr, flush=True)

  arrays = [mpc.v_solution, mpc.a_solution, mpc.j_solution,
            planner.v_desired_trajectory, planner.a_desired_trajectory, planner.j_desired_trajectory]
  lengths = [len(a) for a in arrays]
  if (lengths != [N+1, N+1, N, CONTROL_N, CONTROL_N, CONTROL_N]
      or not all(a.ndim == 1 and np.isfinite(a).all() for a in arrays)):
    raise AssertionError(('invalid MPC or plan trajectory', lengths))

  finite = lambda values: all(np.isfinite(float(value)) for value in values)
  return {
    'adapter': adapter, 'received': received, 'input_frame': sm.frame,
    'solve_returns': trace.returns, 'reset_count': trace.resets, 'trajectory_lengths': lengths,
    'model_points': len(sm['modelV2'].position.x),
    'radar_leads': int(sm['radarState'].leadOne.status) + int(sm['radarState'].leadTwo.status),
    'mpc_constructed': planner.mpc.solver is not None,
    'mpc_solution_finite': finite(planner.mpc.v_solution) and finite(planner.mpc.a_solution),
    'plan_outputs_finite': finite((planner.output_a_target, planner.output_v_target_now,
                                   planner.output_j_target_now)),
    'accel_low': float(np.min(planner.a_desired_trajectory)),
    'accel_high': float(np.max(planner.a_desired_trajectory)),
  }


def _neta_yaw_child():
  from opendbc.can.packer import CANPacker
  from opendbc.car import Bus
  from opendbc.car.neta.carstate import CarState
  from opendbc.car.neta.interface import CarInterface
  from opendbc.car.neta.values import CAR, DBC
  from openpilot.selfdrive.experience.motion.vehicle_observations import yaw_rate_diagnostic

  if Path('/data/data/neta_radar.txt').exists():
    raise RuntimeError('offline profile has a device radar flag path; refusing fixed-path read')
  candidate = CAR.NETA_L_ARS513.value
  cp = CarInterface.get_non_essential_params(candidate)
  values_module = sys.modules['opendbc.car.neta.values']
  owned_redpanda = Path(os.environ['PARAMS_ROOT']).parent / 'redpanda.txt'
  owned_redpanda.write_text('', encoding='utf-8')
  values_module.REDPANDA_FILE = str(owned_redpanda)
  car_state = CarState(cp)
  parsers = CarState.get_can_parsers(cp)
  pt_parser, cam_parser = parsers[Bus.pt], parsers[Bus.cam]

  packer = CANPacker(DBC[cp.carFingerprint][Bus.pt])
  address, data, bus = packer.make_can_msg('ACU_Fr02_0C4', pt_parser.bus,
    {'ACU2_VehicleDynYawRateV': 1, 'ACU2_VehicleDynYawRate': 10.0})
  source_time = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  updated = pt_parser.update([(source_time, [(address, data, bus)])])
  if address not in updated or pt_parser.accepted_raw_frames.get(address) != data:
    raise AssertionError(f'ACU synthetic input rejected: addr={address:#x}, bus={bus}, bytes={len(data)}')
  decoded = car_state.update_neta_s(pt_parser, cam_parser)
  accepted_times, _frames = __import__('opendbc.car.neta.control_guard',
    fromlist=['parser_metadata']).parser_metadata(pt_parser, cam_parser)
  accepted_source = accepted_times[(0, address)]
  repeated = car_state.update_neta_s(pt_parser, cam_parser)
  repeated_times, _frames = __import__('opendbc.car.neta.control_guard',
    fromlist=['parser_metadata']).parser_metadata(pt_parser, cam_parser)
  repeated_source = repeated_times[(0, address)]
  valid_bit = int(pt_parser.vl['ACU_Fr02_0C4']['ACU2_VehicleDynYawRateV'])

  common = dict(raw_unit='deg/s', dbc_valid_bit=valid_bit,
                validity_polarity_known=False, axis_known=False,
                calibration_valid=None, source_time_ns=accepted_source,
                source_epoch_id='owned-diagnostic-epoch',
                current_epoch_id='owned-diagnostic-epoch')
  fresh_view = yaw_rate_diagnostic(float(decoded.yawRate),
    now_boottime_ns=accepted_source + 100_000_000, **common).as_dict()
  stale_view = yaw_rate_diagnostic(float(repeated.yawRate),
    now_boottime_ns=accepted_source + 500_000_000, **common).as_dict()
  return {'decoded_yaw_raw': float(decoded.yawRate), 'valid_bit': valid_bit,
          'source_time_ns': accepted_source, 'repeated_source_time_ns': repeated_source,
          'view': fresh_view, 'stale_view': stale_view}


def _neta_controls_child():
  from common.params import Params
  from cereal import car
  from opendbc.car.neta.interface import CarInterface
  from opendbc.car.neta.values import CAR
  from openpilot.selfdrive.controls.controlsd import Controls
  if Path('/data/data/neta_radar.txt').exists():
    raise RuntimeError('offline profile has a device radar flag path; refusing fixed-path read')
  candidate = CAR.NETA_L_ARS513.value
  cp = CarInterface.get_non_essential_params(candidate)
  if not cp.openpilotLongitudinalControl:
    raise AssertionError('NETA host longitudinal control must be enabled')
  if [int(s.safetyParam) for s in cp.safetyConfigs] != [1, 1]:
    raise AssertionError('NETA Panda safetyParam bit 0 must enable longitudinal control')
  params = Params(str(Path(os.environ['PARAMS_ROOT'])))
  params.put('CarParams', cp.to_bytes())
  # Controls is constructed with real CP/CI/NETA CarState and CarController; no
  # update/main/sendcan is invoked. The enclosing short-lived child owns its writer thread.
  controls = Controls()
  if controls.CI.CP.carFingerprint != candidate:
    raise AssertionError('Controls did not use the serialized real NETA enum CP')
  if not controls.CP.openpilotLongitudinalControl:
    raise AssertionError('Controls lost the NETA host-longitudinal enable')
  safety_params = [int(s.safetyParam) for s in controls.CP.safetyConfigs]
  if safety_params != [1, 1]:
    raise AssertionError('Controls lost the NETA Panda longitudinal-enable safetyParam')

  def hud_for(ego, lead, angle, distance=18):
    params.put_int('StockLongitudinalSwitchMaxLeadDistanceM', distance)
    params.put_int('StockLongitudinalSwitchMaxEgoSpeedKph', ego)
    params.put_int('StockLongitudinalSwitchMaxLeadSpeedKph', lead)
    params.put_int('StockLongitudinalSwitchMaxSteeringAngleDeg', angle)
    cc = car.CarControl.new_message()
    controls._update_stock_longitudinal_thresholds(cc.hudControl)
    wire = cc.to_bytes()
    with car.CarControl.from_bytes(wire) as decoded:
      h = decoded.hudControl
      return {'version': int(h.stockLongitudinalThresholdsVersion),
              'narrow_ego': int(h.stockLongitudinalMaxEgoSpeed),
              'wide': [int(h.stockLongitudinalMaxLeadDistanceWide),
                       int(h.stockLongitudinalMaxEgoSpeedWide),
                       int(h.stockLongitudinalMaxLeadSpeedWide),
                       int(h.stockLongitudinalMaxSteeringAngleWide)],
              'narrow': [int(h.stockLongitudinalMaxLeadDistance),
                         int(h.stockLongitudinalMaxEgoSpeed),
                         int(h.stockLongitudinalMaxLeadSpeed),
                         int(h.stockLongitudinalMaxSteeringAngle)]}
  return {'candidate': candidate, 'host_longitudinal': bool(controls.CP.openpilotLongitudinalControl),
           'safety_params': safety_params,
           'thresholds': {'zero': hud_for(0, 0, 0, distance=0),
                          'legacy127': hud_for(127, 127, 127),
                         'wide': hud_for(128, 140, 360),
                         'invalid': hud_for(-1, 140, 360)},
          'can_sends': 0}


if __name__ == '__main__':
  _require_isolated_tree()

if __name__ == '__main__' and len(sys.argv) > 1:
  child_targets = {
    '--planner-publish-child': _planner_publish_child,
    '--planner-update-child': _planner_update_child,
    '--neta-controls-child': _neta_controls_child,
    '--neta-yaw-child': _neta_yaw_child,
  }
  if sys.argv[1] in child_targets:
    prefix = os.environ.get('OPENPILOT_PREFIX', '')
    if not prefix.startswith('verify_'):
      raise RuntimeError('native child requires the I5-owned unique OPENPILOT_PREFIX')
    ipc_root = Path('/dev/shm') / prefix
    ipc_root.mkdir(parents=False, exist_ok=False)
    try:
      result = child_targets[sys.argv[1]]()
      print(json.dumps(result, allow_nan=False))
    finally:
      ipc = ipc_root.resolve()
      if ipc.parent == Path('/dev/shm').resolve() and ipc.name == prefix and ipc.is_dir():
        shutil.rmtree(ipc)
    raise SystemExit(0)
if __name__ == '__main__':
  unittest.main(verbosity=2)
