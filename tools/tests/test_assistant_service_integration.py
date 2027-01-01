"""Whole assistant constructors and loops with only native/I/O leaves replaced.

Default host mode injects native Params/schema/bus/hardware leaves before normal
imports. --native keeps the real imports and cereal serialization; it is a
separate Linux V1 obligation, and fails visibly when native dependencies lack.
All listeners use owned 127.0.0.1 ephemeral endpoints, never production ports.
"""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import importlib
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
NATIVE = '--native' in sys.argv
if NATIVE:
  sys.argv.remove('--native')


class MemoryParams:
  """An explicit memory backend; no real Params directory is touched."""
  def __init__(self, *args, **kwargs):
    self.values = {'AutoCurveSpeedLowerLimit': b'30', 'IsMetric': b'1', 'Version':'owned-fixture'}
    self.writes = []

  def get(self, key, encoding=None, *args, **kwargs):
    value = self.values.get(key, b'0')
    if encoding and isinstance(value, bytes):
      return value.decode(encoding)
    return value

  def get_int(self, key, *args):
    return int(self.get(key))

  def get_float(self, key, *args):
    return float(self.get(key))

  def get_bool(self, key, *args):
    return self.get(key) in (b'1', '1', True)

  def put(self, key, value):
    self.values[key] = value
    self.writes.append((key, value))

  put_int = put_float = put_bool = put_nonblocking = put_int_nonblocking = put_bool_nonblocking = put


class UnknownParams:
  def get(self, *args, **kwargs):
    raise KeyError('unregistered native key')
  get_bool = get_int = get_float = get


def _module(name, **values):
  result = ModuleType(name)
  result.__dict__.update(values)
  return result


@contextmanager
def native_leaves():
  """Replace only absent native/OS leaves, never assistant subjects or methods."""
  if NATIVE:
    yield
    return
  class CarParams:
    LateralTorqueTuning = SafetyModel = SafetyConfig = object
  class CarState:
    ButtonEvent = NS(Type=object)
  schema = NS(CarParams=CarParams, CarState=CarState, CarControl=object, RadarData=object)
  cereal = _module('cereal', car=schema, log=NS(DeviceState=NS(NetworkType=NS()),
    ManagerState=NS(ProcessState=NS(new_message=lambda: NS()))))
  cereal.__path__ = [str(ROOT/'cereal')]
  messaging = _module('cereal.messaging', SubMaster=lambda *_a, **_k: None,
    PubMaster=lambda *_a, **_k: None, new_message=lambda *_a, **_k: None, reset_context=lambda: None)
  cereal.messaging = messaging
  log_sink = NS(**{name: (lambda *_a, **_k: None) for name in
    ('info', 'error', 'warning', 'exception', 'bind')})
  leaves = {
    'cereal': cereal, 'cereal.messaging': messaging,
    'capnp': _module('capnp', lib=NS(capnp=NS(_StructModule=object))),
    'openpilot.common.params': _module('openpilot.common.params', Params=MemoryParams, UnknownKeyName=KeyError),
    'common.params': _module('common.params', Params=MemoryParams, UnknownKeyName=KeyError),
    'openpilot.system.hardware': _module('openpilot.system.hardware', PC=True, TICI=False),
    'openpilot.system.hardware.hw': _module('openpilot.system.hardware.hw', Paths=NS(shm_path=lambda: tempfile.gettempdir())),
    'openpilot.system.sentry': _module('openpilot.system.sentry', set_tag=lambda *_: None, capture_exception=lambda: None),
    'openpilot.common.swaglog': _module('openpilot.common.swaglog', cloudlog=log_sink),
    'setproctitle': _module('setproctitle', setproctitle=lambda *_: None, getproctitle=lambda: 'assistant-test'),
    # The retired command listener is explicitly disabled in these fixtures.
    'zmq': _module('zmq'),
  }
  if os.name == 'nt':
    leaves['fcntl'] = _module('fcntl', ioctl=lambda *_: (_ for _ in ()).throw(OSError('no interface probe')))
  with patch.dict(sys.modules, leaves):
    yield


def load_subjects():
  # All of these are normal, complete imports, not extracted bodies or __new__.
  return NS(
    amap=importlib.import_module('openpilot.selfdrive.carrot.amap_navi'),
    man=importlib.import_module('openpilot.selfdrive.carrot.carrot_man'),
    serv=importlib.import_module('openpilot.selfdrive.carrot.carrot_serv'),
    bridge=importlib.import_module('openpilot.selfdrive.carrot.nav_route_bridge'),
    goal=importlib.import_module('openpilot.selfdrive.carrot.goal_bridge'),
    cfif=importlib.import_module('openpilot.selfdrive.carrot.cfif'),
    speed=importlib.import_module('openpilot.selfdrive.carrot.carrot_speed'))


class Bus:
  def __init__(self):
    self.messages = []
    self.masters = []
    self.lock = threading.Lock()
    self.native_new = None
    if NATIVE:
      import cereal.messaging as messaging
      self.native_new = messaging.new_message

  def sub(self, topics, **kwargs):
    bus = self
    class SM:
      def __init__(self):
        self.alive = defaultdict(lambda: False)
        self.valid = defaultdict(lambda: False)
        self.updated = defaultdict(lambda: False)
        self.logMonoTime = defaultdict(int)
        self.values = defaultdict(lambda: NS())
        self.values['modelV2'] = NS(meta=NS(modelTurnSpeed=250, laneChangeState=0, desireState=[],
          atcBsd=0, laneWidthLeft=3.5, laneWidthRight=3.5),
          orientationRate=NS(z=[]), position=NS(x=[], y=[]), velocity=NS(x=[]))
        self.values['radarState'] = NS(leadOne=NS(status=False))
        self.values['carState'] = NS(vEgo=0, aEgo=0, vEgoCluster=0, vCruise=0,
          brakePressed=False, gasPressed=False, steeringPressed=False, steeringTorque=0,
          leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False,
          speedLimit=0, speedLimitDistance=0, standstill=True)
        self.values['carControl'] = NS(longActive=False, orientationNED=[0, 0, 0])
        self.values['gpsLocation'] = self.values['gpsLocationExternal'] = NS(hasFix=False)
        self.values['carrotMan'] = NS(atcType='none', nRoadLimitSpeed=30)
        if NATIVE:
          # Same current schema defaults as a real SubMaster, no subject shim.
          for topic in topics:
            self.values[topic] = getattr(bus.native_new(topic), topic)
      def update(self, *_):
        return None
      def __getitem__(self, topic):
        return self.values[topic]
    sm = SM()
    self.masters.append(sm)
    return sm

  def pub(self, topics):
    bus = self
    class PM:
      def send(self, topic, message):
        if NATIVE:
          # Exercise actual current schema serialize/decode at the bus leaf.
          from cereal import log
          with log.Event.from_bytes(message.to_bytes()) as decoded:
            assert decoded.which() == topic
        with bus.lock:
          bus.messages.append((topic, message))
          for sm in bus.masters:
            sm.values[topic] = getattr(message, topic)
            sm.alive[topic] = sm.valid[topic] = bool(message.valid)
            sm.logMonoTime[topic] = time.monotonic_ns()
    return PM()

  def new(self, topic, **kwargs):
    if NATIVE:
      return self.native_new(topic, **kwargs)
    return NS(valid=kwargs.get('valid', False), **{topic: NS()})


def wait_for(predicate, timeout=3):
  until = time.monotonic() + timeout
  while time.monotonic() < until:
    if predicate():
      return True
    threading.Event().wait(.01)
  return bool(predicate())


class LoopbackSockets:
  """Native socket leaf rejects every undeclared fixed service endpoint."""
  def __init__(self, allowed=()):
    self.allowed = set(allowed)
    self.bound = []

  def __call__(self, *args, **kwargs):
    owner = self
    sock = socket.socket(*args, **kwargs)
    class Handle:
      def __enter__(self):
        return self
      def __exit__(self, *_):
        self.close()
      def __getattr__(self, key):
        return getattr(sock, key)
      def bind(self, address):
        if address[0] != '127.0.0.1' or address[1] and address not in owner.allowed:
          raise AssertionError('non-owned listener: ' + str(address))
        sock.bind(address)
        owner.bound.append(sock.getsockname())
      def sendto(self, data, address):
        if address[0] != '127.0.0.1' or address[1] in (4211, 7706, 8889, 7705, 4210, 4212, 4213):
          raise AssertionError('non-owned datagram target: ' + str(address))
        return sock.sendto(data, address)
    return Handle()


class ConfigurationTests(unittest.TestCase):
  @unittest.skipUnless(NATIVE, "requires native Params and the registered navigation keys")
  def test_registered_navigation_values_do_not_replace_json_fallback(self):
    from common.params import Params
    from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
    from openpilot.selfdrive.experience.config import FeatureParams
    with tempfile.TemporaryDirectory() as tmp:
      base = Path(tmp)
      native = Params(str(base))
      nav = base / 'nav.json'
      nav.write_text('{"DynamicExperimentalSpeed":37,"DynamicExperimentalLatA":8,"DisableBlindSpot":1}', encoding='ascii')
      key = 'DynamicExperimentalSpeed'
      native.put_int(key, -5)
      params = FeatureParams(backend=NavigationParamsAdapter(nav, native, directories=[], read_only=True))
      self.assertEqual(params.get_int(key, -12), -5)
      native.put_int(key, 0)
      self.assertEqual(params.get_int(key, -12), 0)
      for invalid in (b'', b'bad', b'2.5'):
        Path(native.get_param_path(key)).write_bytes(invalid)
        self.assertEqual(params.get_int(key, -12), -12)
      native.remove(key)
      self.assertEqual(params.get_int(key, -12), 37)
      native.put_int('DynamicExperimentalLatA', 0)
      self.assertEqual(params.get_float('DynamicExperimentalLatA', -1.0), 0.0)
      Path(native.get_param_path('DynamicExperimentalLatA')).write_bytes(b'NaN')
      self.assertEqual(params.get_float('DynamicExperimentalLatA', -1.0), -1.0)
      native.put_bool('DisableBlindSpot', False)
      self.assertFalse(params.get_bool('DisableBlindSpot', True))
      Path(native.get_param_path('DisableBlindSpot')).write_bytes(b'bad')
      self.assertTrue(params.get_bool('DisableBlindSpot', True))

  def test_same_owned_public_cfif_and_actual_amap_consumer_and_readonly(self):
    from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
    from openpilot.selfdrive.experience.config import FeatureParams
    with tempfile.TemporaryDirectory() as tmp:
      base = Path(tmp)
      params = base/'params'; params.mkdir()
      nav = base/'nav.json'; nav.write_text('{"LidarBsdDelayTime":10}', encoding='utf-8')
      key = params/'LidarBsdDelayTime'; key.write_text('42', encoding='ascii')
      adapter = NavigationParamsAdapter(nav, UnknownParams(), directories=[params], read_only=True)
      with patch.object(SUBJECTS.cfif, 'PARAM_DIR', str(params)):
        public = FeatureParams(directories=[params]).get_int('LidarBsdDelayTime')
        page = SUBJECTS.cfif.read_param('LidarBsdDelayTime')
        rt = self.runtime(adapter)
        amap = SUBJECTS.amap.AmapNaviServ(runtime=rt, autostart=False)
        amap.update_param()
      self.assertEqual((public, page, amap.lidarBsdDelayTime), (42, '42', 4.2))
      original = nav.read_bytes()
      for raw in ('', 'invalid'):
        key.write_text(raw, encoding='ascii')
        self.assertEqual(adapter.get_int('LidarBsdDelayTime', -9), -9)
        self.assertEqual(adapter.last_read['source_key'], 'LidarBsdDelayTime')
      for raw in ('NaN', 'Infinity'):
        key.write_text(raw, encoding='ascii')
        self.assertEqual(adapter.get_float('LidarBsdDelayTime', -9), -9)
      key.unlink()
      self.assertEqual(adapter.get_int('LidarBsdDelayTime'), 10)
      missing = base/'absent.json'
      isolated = NavigationParamsAdapter(missing, UnknownParams(), directories=[], env={}, read_only=True)
      self.assertFalse(missing.exists())
      self.assertIsNot(adapter, isolated)
      self.assertEqual(nav.read_bytes(), original)
      with self.assertRaises(PermissionError):
        adapter.put_int('LidarBsdDelayTime', 1)
      registered = MemoryParams(); registered.values['LidarBsdDelayTime'] = b'0'
      old_two_positionals = NavigationParamsAdapter(nav, registered)
      self.assertEqual(old_two_positionals.get_int('LidarBsdDelayTime', 7), 0)
      damaged = base/'damaged.json'; damaged.write_bytes(b'{broken')
      before_damaged = (damaged.stat().st_mtime_ns, damaged.read_bytes())
      readonly = NavigationParamsAdapter(damaged, UnknownParams(), directories=[], read_only=True)
      self.assertEqual(readonly.get_int('LidarBsdDelayTime'), 10)
      self.assertEqual(before_damaged, (damaged.stat().st_mtime_ns, damaged.read_bytes()))
      # An injected environment creates its own instance and selects the same
      # public directory, even while another adapter is already initialized.
      key.write_text('42', encoding='ascii')
      from_env = NavigationParamsAdapter(nav, UnknownParams(), env={'OP_PARAM_DIR':str(params)}, read_only=True)
      self.assertIsNot(from_env, adapter)
      self.assertEqual(from_env.get_int('LidarBsdDelayTime'), 42)

  @staticmethod
  def runtime(adapter):
    from openpilot.selfdrive.experience.assistant.runtime import RuntimeBindings
    bus = Bus()
    return RuntimeBindings(navigation_params=adapter, sub_master_factory=bus.sub, pub_master_factory=bus.pub,
      new_message=bus.new, broadcast_ip='127.0.0.1', local_ip='127.0.0.1')

  def test_public_present_empty_invalid_blocks_json(self):
    from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
    public = 'NetaCruiseTargetKph'
    with tempfile.TemporaryDirectory() as tmp:
      base = Path(tmp)
      nav = base/'nav.json'; nav.write_text(json.dumps({public: 10}), encoding='utf-8')
      adapter = NavigationParamsAdapter(nav, UnknownParams(), directories=[base], read_only=True)
      self.assertEqual(adapter.get_int(public), 10)
      self.assertIsNone(adapter.last_read['source_key'])
      for raw in ('', 'bad', '0'):
        (base/public).write_text(raw, encoding='ascii')
        self.assertEqual(adapter.get_int(public, -1), 0 if raw == '0' else -1)
        self.assertEqual(adapter.last_read['source_key'], public)

  def test_runtime_and_data_only_construction_have_zero_io(self):
    from openpilot.selfdrive.experience.assistant.runtime import RuntimeBindings
    calls = []
    def forbidden(*args, **kwargs):
      calls.append(args)
      raise AssertionError('data-only construction attempted I/O')
    rt = RuntimeBindings(params_factory=forbidden, sub_master_factory=forbidden,
      pub_master_factory=forbidden, socket_factory=forbidden)
    with patch.object(SUBJECTS.amap, 'NavigationParamsAdapter', side_effect=forbidden), \
         patch('builtins.open', side_effect=forbidden):
      amap = SUBJECTS.amap.AmapNaviServ(False, runtime=rt)
    self.assertIsNone(amap.sm)
    self.assertIsNone(amap.pm)
    self.assertIsNone(amap.params)
    self.assertEqual(calls, [])
    self.assertEqual(amap._threads, [])


class ServiceTests(unittest.TestCase):
  def test_whole_chain_retry_route_heartbeat_cfif_and_stop_rebind(self):
    from openpilot.selfdrive.experience.assistant.runtime import RuntimeBindings
    from openpilot.selfdrive.experience.navigation_config import NavigationParamsAdapter
    from openpilot.selfdrive.experience.config import FeatureParams
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
      base = Path(tmp)
      block = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
      block.bind(('127.0.0.1', 0)); block.listen()
      route_address = block.getsockname()
      stack.callback(block.close)
      status_sink = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      status_sink.bind(('127.0.0.1', 0)); stack.callback(status_sink.close)
      native_params = MemoryParams()
      nav = NavigationParamsAdapter(base/'nav.json', UnknownParams(), directories=[], read_only=True)
      bus = Bus(); sockets = LoopbackSockets([route_address])
      thread_errors = []
      stack.enter_context(patch.object(threading, 'excepthook', lambda args: thread_errors.append(
        (args.thread.name, args.exc_type.__name__))))
      rt = RuntimeBindings(params_factory=lambda *_: native_params,
        navigation_params=FeatureParams(backend=nav), sub_master_factory=bus.sub,
        pub_master_factory=bus.pub, new_message=bus.new, socket_factory=sockets,
        heartbeat_endpoint=('127.0.0.1', 0), lane_endpoint=('127.0.0.1', 0),
        discovery_endpoint=('127.0.0.1', 0), command_endpoint=('127.0.0.1', 0),
        navigation_endpoint=('127.0.0.1', 0), route_endpoint=route_address,
        broadcast_ip='127.0.0.1', local_ip='127.0.0.1', status_port=status_sink.getsockname()[1],
        lane_remote_port=status_sink.getsockname()[1], goal_path=str(base/'goal'),
        transport_path=str(base/'transport.json'), navigation_path=str(base/'navigation.json'),
        command_zmq_endpoint=None, enable_legacy_debug=False, save_toggles=False,
        bind_retry_initial=.02, bind_retry_max=.1, io_timeout=.05)
      # CarrotServ and CarrotSpeed stay real; only their Params factory is injected.
      stack.enter_context(patch.object(SUBJECTS.serv, 'Params', lambda *_: native_params))
      stack.enter_context(patch.object(SUBJECTS.speed, 'Params', lambda *_: native_params))
      stack.enter_context(patch.object(SUBJECTS.serv.messaging, 'new_message', bus.new))
      stack.enter_context(patch.object(SUBJECTS.amap.cmd_audit, 'record_packet', lambda *_: None))
      # Static light-prior IPC paths are existing file-provider leaves.
      stack.enter_context(patch.object(SUBJECTS.bridge, 'TL_AHEAD_FILE', str(base/'ahead.json')))
      stack.enter_context(patch.object(SUBJECTS.bridge, 'TL_LIGHTS_FILE', str(base/'lights.json')))
      man = SUBJECTS.man.CarrotMan(runtime=rt)
      stack.callback(man.stop)
      self.assertTrue(wait_for(lambda: man.route_bind_attempts >= 2))
      self.assertIsNotNone(man.route_error)
      self.assertFalse(man.route_ready.is_set())
      block.close()
      self.assertTrue(man.route_ready.wait(3))
      self.assertTrue(man.navigation_ready.wait(3))
      self.assertTrue(wait_for(lambda: 'udp_recv' in man.amap_navi.bound_endpoints))
      peer = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
      peer.bind(('127.0.0.1', 0)); stack.callback(peer.close)
      heartbeat = {'resp':'heartbeat','device':'overtake','ip':'127.0.0.1','port':status_sink.getsockname()[1]}
      peer.sendto(json.dumps(heartbeat).encode(), man.amap_navi.bound_endpoints['udp_recv'])
      self.assertTrue(wait_for(lambda: bool(man.amap_navi.clients)))
      tbt = {'source':'synthetic','carrotIndex':1,'nRoadLimitSpeed':60,'nTBTDist':200,
        'nTBTTurnType':12,'vpPosPointLat':31.2,'vpPosPointLon':121.4,
        'goalPosX':121.403,'goalPosY':31.203}
      peer.sendto(json.dumps(tbt).encode(), man.navigation_endpoint)
      self.assertTrue(wait_for(lambda: (base/'goal').exists()))
      self.assertEqual(man.carrot_serv.nTBTDist, 200)
      goal = SUBJECTS.bridge.read_goal(str(base/'goal'))
      self.assertEqual(goal, (31.203, 121.403))
      goal_before = ((base/'goal').stat().st_mtime_ns, (base/'goal').read_bytes(),
        man.carrot_serv._goal_publisher.last_source_mono)
      route_file = base/'route.json'
      route_file.write_text(json.dumps([[121.4+i*.0003,31.2+i*.0003] for i in range(11)]), encoding='utf-8')
      core = SUBJECTS.bridge.BridgeCore(provider='file', route_file=str(route_file), port=man.route_endpoint[1])
      outcome = core.step(time.monotonic(), 31.2, 121.4, goal)
      self.assertEqual(outcome['action'], 'push', outcome)
      self.assertTrue(wait_for(lambda: any(topic == 'navRoute' for topic, _ in bus.messages)))
      # The existing geometry consumer may clear its transient navi_points on
      # an unavailable geometry backend. The receiver's real bus publication is
      # the stable witness of BE decoding, independent of that consumer policy.
      received = next(message.navRoute.coordinates for topic,message in bus.messages if topic=='navRoute')
      received_route_points = len(received)
      self.assertGreaterEqual(received_route_points, 4)
      first = received[0]
      lon = first['longitude'] if isinstance(first, dict) else first.longitude
      lat = first['latitude'] if isinstance(first, dict) else first.latitude
      self.assertAlmostEqual(lon,121.4,places=4)
      self.assertAlmostEqual(lat,31.2,places=4)
      self.assertEqual(core.push_count, 1)
      self.assertTrue(wait_for(lambda: any(topic == 'carrotMan' for topic, _ in bus.messages)))
      self.assertTrue(wait_for(lambda: any(topic == 'amapNavi' for topic, _ in bus.messages)))
      self.assertEqual(man.worker_errors, {})
      self.assertEqual(man.amap_navi.worker_errors, {})
      # Source interruption: an ordinary heartbeat cannot renew TBT/goal source age.
      source_before = man.carrot_serv.last_update_gps_time_navi
      receipt_before = man._assistant_navigation_status.snapshot()['layers']['navigation']['last_received_mono_ns']
      phone_before = man.carrot_serv.last_update_gps_time_phone
      peer.sendto(json.dumps(heartbeat).encode(), man.amap_navi.bound_endpoints['udp_recv'])
      self.assertTrue(wait_for(lambda: man.amap_navi._assistant_transport_status.snapshot()['layers']['heartbeat']['accepted'] >= 2))
      self.assertEqual(source_before, man.carrot_serv.last_update_gps_time_navi)
      self.assertEqual(phone_before, man.carrot_serv.last_update_gps_time_phone)
      self.assertEqual(receipt_before, man._assistant_navigation_status.snapshot()['layers']['navigation']['last_received_mono_ns'])
      self.assertEqual(goal_before, ((base/'goal').stat().st_mtime_ns, (base/'goal').read_bytes(),
        man.carrot_serv._goal_publisher.last_source_mono))
      before_source = man.carrot_serv.last_calculate_gps_time
      man.carrot_serv._update_gps(0, man.sm, man.gps_location_service)
      self.assertEqual(before_source, man.carrot_serv.last_calculate_gps_time)
      # Refresh the diagnostic envelope after its 1Hz cap; no invented source timestamp.
      self.assertTrue(wait_for(lambda: rt.clock_ns()-man._assistant_navigation_writer._last_write_ns >= 1_000_000_000))
      man._assistant_navigation_writer.publish(man._assistant_navigation_status)
      man.amap_navi._assistant_transport_writer.publish(man.amap_navi._assistant_transport_status)
      stack.enter_context(patch.object(SUBJECTS.cfif, 'ASSISTANT_TRANSPORT_PATH', rt.transport_path))
      stack.enter_context(patch.object(SUBJECTS.cfif, 'ASSISTANT_NAVIGATION_PATH', rt.navigation_path))
      server = ThreadingHTTPServer(('127.0.0.1', 0), SUBJECTS.cfif.Handler)
      http_thread = threading.Thread(target=server.serve_forever, daemon=True); http_thread.start()
      def stop_http():
        server.shutdown(); server.server_close(); http_thread.join(2)
      stack.callback(stop_http)
      identities = [(Path(p).stat().st_mtime_ns, Path(p).read_bytes()) for p in (rt.transport_path,rt.navigation_path)]
      # Freeze only writers while GET runs, so file equality is a causal readonly check.
      with man.amap_navi._assistant_transport_writer._guard, man._assistant_navigation_writer._guard:
        base_url = 'http://127.0.0.1:' + str(server.server_port)
        with urllib.request.urlopen(base_url+'/api/assistant/status') as response:
          value = json.load(response)
          self.assertEqual(response.status, 200)
        with urllib.request.urlopen(base_url+'/assistant-status') as response:
          self.assertIn(b'html', response.read().lower())
        after = [(Path(p).stat().st_mtime_ns,Path(p).read_bytes()) for p in (rt.transport_path,rt.navigation_path)]
      self.assertEqual(identities, after)
      nav_status = value['navigation']['layers']['navigation']
      self.assertFalse(nav_status['source_valid'])
      self.assertFalse(nav_status['identity_authenticated'])
      self.assertEqual(nav_status['source_kind'], 'synthetic')
      # Both producers stop sending: polling diagnostics and a live writer do
      # not renew the recorded input receipt or confer source authentication.
      heartbeat_receipt = man.amap_navi._assistant_transport_status.snapshot()['layers']['heartbeat']['last_received_mono_ns']
      with patch.object(man.amap_navi._assistant_transport_status, 'clock_ns', lambda: heartbeat_receipt+2_000_000_001):
        heartbeat_expired = man.amap_navi._assistant_transport_status.snapshot()
      self.assertEqual(heartbeat_expired['layers']['heartbeat']['transport'], 'stale')
      with patch.object(man._assistant_navigation_status, 'clock_ns', lambda: receipt_before+3_000_000_001):
        nav_expired = man._assistant_navigation_status.snapshot()
      self.assertEqual(nav_expired['layers']['navigation']['transport'], 'stale')
      self.assertEqual(nav_expired['layers']['navigation']['last_received_mono_ns'], receipt_before)
      # Provider disappears: visible failure, no new push or CarrotServ source renewal.
      route_file.unlink(); core.route = None
      self.assertEqual(core.step(time.monotonic(),31.2,121.4,goal)['action'],'fetch_fail')
      self.assertEqual(core.push_count, 1)
      # Partial TCP sender cannot prevent service stop or retain its worker.
      partial = socket.create_connection(man.route_endpoint, timeout=1)
      stack.callback(partial.close)
      partial.sendall(struct.pack('!I', 16) + b'\x00\x00')
      print('SOURCE_INTERRUPTION ' + json.dumps({'heartbeat_only_preserves_navigation_receipt': True,
        'carstate_bus_absent_preserves_position_source': True, 'phone_absent_preserves_source': True,
        'provider_failure_no_push': True, 'producer_time_unknown_auth_false': True}))
      endpoints = list(sockets.bound)
      self.assertTrue(man.stop())
      self.assertTrue(man.stop())
      self.assertFalse(any(t.is_alive() for t in man._threads+man.amap_navi._threads))
      # Reconstruct the whole service on the same formerly blocked route endpoint.
      second_rt = replace(rt, stop_event=threading.Event(), route_stop_event=threading.Event())
      second = SUBJECTS.man.CarrotMan(runtime=second_rt)
      stack.callback(second.stop)
      self.assertTrue(second.route_ready.wait(3))
      self.assertEqual(second.route_endpoint, route_address)
      self.assertTrue(second.stop())
      self.assertEqual(thread_errors, [])
      self.assertEqual(second.worker_errors, {})
      self.assertEqual(second.amap_navi.worker_errors, {})
      self.assertTrue(all(endpoint[0]=='127.0.0.1' for endpoint in endpoints))
      print('WHOLE_SERVICE ' + json.dumps({'normal_constructors':True,'native_schema':NATIVE,
        'bind_retry_attempts':man.route_bind_attempts,'actual_BE_route_points':received_route_points,
        'stop_rebind':True,'workers_remaining':0}))


if __name__ == '__main__':
  with native_leaves():
    SUBJECTS = load_subjects()
    unittest.main()
