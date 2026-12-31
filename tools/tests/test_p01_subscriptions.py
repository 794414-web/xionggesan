"""Draft: python -B -m unittest -v tools.tests.test_p01_subscriptions in an isolated Q8B copy only.

Exercise the actual handlers and planner wiring, not live sockets, Params, services or CAN.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[2]


def setUpModule():
  if sys.platform != 'linux' or not sys.flags.dont_write_bytecode:
    raise RuntimeError('Use the verified isolated Q8B tree with -B')


class Socket:
  def __init__(self, on_send=None):
    self.on_send = on_send
    self.frames = []
    self.closed = False
    self.sent = asyncio.Event()

  async def prepare(self, request):
    pass

  def __aiter__(self):
    return self

  async def __anext__(self):
    await asyncio.Future()  # heartbeat reader lives until handler cleanup

  async def send_str(self, text):
    self.frames.append(json.loads(text))
    self.sent.set()
    if self.on_send:
      await self.on_send(self)
    else:
      self.closed = True

  async def close(self):
    self.closed = True


class Inputs(dict):
  def __init__(self, services):
    super().__init__((s, NS()) for s in services)
    self.seen = dict.fromkeys(services, False)
    self.alive = dict(self.seen)
    self.valid = dict(self.seen)
    self.updated = dict(self.seen)
    self.logMonoTime = dict.fromkeys(services, 0)
    self.update = Mock()


class WebReaders(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    from openpilot.selfdrive.carrot import carrot_server as server
    self.assertEqual(Path(server.__file__).resolve(), ROOT / 'selfdrive/carrot/carrot_server.py')
    self.server = server
    self.now_ns = 10_000_000_000
    self.enterContext(patch.object(server, 'time', NS(monotonic_ns=lambda: self.now_ns,
                                                     monotonic=lambda: self.now_ns / 1e9, time=lambda: 123.)))
    self.enterContext(patch.object(server, 'HAS_PARAMS', False))
    self.enterContext(patch.object(server, '_cpu_temperature', return_value=None))
    self.factory = self.enterContext(patch.object(server.messaging, 'SubMaster', side_effect=self.make_reader))
    self.sockets = self.enterContext(patch.object(server.web, 'WebSocketResponse'))
    self.request = NS(app=server.make_app())  # no app startup, network or heartbeat jobs

  def make_reader(self, services):
    self.sm = Inputs(services)
    self.sm['carState'] = NS(canValid=True, vEgoCluster=0., vCruiseCluster=30.,
                             gearShifter=self.server.GearShifter.park, gearStep=0)
    self.sm.seen['carState'] = self.sm.valid['carState'] = True
    self.sm.logMonoTime['carState'] = self.now_ns
    return self.sm

  async def connect(self, socket):
    self.sockets.return_value = socket
    await asyncio.wait_for(self.server.ws_carstate(self.request), 2)
    self.assertTrue(socket.closed)
    self.assertTrue(socket.frames)

  async def test_slow_peer_parallel_client_and_reconnect_share_one_reader(self):
    self.factory.assert_not_called()
    release = asyncio.Event()

    async def block(socket):
      await release.wait()
      socket.closed = True

    slow, fast = Socket(block), Socket()
    task = asyncio.create_task(self.connect(slow))
    try:
      await asyncio.wait_for(slow.sent.wait(), 1)
      await self.connect(fast)
      self.factory.assert_called_once()
      self.assertEqual(fast.frames[0]['vEgo'], 0.)
      self.assertEqual(fast.frames, slow.frames)
      self.sm.update.assert_called_once_with(0)
    finally:
      release.set()
      await task

    self.now_ns += 100_000_000
    reconnected = Socket()
    await self.connect(reconnected)
    self.assertIsNone(reconnected.frames[0]['vEgo'])  # no new event since reconnect
    self.factory.assert_called_once()
    self.assertCountEqual(self.factory.call_args.args[0], ['carState', 'carControl', 'deviceState', 'longitudinalPlan',
                          'carrotMan', 'peripheralState', 'gpsLocation', 'gpsLocationExternal', 'modelV2',
                          'liveCalibration', 'roadCameraState'])

  async def test_valid_zero_stale_invalid_can_invalid_event_missing_and_recovery(self):
    async def advance(socket):
      n = len(socket.frames)
      if n == 6:
        socket.closed = True
        return
      self.now_ns += 600_000_000 if n == 1 else 110_000_000
      if n != 1:
        self.sm.logMonoTime['carState'] = self.now_ns
      self.sm['carState'].canValid = n != 2
      self.sm.valid['carState'] = n != 3
      self.sm.seen['carState'] = n != 4
      self.sm['carState'].vEgoCluster = 5.

    socket = Socket(advance)
    await self.connect(socket)
    self.assertEqual([f['vEgo'] for f in socket.frames], [0., None, None, None, None, 5.])
    self.assertAlmostEqual(socket.frames[1]['carStateAgeMs'], 600.)
    self.assertEqual(socket.frames[-1]['gear'], 'P')

  async def test_cancelled_client_does_not_own_the_reader_or_share_it_across_apps(self):
    async def pending(socket):
      await asyncio.Future()

    blocked = Socket(pending)
    self.sockets.return_value = blocked
    task = asyncio.create_task(self.server.ws_carstate(self.request))
    try:
      await asyncio.wait_for(blocked.sent.wait(), 1)
    finally:
      task.cancel()
      with self.assertRaises(asyncio.CancelledError):
        await task
    self.assertTrue(blocked.closed)
    await self.connect(Socket())
    self.factory.assert_called_once()
    self.request = NS(app=self.server.make_app())
    await self.connect(Socket())
    self.assertEqual(self.factory.call_count, 2)


class FleetReaders(unittest.TestCase):
  def install_module(self, name, module):
    # Restore only our temporary entries. Do not unload native dependencies
    # imported during this test (notably the schema modules).
    if name in sys.modules:
      self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
    else:
      self.addCleanup(sys.modules.pop, name, None)
    sys.modules[name] = module

  def test_preimport_first_parallel_requests_and_invalid_samples(self):
    from cereal import messaging
    from openpilot.selfdrive.frogpilot import fleetmanager

    owners = set()
    sm = Inputs(['carState'])
    sm['carState'] = NS(vEgo=0., cruiseState=NS(enabled=False), canValid=True)
    sm.seen['carState'] = sm.updated['carState'] = sm.valid['carState'] = True
    sm.logMonoTime['carState'] = 10_000_000_000
    sm.update.side_effect = lambda: owners.add(threading.get_ident())

    def subscribe(services):
      owners.add(threading.get_ident())
      return sm

    factory = self.enterContext(patch.object(messaging, 'SubMaster', side_effect=subscribe))
    # The unrelated footage/navigation helpers construct Params at import.
    helpers = NS()
    self.install_module(fleetmanager.__name__ + '.helpers', helpers)
    self.enterContext(patch.object(fleetmanager, 'helpers', helpers, create=True))
    path = ROOT / 'selfdrive/frogpilot/fleetmanager/fleet_manager.py'
    spec = importlib.util.spec_from_file_location('p01_fleet', path)
    fleet = importlib.util.module_from_spec(spec)
    self.install_module(spec.name, fleet)
    spec.loader.exec_module(fleet)
    if hasattr(fleet, '_carinfo_executor'):
      self.addCleanup(fleet._carinfo_executor.shutdown)
    factory.assert_not_called()
    fleet.Params = lambda: NS(get=lambda key: 'fixture')
    fleet.time = NS(monotonic_ns=lambda: 10_000_000_000)
    fleet.render_template = lambda name, **context: context.get('car_info', {})
    self.assertEqual(fleet.app.test_client().get('/').status_code, 200)
    factory.assert_not_called()

    def get_info():
      response = fleet.app.test_client().get('/carinfo')
      self.assertEqual(response.status_code, 200)
      return response.get_json()

    start = threading.Barrier(2, timeout=3)

    def parallel(_):
      start.wait()
      return get_info()['Vehicle Status']['Current Speed']

    with ThreadPoolExecutor(max_workers=2) as requests:
      self.assertEqual(list(requests.map(parallel, range(2))), ['0.0 km/h', '0.0 km/h'])
    for field, value in ((sm.updated, False), (sm.valid, False), (sm.logMonoTime, 9_000_000_000),
                         (sm.logMonoTime, 10_000_000_001)):
      with patch.dict(field, carState=value):
        self.assertIn('Status', get_info())
    with patch.object(sm['carState'], 'canValid', False):
      self.assertIn('Status', get_info())
    self.assertEqual(get_info()['Vehicle Status']['Running Status'], 'Stopped')
    factory.assert_called_once_with(['carState'])
    self.assertEqual(len(owners), 1)  # construction and polling stay on one thread


class DashboardReaders(unittest.TestCase):
  def setUp(self):
    from openpilot.selfdrive.carrot import dxs
    self.assertEqual(Path(dxs.__file__).resolve(), ROOT / 'selfdrive/carrot/dxs.py')
    self.dxs = dxs
    self.dashboard = dxs.Dashboard('127.0.0.1', mock=False)
    self.polled = threading.Event()
    sm = NS(update=lambda timeout: self.polled.set())
    self.factory = self.enterContext(patch.object(dxs.messaging, 'SubMaster', return_value=sm))
    self.enterContext(patch.object(dxs, 'extract_state', return_value={'frame': 17}))
    self.file = self.enterContext(patch.object(dxs, 'open', create=True))
    self.dashboard.start()
    self.addCleanup(self.finish)

  def finish(self):
    self.dashboard.stop()
    self.dashboard._thread.join(timeout=2)
    self.assertFalse(self.dashboard._thread.is_alive(), 'idle or active worker failed to exit')
    self.dashboard.stop_recording()

  def request(self, path, method='GET'):
    # Exercise actual routing, with no network. Disconnect the SSE client at first write.
    handler = object.__new__(self.dxs.DashboardHandler)
    handler.server = NS(dashboard=self.dashboard, start_time=0.)
    handler.path = path
    handler.send_response, handler.send_header, handler.end_headers = Mock(), Mock(), Mock()
    handler.wfile = Mock()
    handler.wfile.write.side_effect = BrokenPipeError
    handler._send_json = Mock()
    getattr(handler, 'do_' + method)()
    if path == '/stream':
      handler.wfile.write.assert_called_once()
    else:
      return handler._send_json.call_args.args[0]

  def test_idle_health_failed_record_and_shutdown_do_not_subscribe(self):
    health = self.request('/health')
    self.assertFalse(self.request('/record/status')['recording'])
    self.file.side_effect = OSError('read-only fixture')
    self.assertFalse(self.request('/record/start', 'POST')['ok'])
    self.finish()  # join before the negative assertion, not a timing-based sleep
    self.factory.assert_not_called()
    self.assertEqual(health['lastFrame'], -1)

  def test_concurrent_streams_and_reconnect_use_one_dashboard_reader(self):
    with ThreadPoolExecutor(max_workers=3) as pool:
      list(pool.map(self.request, ['/stream'] * 3))
    self.assertTrue(self.polled.wait(2))
    self.request('/stream')
    self.finish()
    self.factory.assert_called_once_with(self.dxs.SERVICES, addr='127.0.0.1')
    self.assertEqual(self.dashboard.latest_frame(), 17)

  def test_recording_without_any_stream_receives_frames(self):
    written = threading.Event()
    self.file.return_value.flush.side_effect = written.set
    self.assertTrue(self.request('/record/start', 'POST')['recording'])
    self.assertTrue(written.wait(2))
    self.assertGreaterEqual(self.request('/record/stop', 'POST')['count'], 1)
    self.assertEqual(json.loads(self.file.return_value.write.call_args.args[0])['frame'], 17)
    self.factory.assert_called_once()


class PlannerReaders(unittest.TestCase):
  def setUp(self):
    from openpilot.selfdrive.controls.lib import radar_speed_lib as radar
    self.assertEqual(Path(radar.__file__).resolve(), ROOT / 'selfdrive/controls/lib/radar_speed_lib.py')
    self.radar = radar
    self.sm = Inputs(['liveTracks', 'radarState', 'carState', 'modelV2'])
    for service in self.sm:
      msg = radar.messaging.new_message(service, valid=True)
      self.sm[service] = getattr(msg, service)
      self.sm.updated[service] = self.sm.seen[service] = self.sm.valid[service] = True
      self.sm.logMonoTime[service] = msg.logMonoTime
    self.sm['carState'].vEgo = 10.
    self.sm['carState'].vCruise = 80.
    self.sm['radarState'].leadOne.status = True
    point = self.sm['liveTracks'].init('points', 1)[0]
    point.dRel, point.vLead, point.typeclass = 30., 10., 1
    self.factory = self.enterContext(patch.object(radar.messaging, 'SubMaster', return_value=self.sm))

  def test_standalone_polls_its_own_reader(self):
    speed = self.radar.RadarSpeed()
    speed.update()
    self.factory.assert_called_once_with(['liveTracks', 'radarState', 'carState'])
    self.sm.update.assert_called_once_with(0)
    self.assertAlmostEqual(speed.get_speed_limit_kph(), 39.6)  # matched 10 m/s + existing 1 m/s offset

  def test_shared_reader_preserves_flags_and_does_not_refresh_hold_from_cached_points(self):
    speed = self.radar.RadarSpeed(sm=self.sm)
    self.factory.assert_not_called()
    clock = Mock(side_effect=[1., 2., 4.])
    self.enterContext(patch.object(self.radar, 'time', NS(monotonic=clock)))
    initial = self.sm.updated.copy()
    speed.update()
    self.assertEqual(self.sm.updated, initial)
    self.sm.updated['liveTracks'] = self.sm.updated['radarState'] = False
    speed.update()
    self.assertAlmostEqual(speed.get_speed_limit_kph(), 39.6)
    speed.update()
    self.assertIsNone(speed.get_speed_limit_kph())  # original 3 s hold expired
    self.sm.update.assert_not_called()

  def test_plannerd_uses_one_model_poll_and_original_fusion_switch(self):
    from openpilot.selfdrive.controls import plannerd as daemon
    from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
    self.assertEqual(Path(daemon.__file__).resolve(), ROOT / 'selfdrive/controls/plannerd.py')
    self.assertEqual(Path(lp.__file__).resolve(), ROOT / 'selfdrive/controls/lib/longitudinal_planner.py')

    class AtCruiseInput(Exception):
      pass

    # Run through the real longitudinal update up to CarrotPlanner's cruise input.
    # Stop there: no solver execution, parameter writes, service loop or publishing.
    for target, name in ((daemon, 'config_realtime_process'), (daemon, 'cloudlog'), (daemon, 'Params'),
                         (daemon, 'LaneDepartureWarning'), (daemon, 'LateralPlanner'), (daemon.messaging, 'PubMaster'),
                         (lp, 'Params'), (lp, 'LongitudinalMpc')):
      self.enterContext(patch.object(target, name))
    self.enterContext(patch.object(daemon.messaging, 'log_from_bytes', return_value=NS(brand='fixture')))
    self.enterContext(patch.object(lp.LongitudinalPlannerSP, '__init__', return_value=None))
    carrot = NS(update=Mock(side_effect=AtCruiseInput))
    self.enterContext(patch.object(daemon, 'CarrotPlanner', return_value=carrot))
    self.sm['modelV2'].orientationRate.z = [0.]
    self.sm['modelV2'].velocity.x = [10.]
    self.sm['selfdriveState'] = NS(experimentalMode=False)
    self.sm['carControl'] = NS(orientationNED=[])
    settings = dict(DynamicExperimentalSpeed=-1, DynamicCruiseSpeedMaxKph=100, DynamicCruiseSpeedMaxPercent=0)
    adapter = NS(get_int=settings.__getitem__, get_float=lambda *args: 0.)
    self.enterContext(patch.object(lp, 'NavigationParamsAdapter', return_value=adapter))

    for enabled, tracks_updated, expected in ((0, True, 80.), (1, True, 39.6), (1, False, 80.)):
      with self.subTest(enabled=enabled, tracks_updated=tracks_updated):
        settings['DynamicCruiseSpeedEnabled'] = enabled
        self.sm.updated['liveTracks'] = tracks_updated
        self.sm.update.side_effect = [None, AssertionError('unexpected second poll')]
        self.sm.update.reset_mock()
        self.factory.reset_mock()
        carrot.update.reset_mock()
        with self.assertRaises(AtCruiseInput):
          daemon.main()
        self.factory.assert_called_once()
        self.assertEqual(self.factory.call_args.kwargs['poll'], 'modelV2')
        for service in ('liveTracks', 'radarState', 'carState'):
          self.assertEqual(self.factory.call_args.args[0].count(service), 1)
        self.sm.update.assert_called_once_with()
        self.assertAlmostEqual(carrot.update.call_args.args[1], expected)
