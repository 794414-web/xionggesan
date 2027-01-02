"""Run only on Q8B in the isolated file fixture. No services, real Params or network."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class AssistantFields(unittest.TestCase):
  def setUp(self):
    from openpilot.tools.tests import test_assistant_service_integration as fixture
    from openpilot.selfdrive.experience.assistant.runtime import RuntimeBindings
    stack = ExitStack()
    self.addCleanup(stack.close)
    tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
    # Use the real cereal schema in the fixture bus; do not enter native_leaves().
    stack.enter_context(patch.object(fixture, 'NATIVE', True))
    subjects = fixture.load_subjects()
    bus = fixture.Bus()
    self.params = fixture.MemoryParams()
    self.params.values.update(IsOnroad=b'1', Version='q8b-test')
    self.now = 4_000_000_000
    def forbidden(*args, **kwargs):
      raise AssertionError('no sockets')
    rt = RuntimeBindings(params_factory=lambda *_: self.params, navigation_params=self.params,
      socket_factory=forbidden, sub_master_factory=bus.sub, pub_master_factory=bus.pub, new_message=bus.new,
      local_ip='127.0.0.1', broadcast_ip='127.0.0.1', clock_ns=lambda: self.now,
      goal_path=str(tmp/'goal'), transport_path=str(tmp/'transport'), navigation_path=str(tmp/'nav'),
      command_zmq_endpoint=None, enable_legacy_debug=False, save_toggles=False)
    for service in (subjects.serv, subjects.speed):
      stack.enter_context(patch.object(service, 'Params', lambda *_: self.params))
    self.man = subjects.man.CarrotMan(runtime=rt, autostart=False)
    self.nav = self.man.amap_navi
    self.assertIsNot(self.man.sm, self.nav.sm)

  def feed(self, speed, *, ego=7.0, age=1, alive=True, valid=True, can=True, timeout=False, only=None):
    subscribers = (self.man.sm, self.nav.sm) if only is None else (only,)
    for sm in subscribers:
      cs = sm['carState']
      cs.vEgoCluster, cs.vEgo = float(speed), float(ego)
      cs.canValid, cs.canTimeout = can, timeout
      sm.alive['carState'], sm.valid['carState'] = alive, valid
      sm.logMonoTime['carState'] = self.now - age
      if sm is self.nav.sm:
        self.nav.update_param()

  def packets(self):
    pair = json.loads(self.man.make_send_message()), json.loads(self.nav.make_navi_message())
    keys = ('IsOnroad', 'v_ego_kph', 'vego', 'v_ego_valid', 'v_ego_reason')
    # Only fixture telemetry, no raw packets, IPs or navigation payloads.
    print('SPEED_1A', self.id(), self.now, json.dumps({name: {k: p[k] for k in keys if k in p}
          for name, p in zip(('Carrot2', 'navigation'), pair)}, sort_keys=True))
    return pair

  def assertUnavailable(self, packet, reason):
    self.assertNotIn('v_ego_kph', packet)
    self.assertNotIn('vego', packet)
    self.assertIs(packet['v_ego_valid'], False)
    self.assertEqual(packet['v_ego_reason'], reason)

  def test_no_fabricated_zero(self):
    # Only Carrot2 stops receiving carState. Compute liveness with the real
    # SubMaster, but do not open even a temporary msgq subscription.
    import cereal.messaging as messaging
    with patch.object(messaging, 'Poller', object), patch.object(messaging, 'sub_sock', return_value=None):
      sm = messaging.SubMaster(['carState', 'selfdriveState', 'longitudinalPlan'])
    self.man.sm = sm
    self.assertFalse(sm.simulation)

    def poll(*, receive_car, receive_sd=True):
      events = []
      if receive_sd:
        events.append(messaging.new_message('selfdriveState', valid=True, logMonoTime=self.now))
      if receive_car:
        msg = messaging.new_message('carState', valid=True, logMonoTime=self.now)
        msg.carState.canValid, msg.carState.canTimeout = True, False
        msg.carState.vEgoCluster, msg.carState.vEgo = 7.77, 7.0
        events.append(msg)
      sm.update_msgs(self.now / 1e9, [messaging.log_from_bytes(e.to_bytes()) for e in events])
      self.feed(7.77, only=self.nav.sm)
      print('SPEED_1A_INPUT', self.id(), self.now, json.dumps({
        topic: dict(updated=sm.updated[topic], alive=sm.alive[topic], valid=sm.valid[topic],
                    source_ns=sm.logMonoTime[topic]) for topic in ('carState', 'selfdriveState')
      }, sort_keys=True))
      return self.packets()

    self.assertEqual(poll(receive_car=True)[0]['v_ego_kph'], 28)
    # Losing only selfdriveState can inhibit distance updates, but must not
    # invalidate fresh cluster speed. Check this on the baseline as well.
    self.now += 105_000_000
    self.assertEqual(poll(receive_car=True, receive_sd=False)[0]['v_ego_kph'], 28)
    self.assertFalse(sm.alive['selfdriveState'])
    self.assertTrue(sm.alive['carState'])
    start = self.now
    self.now += 50_000_000
    self.assertEqual(poll(receive_car=False)[0]['v_ego_kph'], 28)
    self.assertFalse(sm.updated['carState'])
    self.assertTrue(sm.alive['carState'])
    self.now += 55_000_000
    a, b = poll(receive_car=False)
    self.assertEqual(sm.logMonoTime['carState'], start)
    self.assertTrue(sm.valid['carState'] and sm.alive['selfdriveState'] and a['IsOnroad'])
    self.assertTrue(sm['carState'].canValid and not sm['carState'].canTimeout)
    self.assertFalse(sm.alive['carState'])
    self.assertGreater(sm['carState'].vEgoCluster, 7.)
    if type(a.get('v_ego_kph')) is int and a['v_ego_kph'] == 0:
      self.fail('1A_CARROT2_EXPLICIT_ZERO_AFTER_LOSS')
    self.assertUnavailable(a, 'not_alive')
    self.assertEqual(b['v_ego_kph'], 28)
    self.now += 50_000_000
    self.assertEqual([p['v_ego_kph'] for p in poll(receive_car=True)], [28, 28])

  def test_startup_then_fresh_zero_age(self):
    a, b = self.packets()
    self.assertUnavailable(a, 'not_alive')
    self.assertUnavailable(b, 'unseen')
    self.feed(7.77, age=0)
    self.assertEqual([p['v_ego_kph'] for p in self.packets()], [28, 28])
    self.now += 10_000_000
    self.feed(1.25, age=0)  # 4.5 km/h: half up, not banker's rounding
    self.assertEqual([p['v_ego_kph'] for p in self.packets()], [5, 5])

  def test_interleaved_status_with_empty_cache(self):
    self.feed(7.77)
    a, b = self.packets()
    self.assertEqual(a['v_ego_kph'], 28)
    self.assertEqual(b['device'], 'op')
    self.assertTrue(b['IsOnroad'])
    self.assertFalse(self.nav.shared_data.carState)
    if 'v_ego_kph' not in b:
      self.fail('1A_NAV_MISSING_SPEED_WITH_FRESH_INPUT')
    self.assertEqual(b['v_ego_kph'], 28)
    for p in (a, b):
      self.assertIs(type(p['v_ego_kph']), int)
      self.assertIs(p['v_ego_valid'], True)
      self.assertNotIn('v_ego_reason', p)
    self.assertEqual(a['Carrot2'], 'q8b-test')
    self.assertEqual(b['vego'], 25.2)
    self.assertNotIn('vego', a)
    self.assertIsNone(self.nav.shared_data.v_ego_m)
    self.assertNotIn('steer_angle', b)
    self.assertNotIn('aego', b)
    # 105 ms between decisions is not a 105 ms hold: both sources refreshed.
    self.now += 105_000_000
    self.feed(7.77, age=5_000_000)
    self.assertEqual([p['v_ego_kph'] for p in self.packets()], [28, 28])

  def test_archived_integer_cache_on_loss_stop_and_recovery(self):
    # Only the archived 5.1.2 integer/missing-key branch, not Android
    # execution, packet routing, display selection or cache expiry policy.
    def receive(previous, packet):
      if 'v_ego_kph' not in packet:
        return previous
      value = packet['v_ego_kph']
      self.assertIs(type(value), int)
      return value, self.now

    for first in (0, 1):
      with self.subTest(first=first):
        self.feed(7.77)
        moving_at = self.now
        cache = receive(None, self.packets()[first])
        self.assertEqual(cache, (28, moving_at))
        self.now += 105_000_000
        for packet in reversed(self.packets()):
          self.assertUnavailable(packet, 'stale')
          cache = receive(cache, packet)
          self.assertEqual(cache, (28, moving_at))  # old, not renewed
        self.now += 50_000_000
        self.feed(0, ego=0)
        stopped_at = self.now
        cache = receive(cache, self.packets()[1-first])
        self.assertEqual(cache, (0, stopped_at))
        self.now += 50_000_000
        self.feed(0, ego=0, alive=False)
        for packet in self.packets():
          self.assertUnavailable(packet, 'not_alive')
          cache = receive(cache, packet)
          self.assertEqual(cache, (0, stopped_at))
        self.now += 50_000_000
        self.feed(10)
        self.assertEqual(receive(cache, self.packets()[first]), (36, self.now))

  def test_archived_receiver_uses_packet_age_not_speed_age(self):
    # Static APK reading showed both a speed integer and a packet timestamp:
    # the receiver has a 5 s age predicate and can retain a missing-key value.
    # This fixture is deliberately only the cache contract; it does not claim
    # the live APK's source-selection or network behavior.
    def receive(cache, packet, packet_age_ms):
      if packet_age_ms > 5000:
        return None
      if 'v_ego_kph' in packet:
        return packet['v_ego_kph']
      return cache

    self.feed(7.77)
    packet = self.packets()[0]
    self.assertEqual(receive(None, packet, 0), 28)
    self.assertEqual(receive(28, {'IsOnroad': True}, 4900), 28)
    self.assertIsNone(receive(28, {'IsOnroad': True}, 5001))
    self.feed(0, ego=0)
    self.assertEqual(receive(28, self.packets()[0], 0), 0)

  def test_independent_loss_lag_and_recovery(self):
    for i, sm in enumerate((self.man.sm, self.nav.sm)):
      for opts, reason in (({'alive': False}, 'not_alive'), ({'age': 120_000_000}, 'stale')):
        with self.subTest(subscriber=i, opts=opts):
          self.feed(7.77)
          self.feed(0, only=sm, **opts)
          pair = self.packets()
          self.assertUnavailable(pair[i], reason)
          self.assertEqual(pair[1-i]['v_ego_kph'], 28)
          self.now += 10_000_000
          self.feed(10, only=sm)
          pair = self.packets()
          self.assertEqual(pair[i]['v_ego_kph'], 36)
          self.assertEqual(pair[1-i]['v_ego_kph'], 28)

  def test_status_uses_fresh_car_sample_only(self):
    cs = self.nav.sm['carState']
    cs.cruiseState.available, cs.cruiseState.enabled = True, False
    cs.vCruise, cs.leftBlindspot, cs.rightBlindspot = 61., False, True
    self.feed(0)
    cs.vCruise, cs.rightBlindspot = 90., False  # next poll in progress
    msg = self.packets()[1]
    self.assertEqual((msg['active'], msg['engaged'], msg['v_cruise_kph']), (True, False, 61.))
    self.assertEqual((msg['left_blindspot'], msg['right_blindspot']), (0, 1))
    self.now += 100_000_000
    for opts in (None, {'can': False}):
      if opts:
        self.feed(0, **opts)
      msg = self.packets()[1]
      for key in ('active', 'v_cruise_kph', 'left_blindspot', 'right_blindspot'):
        self.assertNotIn(key, msg)

  def test_status_alias_grace_is_bounded_and_display_only(self):
    from openpilot.selfdrive.carrot.amap_navi import _status_preference
    pair = ('preferred', 'alternate')
    live = {'alternate': {'device': 'navi', 'last_seen': 11.5}}
    self.assertIsNone(_status_preference(live, pair, None, 11.5))
    prior = {'device': 'overtake', 'last_seen': 10.}
    both = dict(live, preferred=prior)
    seen = _status_preference(both, pair, None, 10.)
    self.assertIs(_status_preference(live, pair, seen, 11.5), prior)
    self.assertEqual(list(live), ['alternate'])
    self.assertIsNone(_status_preference(live, pair, seen, 13.))
    self.assertIsNone(_status_preference(live, pair, seen, 9.))
    self.assertIsNone(_status_preference({}, pair, seen, 11.5))
    self.assertIsNone(_status_preference(dict(live, preferred={'device': 'lidar'}), pair, seen, 11.5))
    self.assertIsNone(_status_preference(live, None, seen, 11.5))

  def test_primary_discovery_only_bridges_a_recent_registered_status_peer(self):
    from openpilot.selfdrive.carrot.amap_navi import _status_discovery, _status_preference
    pair = ('preferred', 'alternate')
    prior = {'device': 'overtake', 'last_seen': 10.}
    live = {'alternate': {'device': 'navi', 'last_seen': 13.}}
    raw = b'{"cmd":"getinfo","index":7,"ip":"192.0.2.1","port":5510}'
    self.assertIsNone(_status_discovery(raw, pair[1], pair, None, 12.))
    self.assertIsNone(_status_discovery(raw[:-1] + b',"device":"op"}', pair[0], pair, None, 12.))
    self.assertIsNone(_status_discovery(b'{}', pair[0], pair, None, 12.))
    proof = _status_discovery(raw, pair[0], pair, None, 12.)
    self.assertEqual(proof, (7, 12.))
    self.assertEqual(_status_discovery(raw, pair[0], pair, proof, 13.), proof)
    self.assertIs(_status_preference(live, pair, prior, 13., proof), prior)
    self.assertIsNone(_status_preference(live, pair, None, 13., proof))
    self.assertIsNone(_status_preference(live, pair, prior, 14., proof))
    live['alternate']['last_seen'] = 15.
    self.assertIsNone(_status_preference(live, pair, prior, 15., proof))
    live['alternate']['last_seen'] = 16.
    self.assertIsNone(_status_preference(live, pair, prior, 16., (8, 15.)))
    self.assertEqual((list(live), prior['last_seen']), (['alternate'], 10.))

  def test_cluster_not_stale_shared_cache(self):
    self.feed(7.77)
    self.nav.shared_data.carState = True
    self.nav.shared_data.v_ego_kph = 88
    self.nav.shared_data.vEgo = 77
    a, b = self.packets()
    self.assertEqual([a.get('v_ego_kph'), b.get('v_ego_kph')], [28, 28])
    self.assertEqual(b['vego'], 25.2)
    self.now += 10_000_000
    self.feed(0, ego=0)
    stopped = self.packets()
    for packet in stopped:
      self.assertEqual(packet['v_ego_kph'], 0)
      self.assertIs(packet['v_ego_valid'], True)
    self.assertEqual(stopped[1]['vego'], 0.0)
    self.feed(0, ego=0, can=False)
    for packet in self.packets():
      self.assertUnavailable(packet, 'can_invalid')

  def test_ttl_at_send_and_recovery(self):
    self.feed(8, age=99_999_999)
    for packet in self.packets():
      self.assertEqual(packet['v_ego_kph'], 29)
    self.now += 1
    for packet in self.packets():
      self.assertUnavailable(packet, 'stale')
    self.nav.update_param()  # a poll without a new source time must not refresh speed
    self.assertUnavailable(self.packets()[1], 'stale')
    self.feed(10)
    self.assertEqual([p['v_ego_kph'] for p in self.packets()], [36, 36])

  def test_navigation_uses_one_completed_sample(self):
    # Simulate a SubMaster update in progress on the data thread.
    self.feed(7.77)
    cs = self.nav.sm['carState']
    cs.vEgoCluster, cs.vEgo = 10.0, 9.0
    self.nav.sm.logMonoTime['carState'] = self.now
    nav = self.packets()[1]
    self.assertEqual((nav['v_ego_kph'], nav['vego']), (28, 25.2))
    self.nav.update_param()
    nav = self.packets()[1]
    self.assertEqual((nav['v_ego_kph'], nav['vego']), (36, 32.4))

  def test_missing_cluster_is_not_estimated_speed_or_zero(self):
    # Malformed input at the schema boundary: native Float32 defaults to zero.
    self.feed(7.77)
    for i, sm in enumerate((self.man.sm, self.nav.sm)):
      cs = sm['carState']
      incomplete = SimpleNamespace(canValid=True, canTimeout=False, vEgo=7., logCarrot=cs.logCarrot,
                                   vCruise=cs.vCruise, cruiseState=cs.cruiseState)
      with patch.dict(sm.values, carState=incomplete):
        self.nav.update_param()
        self.assertUnavailable(self.packets()[i], 'invalid_cluster')
        del incomplete.canValid
        self.nav.update_param()
        self.assertUnavailable(self.packets()[i], 'can_unknown')

  def test_bad_optional_vego_does_not_replace_the_cluster(self):
    for value in (float('nan'), float('inf'), -1):
      self.feed(7.77, ego=value)
      pair = self.packets()
      self.assertEqual([p['v_ego_kph'] for p in pair], [28, 28])
      self.assertNotIn('vego', pair[1])

  def test_invalid_disconnected_and_offroad(self):
    for opts, reason in (({'valid': False}, 'invalid'), ({'can': False}, 'can_invalid'),
                         ({'timeout': True}, 'can_timeout'), ({'age': -1}, 'future'),
                         ({'age': self.now}, 'no_timestamp')):
      with self.subTest(opts=opts):
        self.feed(10, **opts)
        for packet in self.packets():
          self.assertUnavailable(packet, reason)
    for value in (float('nan'), float('inf'), -1):
      self.feed(value)
      for packet in self.packets():
        self.assertUnavailable(packet, 'invalid_cluster')
    self.feed(10)
    self.params.values['IsOnroad'] = b'0'
    for packet in self.packets():
      self.assertIs(packet['IsOnroad'], False)
      self.assertUnavailable(packet, 'offroad')
