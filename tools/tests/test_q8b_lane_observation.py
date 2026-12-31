"""Q8B only. Synthetic lane evidence, actual legacy loop + serializer, no sockets."""
import json
import socket
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch

from openpilot.tools.tests import test_q8b_assistant_fields as speed_cases

MS = 1_000_000
HEARTBEAT = b'{"resp":"heartbeat","device":"app","ip":"127.0.0.1","port":4212}'


def lane(**fields):
  return json.dumps(dict(resp='lane', port=4212, **fields)).encode()


def observer():
  from openpilot.selfdrive.experience.assistant.q8b_lane import LaneObserver
  return LaneObserver('fixture', 'boot1', ttl_ns=100*MS, source_kind='synthetic')


class LaneObservations(unittest.TestCase):
  def test_independent_edges_and_recovery(self):
    for first, second in [('left', 'right'), ('right', 'left')]:
      with self.subTest(first=first):
        o = observer()
        def feed(t, seq, values):
          return o.receive(lane(index=seq, **{k+'_lane': v for k, v in values.items()}), t*MS,
                           epoch='boot1', evidence={k: ('RAW', t*MS) for k in values})
        self.assertEqual(o.snapshot(0)[first].reason, 'unseen')
        feed(10, 1, {first: 0, second: 1})
        feed(90, 2, {first: 1})
        self.assertTrue(o.snapshot(110*MS-1)[second].valid)
        a = o.snapshot(110*MS)
        self.assertEqual((a[first].valid, a[second].reason), (True, 'stale'))
        self.assertEqual(a[second].stamp.received_mono_ns, 10*MS)
        self.assertEqual(feed(111, 2, {second: 0}), 'duplicate_sequence')
        self.assertEqual(feed(112, 1, {second: 0}), 'regressed_sequence')
        self.assertEqual(o.receive(HEARTBEAT, 113*MS, epoch='boot1'), 'heartbeat')
        self.assertEqual(a, o.snapshot(114*MS))
        feed(115, 3, {second: 0})
        self.assertEqual(o.snapshot(115*MS)[second].value.raw, 0)
        self.assertFalse(o.snapshot(190*MS)[first].valid)
        self.assertFalse(any(v.valid for v in o.snapshot(215*MS).values()))
        feed(220, 4, {first: 1, second: 0})
        self.assertTrue(all(v.valid for v in o.snapshot(220*MS).values()))

  def test_cached_and_unstamped_are_not_live(self):
    o = observer()
    o.receive(lane(left_lane=-1, right_lane=0), 10, epoch='boot1')
    a = o.snapshot(11)
    self.assertEqual((a['left'].value.raw, a['left'].reason), (-1, 'unknown_code'))
    self.assertEqual((a['right'].value.raw, a['right'].reason), (0, 'producer_time_missing'))
    self.assertIsNone(a['right'].stamp.source_time_ns)
    for tag in ('CACHED', 'EXPIRED'):
      o.receive(lane(left_lane=1), 30, epoch='boot1', evidence={'left': (tag, 10)})
      self.assertEqual(o.snapshot(31)['left'].reason, tag.lower())
      self.assertFalse(o.snapshot(31)['left'].valid)
    o.receive(lane(right_lane=2), 33, epoch='boot1', evidence={'right': ('RAW', 31)})
    self.assertEqual(o.snapshot(33)['right'].reason, 'unknown_code')

  def test_reject_unusable_evidence_without_refresh(self):
    o = observer()
    def send(t, idx, producer, **extra):
      return o.receive(lane(index=idx, left_lane=1), t, evidence={'left': ('RAW', producer)}, **extra)
    send(30, 1, 20, epoch='boot1')
    prior = o.snapshot(30)
    for change in (dict(epoch='boot2'), dict(epoch='boot1', domain='wall')):
      self.assertEqual(send(31, 2, 21, **change), 'clock_mismatch')
    for t, prod in ((31, 20), (31, 19), (31, 32), (29, 22), (31, True), (31, 0)):
      self.assertNotEqual(send(t, 2, prod, epoch='boot1'), 'accepted')
    for raw, reason in ((b'{', 'malformed_json'), (b'{"resp":"lane","left_lane":1,"left_lane":0}', 'duplicate_json_key'),
                        (lane(index=2, left_lane=True), 'invalid_code'), (lane(index=2, left_lane=256), 'invalid_code'),
                        (lane(index=-1, right_lane=1), 'invalid_sequence'), (lane(right_lane=1), 'missing_sequence'),
                        (lane(), 'missing_side_or_evidence_mismatch'), (lane(cmd='x', left_lane=1), 'not_lane_evidence')):
      self.assertEqual(o.receive(raw, 32, epoch='boot1'), reason)
    self.assertEqual(prior, o.snapshot(33))
    self.assertEqual(send(34, 2, 33, epoch='boot1'), 'accepted')
    self.assertFalse(o.snapshot(32)['left'].valid)
    self.assertEqual(o.snapshot(33+100*MS)['left'].reason, 'stale')

  def test_bad_second_side_does_not_commit_first(self):
    o = observer()
    for value in (0, True, -1):
      self.assertEqual(o.receive(lane(left_lane=1, right_lane=0, index=0), 10, epoch='boot1',
                         evidence={'left': ('RAW', 9), 'right': ('RAW', value)}), 'invalid_source_time')
      self.assertTrue(all(v.reason == 'unseen' for v in o.snapshot(10).values()))
    self.assertEqual(o.receive(lane(index=0, left_lane=1), 10, epoch='boot1', evidence={'left': ('RAW', 9)}), 'accepted')


class LegacyLane(unittest.TestCase):
  """Same reference output on baseline and candidate. No observer import here."""
  def setUp(self):
    case = speed_cases.AssistantFields()
    self.addCleanup(case.doCleanups)
    case.setUp()
    self.case, self.nav = case, case.nav
    self.now = case.now
    self.nav.runtime = replace(self.nav.runtime, monotonic=lambda: self.now / 1e9)
    case.params.values.update(LidarBsdDelayTime=b'10', LaneLineDelayTime=b'2')
    self.nav.update_param()

  def wire(self, data, *, gap=None):
    # One synchronous pass through the real receive method, then a controlled timeout.
    nav = self.nav
    nav.stop_event.clear()
    sock = MagicMock()
    sock.__enter__.return_value = sock
    sock.getsockname.return_value = ('127.0.0.1', 4213)
    events = [data]
    def recv(_):
      if events:
        self.case.now = self.now
        if gap is None:
          nav.stop_event.set()
        return events.pop(), ('127.0.0.1', 4212)
      nav.stop_event.set()
      self.now += gap
      self.case.now = self.now
      raise socket.timeout()
    sock.recvfrom.side_effect = recv
    with patch.object(nav, '_socket', return_value=sock):
      nav._lane_recv_thread()
    nav.stop_event.clear()
    self.assertEqual(sock.sendto.call_count, 1)
    self.assertEqual(sock.recvfrom.call_count, 1 if gap is None else 2)

  def publish(self):
    from openpilot.selfdrive.controls.lib.desire_helper import amap_side_flags
    nav = self.nav
    nav.solid_line_blind()
    with patch.object(nav.pm, 'send', wraps=nav.pm.send) as send:
      nav.public_amap_navi()
    send.assert_called_once()
    topic, msg = send.call_args.args
    self.assertEqual(topic, 'amapNavi')
    a = msg.amapNavi
    row = (a.leftLine, a.rightLine, a.lineValid, a.leftBlind, a.rightBlind, amap_side_flags(a))
    print('LANE_TRACE', json.dumps([self.now, *row, nav.left_solid_detected_count, nav.right_solid_detected_count]))
    return row

  def test_legacy_reference(self):
    self.assertEqual((self.nav.min_object_detected_count_thr, self.nav.min_solid_detected_count_thr), (-10, -2))
    for mirrored in (False, True):
      # Compare the same sparse stream twice. These expectations characterize
      # the old consumer, not a policy that the observer should copy.
      first, second = ('right_lane', 'left_lane') if mirrored else ('left_lane', 'right_lane')
      self.nav.shared_data.lidar_lblind = not mirrored
      self.nav.shared_data.lidar_rblind = mirrored
      def check(x, y, online, a, b, sa, sb):
        expected = ((y, x, online, b, a, (False, True, sb, sa)) if mirrored else
                    (x, y, online, a, b, (True, False, sa, sb)))
        self.assertEqual(self.publish(), expected)
      self.wire(lane(index=10, left_lane=1, right_lane=1))
      check(1, 1, True, 9, 8, True, True)
      self.now += 50*MS
      self.wire(lane(index=11, **{first: -1}))
      for _ in range(10):
        check(0, 1, True, 9, 8, True, True)
        self.now += 50*MS
      check(0, 1, True, 1, 8, False, True)
      # Heartbeats still count as datagrams to the legacy loop. The side
      # observer above never treats them as new measurements.
      self.wire(HEARTBEAT, gap=2999*MS)
      check(0, 1, True, 1, 8, False, True)
      self.now = (self.now // 10**9 + 1) * 10**9
      self.wire(HEARTBEAT, gap=3000*MS)
      check(0, 0, False, 1, 8, False, False)
      self.wire(lane(index=12, **{second: 1}))
      check(0, 1, True, 1, 8, False, True)
      self.wire(lane(index=11, **{first: 1}))  # legacy accepts a regressed index
      check(1, 1, True, 9, 8, True, True)
      self.wire(lane(index=11, **{first: 0}))  # legacy also accepts a duplicate
      check(0, 1, True, 9, 8, True, True)
      self.wire(lane(index=13, left_lane=1, right_lane=1))
      check(1, 1, True, 9, 8, True, True)

  def test_joint_loss_stop_recovery(self):
    o = observer()
    for n, (dt, fields, kph, valid) in enumerate([
        (0, dict(left_lane=1, right_lane=0), 28, (True, True)),
        (105, dict(left_lane=0), None, (True, False)),
        (110, dict(right_lane=1), 0, (True, True)),
        (220, dict(left_lane=1, right_lane=1), 36, (True, True))]):
      self.now = self.case.now = 4_000_000_000 + dt*MS
      if kph is not None:
        self.case.feed({28:7.77, 0:0, 36:10}[kph], ego=0 if kph == 0 else 7.)
      data = lane(index=n, **fields)
      self.wire(data)
      legacy = self.publish()
      self.assertEqual(o.receive(data, self.now, epoch='boot1', evidence={
        k.split('_')[0]: ('RAW', self.now) for k in fields}), 'accepted')
      states = o.snapshot(self.now)
      self.assertEqual(tuple(states[k].valid for k in ('left', 'right')), valid)
      self.assertEqual(legacy[:2], ((1,0), (0,0), (0,1), (1,1))[n])
      for packet in self.case.packets():
        if kph is None:
          self.case.assertUnavailable(packet, 'stale')
        else:
          self.assertEqual(packet['v_ego_kph'], kph)
