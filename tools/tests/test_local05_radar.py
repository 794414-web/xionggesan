"""Isolated Q8B only. Synthetic RX, real parser/gates; no services, Car.__init__ or physical publisher."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cereal import car, messaging
from opendbc.car.neta import radar_interface, values
from openpilot.selfdrive.car import card
from openpilot.selfdrive.controls import radard


T0 = 10_000_000_000
STEP = 50_000_000


def params(unavailable=False):
  return car.CarParams.new_message(carFingerprint='NETA_L_ARS513', radarUnavailable=unavailable,
                                   radarTimeStep=0.05, radarDelay=0.)


def interface(cp, offset=0):
  with patch.object(values, 'neta_bus_offset', return_value=offset), patch.object(values, 'read_text_quiet', return_value=None):
    return radar_interface.RadarInterface(cp)


def cycle(counter, count=0, task=True):
  # ARS513 DBC: 32-byte OD header, 20 empty 64-byte slot pairs, 32-byte trigger.
  header = bytearray(32)
  header[14:16] = counter.to_bytes(2, 'big')
  header[16] = (count << 2) | (int(task) << 1)
  return [(512, bytes(header), 1), *((a, bytes(64), 1) for a in range(513, 533)), (543, bytes(32), 1)]


class TestRadarReceive(unittest.TestCase):
  def setUp(self):
    self.ri = interface(params())
    self.ri._diagnostics_enabled = True

  def feed(self, step, frames):
    ns = T0 + step * STEP
    return self.ri.update_carrot(0., 0., ns / 1e9, [(ns, frames)])

  def test_other_source_echo_rejection_and_split_trigger(self):
    self.ri = interface(params(), offset=4)
    self.ri._diagnostics_enabled = True
    frames = [(a, data, 5) for a, data, _ in cycle(1)]
    self.assertIsNone(self.feed(0, frames[:-1] + [(543, bytes(32), i) for i in (0, 0, 1, 133)]))
    d = getattr(self.ri, 'radar_diag', None)
    self.assertIsNotNone(d, 'MISSING_RX_VS_PARSER_EVIDENCE')
    self.assertEqual((d['acan'], d['parser_bus'], d['rx_complete']), (5, 5, True))
    self.assertEqual(set(d['rx']), {0, 1, 5})
    self.assertEqual(d['rx'][0][543]['count'], 2)
    self.assertEqual(d['rx'][5][512]['count'], 1)
    self.assertEqual(d['rx'][5]['objects']['count'], 20)
    self.assertEqual((d['accepted_512'], d['accepted_543'], d['triggered'], d['rd']), (True, False, False, False))
    # Overlength frame seen on selected source but explicitly rejected by CANParser.
    self.assertIsNone(self.feed(1, [(543, bytes(65), 5)]))
    d = self.ri.radar_diag
    self.assertEqual(d['rx'][5][543]['max_len'], 65)
    self.assertFalse(d['accepted_543'])
    self.assertIsNone(self.feed(2, frames[-1:]))
    d = self.ri.radar_diag
    self.assertEqual((d['accepted_512'], d['header'], d['accepted_543'], d['triggered']), (False, True, True, True))
    self.assertTrue(d['rd'] and d['init_pending'] and self.ri.init_done)
    self.assertTrue(d['bad_span'])  # 100 ms > the 50 ms OD period.
    self.assertIsNone(self.ri.update([]))
    self.assertEqual(self.ri.radar_diag['rx'], {})
    self.assertFalse(self.ri.radar_diag['triggered'])
    self.assertNotIn('bad_span', self.ri.radar_diag)

  def test_collapsed_trigger_missing_header_task_and_counter(self):
    self.assertIsNone(self.feed(0, cycle(0)))
    frames = cycle(1)
    self.assertTrue(self.feed(1, frames + frames[-1:]).errors.canError)
    d = self.ri.radar_diag
    self.assertEqual((d['rx'][1][543]['count'], d['accepted_543'], d['ambiguous']), (2, True, True))
    self.assertTrue(self.feed(2, frames[1:]).errors.canError)
    self.assertFalse(self.ri.radar_diag['header'])
    self.assertTrue(self.feed(3, cycle(3, task=False)).errors.radarUnavailableTemporary)
    self.assertFalse(self.ri.radar_diag['task_valid'])
    self.assertFalse(self.feed(4, cycle(4)).errors.canError)
    self.assertTrue(self.feed(5, cycle(4)).errors.canError)
    self.assertTrue(self.ri.radar_diag['repeated_cycle'])

  def test_rejections_survive_clear_without_identifiers(self):
    self.assertIsNone(self.feed(0, cycle(0)))
    frames = cycle(1, count=3)
    data = bytearray(64)
    # Two front-facing slots, same synthetic ID (not stored in diagnostics).
    data[:2] = ((2024 << 4) | 8).to_bytes(2, 'big')
    data[4:6] = ((2047 << 4) | 8).to_bytes(2, 'big')
    data[18], data[57] = 2, 12
    for i in (7, 15):
      frames[i] = (512 + i, bytes(data), 1)
    rr = self.feed(1, frames)
    self.assertTrue(rr.errors.canError)
    self.assertEqual(len(rr.points), 0)
    d = self.ri.radar_diag
    self.assertEqual((d['header_count'], d['populated'], d['kept'], d['duplicate']), (3, 2, 2, True))
    self.assertNotIn('filtered_ids', d)
    frames[1] = (513, bytes(48), 1)
    self.assertTrue(self.feed(2, frames).errors.canError)
    self.assertTrue(self.ri.radar_diag['bad_size'])
    self.assertNotIn('populated', self.ri.radar_diag)

  def test_disabled_partial_and_diagnostic_exception(self):
    ri = interface(params())
    self.assertFalse(ri.update([(T0, cycle(0))]).errors.canError)
    self.assertIsNone(ri.radar_diag)
    ri._diagnostics_enabled = True
    rx = [(111, bytes(8), 0)] * 5000 + cycle(1)
    self.assertFalse(ri.update([(T0 + STEP, rx)]).errors.canError)
    self.assertFalse(ri.radar_diag['rx_complete'])
    self.assertTrue(ri.radar_diag['accepted_543'])
    with patch.object(radar_interface, '_radar_rx', side_effect=RuntimeError):
      self.assertFalse(ri.update([(T0 + 2 * STEP, cycle(2))]).errors.canError)
    self.assertIsNone(ri.radar_diag)
    ri._diagnostics_enabled = False
    self.assertIsNone(ri.update([]))
    self.assertIsNone(ri.radar_diag)

  def test_fallback_receives_but_never_claims_a_parser_trigger(self):
    self.ri = interface(params(unavailable=True))
    self.ri._diagnostics_enabled = True
    for frame in range(1, 11):
      rr = self.feed(frame, cycle(frame))
      d = getattr(self.ri, 'radar_diag', None)
      self.assertIsNotNone(d, 'FALLBACK_MUST_NOT_BE_SENSOR_EVIDENCE')
      self.assertEqual((d['fallback'], d['fallback_frame'], d['parser_bus']), (True, frame, None))
      self.assertEqual((d['triggered'], d['accepted_543'], d['rd']), (None, None, frame in (5, 10)))
      self.assertEqual(d['init_pending'], frame <= 5)
      self.assertEqual(rr is None, frame < 10)
    self.assertEqual(len(rr.points), 0)
    self.assertFalse(any(rr.errors.to_dict().values()))


class TestCard(unittest.TestCase):
  def setUp(self):
    # Use the real receive deserializer, update_carrot and publish method, never Car() or step().
    c = self.c = card.Car.__new__(card.Car)
    c.CP = params()
    c.RI = interface(c.CP)
    c.RI._diagnostics_enabled = True
    c._diagnostics_enabled = True
    c.CI = SimpleNamespace(update=lambda _: car.CarState.new_message(canValid=True), CS=SimpleNamespace())
    with patch.object(messaging, 'Poller'), patch.object(messaging, 'sub_sock'):
      c.sm = messaging.SubMaster(['carControl'])
    c.sm.frame = 0
    c.can_sock = object()
    c.can_rcv_cum_timeout_counter = 0
    c.is_metric = True
    c.v_cruise_helper = SimpleNamespace(update_v_cruise=Mock(), _paddle_decel_active=False, v_cruise_kph=0.,
                                        v_cruise_cluster_kph=0., log='', _soft_hold_active=0, _activate_cruise=0,
                                        _lat_enabled=False, useLaneLineSpeedApply=0., carrot_cruise_active=False)
    c.pm = Mock(spec_set=['send'])
    c.rk = SimpleNamespace(remaining=0.)
    c.last_actuators_output = car.CarControl.Actuators.new_message()

  def tick(self, step, frames):
    c = self.c
    ns = T0 + step * STEP
    batch = []
    if frames:
      msg = messaging.new_message('can', len(frames), valid=True, logMonoTime=ns)
      for dst, (addr, data, src) in zip(msg.can, frames, strict=True):
        dst.address, dst.dat, dst.src = addr, data, src
      batch.append(msg.to_bytes())
    with patch.object(messaging, 'drain_sock_raw', return_value=batch), \
         patch.object(c.sm, 'update', side_effect=lambda _: c.sm.update_msgs(ns / 1e9, [])):
      cs, rr = c.state_update()
    c.pm.send.reset_mock()
    c.state_publish(cs, rr)
    expected = ['carOutput', 'carState'] + ([] if rr is None else ['liveTracks'])
    self.assertEqual([call.args[0] for call in c.pm.send.call_args_list], expected)
    return rr

  def test_no_rd_then_initialization_then_invalid_and_valid_publications(self):
    c = self.c
    self.assertIsNone(self.tick(0, []))
    u = getattr(c, 'radar_update_diag', None)
    self.assertIsNotNone(u, 'CARD_RD_PUBLICATION_BOUNDARY_MISSING')
    self.assertEqual((u['can_events'], u['rd'], u['init_done']), (0, False, False))
    self.assertEqual(c.radar_publish_diag['send'], 'not_attempted')
    self.assertIsNone(self.tick(1, cycle(1)))
    self.assertTrue(c.RI.radar_diag['rd'])
    self.assertTrue(c.radar_update_diag['init_done'])
    self.assertFalse(c.radar_update_diag['rd'])
    self.assertIsNone(c.radar_publish_diag['valid'])
    for i, count in ((2, 1), (3, 0)):
      self.assertIsNotNone(self.tick(i, cycle(i, count)))
      msg = c.pm.send.call_args.args[1]
      d = c.radar_publish_diag
      self.assertEqual(d['frame'], c.radar_update_diag['frame'])
      self.assertEqual((d['send'], d['valid'], d['log_ns']), ('returned', count == 0, msg.logMonoTime))
      self.assertEqual(d['errors']['canError'], bool(count))
      self.assertEqual(msg.valid, count == 0)
    self.assertIsNone(self.tick(4, []))
    self.assertEqual(c.radar_publish_diag['send'], 'not_attempted')
    self.assertIsNone(c.radar_publish_diag['log_ns'])

  def test_send_error_not_swallowed_or_reported_as_returned(self):
    def fail_tracks(service, msg):
      if service == 'liveTracks':
        raise OSError('synthetic failure')

    self.assertIsNone(self.tick(0, cycle(0)))
    self.c.pm.send.side_effect = fail_tracks
    with self.assertRaisesRegex(OSError, 'synthetic failure'):
      self.tick(1, cycle(1))
    self.assertEqual(self.c.radar_publish_diag['send'], 'calling')

  def test_unavailable_empty_valid_is_not_an_observation(self):
    self.c.CP = params(unavailable=True)
    self.c.RI = interface(self.c.CP)
    for i in range(9):
      self.assertIsNone(self.tick(i, []))
    self.assertEqual(len(self.tick(9, []).points), 0)
    self.assertTrue(self.c.radar_update_diag['unavailable'])
    self.assertTrue(self.c.radar_publish_diag['valid'])
    self.c._diagnostics_enabled = False
    self.tick(10, [])
    self.assertIsNone(self.c.radar_update_diag)
    self.assertIsNone(self.c.radar_publish_diag)


class TestRadarInputs(unittest.TestCase):
  def setUp(self):
    with patch.object(messaging, 'Poller'), patch.object(messaging, 'sub_sock'):
      self.sm = messaging.SubMaster(['modelV2', 'carState', 'liveTracks'], poll='modelV2')
    self.sm.simulation = False
    self.rd = self.make_rd(params())
    self.rd._diagnostics_enabled = True

  @staticmethod
  def make_rd(cp):
    store = SimpleNamespace(get_int={'EnableRadarTracks': 1, 'EnableCornerRadar': 0}.__getitem__,
                            get_float={'RadarLatFactor': 0., 'RadarReactionFactor': 100.}.__getitem__)
    with patch.object(radard, 'Params', return_value=store):
      return radard.RadarD.from_car_params(cp)

  def tick(self, step, *, tracks=True, age=0, error=False, car_valid=True, car_state=True, model=True):
    ns = T0 + step * STEP
    events = []
    if model:
      events.append(messaging.new_message('modelV2', valid=True, logMonoTime=ns))
    if car_state:
      events.append(messaging.new_message('carState', valid=car_valid, logMonoTime=ns))
    if tracks:
      msg = messaging.new_message('liveTracks', valid=not error, logMonoTime=ns - age)
      msg.liveTracks.errors.canError = error
      events.append(msg)
    self.sm.update_msgs(ns / 1e9, [e.as_reader() for e in events])
    with patch.object(radard, 'time', SimpleNamespace(monotonic_ns=lambda: ns)):
      self.rd.update(self.sm, self.sm['liveTracks'])
    out = Mock(spec_set=['send'])
    self.rd.publish(out)
    out.send.assert_called_once()
    name, event = out.send.call_args.args
    self.assertEqual(name, 'radarState')
    return event.valid

  def test_missing_then_frequency_then_healthy_then_cached(self):
    self.assertFalse(self.tick(0, tracks=False))
    d = getattr(self.rd, 'input_diag', None)
    self.assertIsNotNone(d, 'RADARD_UNSEEN_NOT_ZERO_AGE')
    source = d['sources']['liveTracks']
    self.assertEqual((source['seen'], source['log_ns'], source['recv_s']), (False, None, None))
    self.assertIsNone(d['age_ns'])
    self.assertIsNone(d['errors'])
    self.assertFalse(self.tick(1))
    d = self.rd.input_diag
    self.assertTrue(d['source_ok'])
    self.assertFalse(d['sources']['liveTracks']['freq_ok'])
    self.assertFalse(d['checks_ok'])
    self.assertTrue(self.tick(2))
    self.assertTrue(self.tick(3, tracks=False, model=False))
    d = self.rd.input_diag
    self.assertFalse(d['sources']['modelV2']['updated'])
    self.assertFalse(d['sources']['liveTracks']['updated'])
    self.assertEqual((d['age_ns'], d['use_batch'], d['state_valid']), (STEP, False, True))

  def test_same_stamp_future_expiry_invalid_and_missing_car_state(self):
    self.tick(0)
    self.assertTrue(self.tick(1))
    for step, age in ((2, STEP), (3, -1), (4, 500_000_000)):
      self.assertFalse(self.tick(step, age=age))
      d = self.rd.input_diag
      self.assertTrue(d['checks_ok'])
      self.assertEqual((d['previous_ns'], d['age_ns'], d['in_time']), (T0 + STEP, age, step == 2))
      self.assertFalse(d['source_ok'])
    self.assertFalse(self.tick(5, error=True))
    self.assertTrue(self.rd.input_diag['errors']['canError'])
    self.assertFalse(self.tick(6, car_valid=False))
    self.assertTrue(self.rd.input_diag['source_ok'])
    self.assertFalse(self.rd.input_diag['sources']['carState']['valid'])
    self.assertFalse(self.tick(9, car_state=False))
    self.assertFalse(self.rd.input_diag['sources']['carState']['alive'])

  def test_non_strict_and_capture_failure_do_not_invent_a_gate(self):
    self.rd = self.make_rd(params(unavailable=True))
    self.assertFalse(self.tick(0))
    self.assertIsNone(self.rd.input_diag)
    self.rd._diagnostics_enabled = True
    self.assertTrue(self.tick(1, age=500_000_000))
    d = self.rd.input_diag
    self.assertFalse(d['strict'])
    self.assertEqual((d['source_ok'], d['in_time'], d['age_ns']), (None, None, None))
    with patch.object(self.sm, 'recv_time', None):
      self.rd.update(self.sm, self.sm['liveTracks'])
    self.assertTrue(self.rd.radar_state_valid)
    self.assertIsNone(self.rd.input_diag)
