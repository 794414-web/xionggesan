"""Q8B isolated tests only. No service, socket, disk fixtures, or Params."""
from dataclasses import replace
import unittest

from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.perception.q8b_display import display, navigation


class DisplayTests(unittest.TestCase):
  def setUp(self):
    self.origin = SourceStamp('display', 'synthetic', 'monotonic', 1000, 1020, 4, 'A')
    self.clock = dict(now_ns=1099, ttl_ns=100, domain='monotonic', epoch='A')
    self.zero = ['0'] * 14
    self.lane = ['1', '1', '0', '101', '1.00', '2', '3', '4', '0', '0', '2', '49', '3', '50']
    self.packet = dict(kind='lanes', closed=True, records=[self.lane] + [self.zero] * 7, unparsed_tail='')

  def test_first_point_not_end_point_and_no_live_eligibility(self):
    result = display(self.packet, self.origin, **self.clock)
    self.assertFalse(result.valid)
    self.assertEqual(result.stamp, self.origin)
    self.assertEqual(result.value.shape, 'nonzero_slots')
    self.assertEqual(result.value.zero_slots, 7)
    self.assertEqual(result.value.curve_errors, ((0, 0.0, 92.0),))
    self.lane[4] = '999'
    self.assertEqual(result.value.rows[0][4], '1.00')

  def test_truncation_zero_empty_and_recovery(self):
    for kind, width in [('sobjs', 5), ('dobjs', 12), ('SRLineObj', 3)]:
      packet = dict(kind=kind, closed=True, records=[['0'] * width])
      self.assertEqual(display(packet, self.origin, **self.clock).value.shape, 'all_zero_slots')
      for patch in [{'closed': False}, {'unparsed_tail': '1,2'}]:
        broken = display(dict(packet, **patch), self.origin, **self.clock)
        self.assertIsNone(broken.value)
        self.assertEqual(broken.reason, 'truncated')
      empty = display(dict(packet, records=[]), self.origin, **self.clock)
      self.assertEqual(empty.value.shape, 'empty_list')
      self.assertFalse(empty.valid)
      self.assertEqual(display(dict(packet, records=[['1'] * width]), self.origin, **self.clock).value.shape,
                       'nonzero_slots')

  def test_bad_values_do_not_become_detections(self):
    for x in [True, 'NaN', 'inf', '1e900', '1_23', '', 'road', '1' * 100, None]:
      self.lane[4] = x
      self.assertIsNone(display(self.packet, self.origin, **self.clock).value)
    for rows in [None, [self.zero], [], [['1']] * 8, [self.zero] * 300]:
      self.assertIsNone(display(dict(self.packet, records=rows), self.origin, **self.clock).value)

  def test_clock_boundary_and_new_input(self):
    for patch, reason in [({'source_time_ns': None}, 'unknown_time'), ({'source_time_ns': 0}, 'unknown_time'),
                          ({'epoch_id': 'B'}, 'clock_mismatch'), ({'clock_domain': 'wall'}, 'clock_mismatch'),
                          ({'source_time_ns': 1100}, 'unknown_time'), ({'received_mono_ns': 900}, 'unknown_time')]:
      result = display(self.packet, replace(self.origin, **patch), **self.clock)
      self.assertEqual(result.reason, reason)
      self.assertIsNone(result.value)
    later = dict(self.clock, now_ns=1100)
    self.assertEqual(display(self.packet, self.origin, **later).reason, 'stale')
    new = replace(self.origin, source_time_ns=1050, received_mono_ns=1080, sequence=5)
    self.assertIsNotNone(display(self.packet, new, **later).value)
    self.assertIsNone(display(self.packet, new, **dict(later, ttl_ns=False)).value)

  def test_navigation_distinguishes_absent_zero_and_incomplete(self):
    raw = dict(nTBTDist=0, nTBTTurnType=2, szPosRoadName='DO_NOT_RETURN', vpPosPointLat=55.5)
    result = navigation(raw, self.origin, **self.clock)
    self.assertFalse(result.valid)
    self.assertEqual(result.reason, 'missing_limit')
    self.assertIsNone(result.value.limit_raw)
    self.assertNotIn('DO_NOT_RETURN', repr(result))
    self.assertNotIn('55.5', repr(result))
    for limit in [False, '0', None, -8, 10**20]:
      self.assertIsNone(navigation(dict(raw, nRoadLimitSpeed=limit), self.origin, **self.clock).value)
    for limit in (0, 120, 820):
      o = navigation(dict(raw, nRoadLimitSpeed=limit), self.origin, **self.clock)
      self.assertEqual((o.value.distance_raw, o.value.limit_raw), (0, limit))
      self.assertFalse(o.valid)
    self.assertIsNone(navigation({'nTBTDist': 1}, self.origin, **self.clock).value)
    self.assertIsNone(navigation(raw, self.origin, **dict(self.clock, now_ns=1101)).value)
    self.assertEqual(navigation({}, self.origin, event='end', **self.clock).reason, 'end')
    self.assertIsNone(navigation(raw, self.origin, event='reroute', **self.clock).value)
    self.assertEqual(navigation(raw, self.origin, **self.clock).value.turn_raw, 2)
