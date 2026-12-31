"""Q8B-only draft: slot-level evidence, not a RadarInterface integration test."""
from dataclasses import replace
import unittest

from openpilot.selfdrive.experience.perception.q8b_ids import Slot, inspect_cycle, unique_slot_changes


class TestQ8BIds(unittest.TestCase):
  def setUp(self):
    # eb8a77 cycle 3, only the two colliding slots, not the whole recorded cycle.
    self.a = Slot(12, 12, 1, 77.0875, -2.975, life=1015, ground_vx=0.)
    self.b = Slot(28, 12, 2, 56.35, -3.15, life=1089, ground_vx=0.)

  def test_distinct_positions_survive_with_unknown_dyn(self):
    report = inspect_cycle((self.a, self.b), upstream_ok=True, header_count=2)
    self.assertEqual(report.raw, ((12, 12, 28),))
    self.assertEqual(report.lower, report.raw)
    self.assertEqual(report.upper, report.raw)
    self.assertIs(report.count_mismatch, False)
    self.assertIs(report.filtered_conflict, True)
    self.assertIsNone(report.relative_vx[0])

  def test_eb8a77_cycle_7328_only_one_survives(self):
    a = Slot(12, 12, 2, 47.5125, .525, life=31, ground_vx=0.)
    b = Slot(28, 12, 2, -.0875, 4.2, life=96, ground_vx=-.125)
    report = inspect_cycle((a, b), upstream_ok=True, header_count=2, delayed_ego_vx=5.)
    self.assertEqual(report.raw, ((12, 12, 28),))
    self.assertEqual(report.survival, (True, False))
    self.assertEqual(report.relative_vx, (-5., None))
    self.assertIs(report.count_mismatch, False)  # populated, not retained
    self.assertIs(report.filtered_conflict, False)

  def test_strict_limits_and_unknown_not_stationary(self):
    for x, y in ((250., 0.), (30., 5.), (30., -5.)):
      other = replace(self.b, x=x, y=y)
      for dyn, expected in ((None, None), (1, False), (5, False), (0, True)):
        with self.subTest(x=x, y=y, dyn=dyn):
          result = inspect_cycle((self.a, replace(other, dyn=dyn)), header_count=2, upstream_ok=True)
          self.assertIs(result.filtered_conflict, expected)
    result = inspect_cycle((self.a, replace(self.b, x=.2)), header_count=2, upstream_ok=True)
    self.assertIs(result.filtered_conflict, False)

  def test_missing_frame_and_unconfirmed_upstream(self):
    for gate in (False, None):
      r = inspect_cycle((self.a,), upstream_ok=gate, header_count=2)
      self.assertIsNone(r.count_mismatch)
      self.assertIsNone(r.filtered_conflict)
      self.assertIs(r.upstream_ok, gate)

  def test_bad_count_is_not_a_collision(self):
    r = inspect_cycle((self.a, replace(self.b, state=0)), upstream_ok=True, header_count=2)
    self.assertIs(r.count_mismatch, True)
    self.assertIs(r.filtered_conflict, False)
    self.assertEqual(r.populated, 1)
    self.assertIsNone(inspect_cycle((self.a,), upstream_ok=True, header_count=None).count_mismatch)

  def test_cross_cycle_unique_id_is_not_identity(self):
    def one(*slots):
      return inspect_cycle(slots, upstream_ok=True, header_count=len(slots))
    a, b, ambiguous = one(self.a), one(self.b), one(self.a, self.b)
    self.assertEqual(unique_slot_changes(a, b, comparable=True), ((12, 12, 28),))
    self.assertEqual(unique_slot_changes(ambiguous, b, comparable=True), ())
    self.assertIsNone(unique_slot_changes(a, b, comparable=False))

  def test_reject_malformed_slot_data(self):
    for bad in (replace(self.a, index=40), replace(self.b, track_id=True), replace(self.b, x=float('nan')),
                replace(self.b, dyn=8), replace(self.b, state=-1), self.a):
      with self.assertRaises(ValueError):
        inspect_cycle((self.a, bad), upstream_ok=True, header_count=2)

  def test_id_zero_and_predicted_slot_count(self):
    r = inspect_cycle((replace(self.a, track_id=0), replace(self.b, state=3, track_id=0)),
                      upstream_ok=True, header_count=2)
    self.assertEqual(r.lower, ((0, 12, 28),))
