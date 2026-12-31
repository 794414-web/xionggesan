#!/usr/bin/env python3
"""Pure diagnostic unit and unknown-state contracts; no native CAN/Panda IO."""
import math
from pathlib import Path
import unittest

from openpilot.selfdrive.experience.motion.vehicle_observations import yaw_rate_diagnostic


class YawRateDiagnosticTests(unittest.TestCase):
  def test_declared_dbc_deg_per_second_has_separate_radian_view(self):
    view = yaw_rate_diagnostic(10.0)
    self.assertEqual(view.raw_value, 10.0)
    self.assertEqual(view.raw_unit, 'deg/s')
    self.assertAlmostEqual(view.radians_per_second, 0.1745329252, places=10)
    self.assertEqual(view.validity, 'unknown')
    self.assertEqual(view.axis_status, 'unknown')
    self.assertIsNone(view.calibration_valid)
    self.assertIsNone(view.source_age_s)
    self.assertFalse(view.fusion_eligible)
    self.assertEqual(view.reason, 'validity_unknown')

  def test_valid_bit_polarity_axis_calibration_and_age_remain_independent(self):
    view = yaw_rate_diagnostic(10.0, dbc_valid_bit=1,
      validity_polarity_known=True, axis='vehicle_z', axis_known=True,
      calibration_valid=True, source_time_ns=1_000_000_000,
      now_boottime_ns=1_100_000_000, source_epoch_id='boot/a',
      current_epoch_id='boot/a')
    self.assertEqual(view.validity, 'valid')
    self.assertEqual(view.axis_status, 'known')
    self.assertEqual(view.source_age_s, 0.1)
    self.assertFalse(view.fusion_eligible, 'this record is diagnostic only')
    self.assertEqual(view.reason, 'diagnostic_only')

  def test_zero_is_a_finite_value_but_missing_and_nonfinite_are_unknown(self):
    zero = yaw_rate_diagnostic(0.0)
    self.assertEqual(zero.raw_value, 0.0)
    self.assertEqual(zero.radians_per_second, 0.0)
    self.assertEqual(zero.validity, 'unknown')
    for value in (None, float('nan'), float('inf'), True, '10'):
      with self.subTest(value=value):
        view = yaw_rate_diagnostic(value)
        self.assertIsNone(view.raw_value)
        self.assertIsNone(view.radians_per_second)
        self.assertEqual(view.reason, 'raw_value_missing_or_nonfinite')

  def test_unknown_unit_is_never_silently_converted(self):
    view = yaw_rate_diagnostic(10.0, raw_unit=None)
    self.assertIsNone(view.raw_unit)
    self.assertIsNone(view.radians_per_second)
    self.assertEqual(view.reason, 'raw_unit_unknown')

  def test_zero_future_or_cross_epoch_source_time_has_unknown_age(self):
    cases = [
      dict(source_time_ns=0, now_boottime_ns=100),
      dict(source_time_ns=101, now_boottime_ns=100, source_epoch_id='boot/a', current_epoch_id='boot/a'),
      dict(source_time_ns=1, now_boottime_ns=100, source_epoch_id='boot/a', current_epoch_id='boot/b'),
      dict(source_time_ns=1, now_boottime_ns=100, source_epoch_id='boot/a', current_epoch_id=''),
    ]
    for args in cases:
      with self.subTest(args=args):
        self.assertIsNone(yaw_rate_diagnostic(10.0, **args).source_age_s)

  def test_neta_dbc_yaw_unit_and_validity_signal_are_not_promoted_to_truth(self):
    dbc = (Path(__file__).resolve().parents[2] / 'opendbc_repo' / 'opendbc' / 'dbc' /
           'neta_s_canfd.dbc').read_text(encoding='utf-8')
    self.assertIn('SG_ ACU2_VehicleDynYawRateV : 24|1@0+ (1,0) [0|1] "NoUnit"', dbc)
    self.assertIn('SG_ ACU2_VehicleDynYawRate : 39|16@0+ (0.01,-180) [-180|180] "deg/s"', dbc)
    view = yaw_rate_diagnostic(10.0, dbc_valid_bit=1,
      validity_polarity_known=False, axis_known=False, calibration_valid=None)
    self.assertEqual(view.raw_value, 10.0)
    self.assertAlmostEqual(view.radians_per_second, 0.1745329252, places=10)
    self.assertEqual(view.validity, 'unknown')
    self.assertEqual(view.axis_status, 'unknown')
    self.assertIsNone(view.calibration_valid)
    self.assertFalse(view.fusion_eligible)


if __name__ == '__main__':
  unittest.main(verbosity=2)
