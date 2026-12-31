"""Q8B isolated unittest draft; no services, sockets, params, replay or hardware."""
from dataclasses import replace
from math import pi
import unittest

from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.motion.q8b_axes import inspect_yaw_pair


class YawPairTests(unittest.TestCase):
  def setUp(self):
    self.acu = SourceStamp('ACU', 'vehicle_can', 'boottime', 900_000_000, epoch_id='A')
    self.pose = SourceStamp('livePose', 'synthetic', 'boottime', 925_000_000, epoch_id='A')
    self.inputs = dict(acu=self.acu, pose=self.pose, now_ns=1_000_000_000, epoch='A',
                       max_age_ns=100_000_000, max_skew_ns=25_000_000, yaw=90.0, unit='deg/s',
                       frame='device', xyz_rad_s=(-pi/2, 0, pi/2), pose_valid=True,
                       bit=1, polarity_known=True, calibrated=True)

  def test_dbc_conversion_keeps_xyz_and_reports_delta_without_promoting_source(self):
    result = inspect_yaw_pair(**self.inputs)
    self.assertEqual(result.reason, 'diagnostic_only')
    self.assertEqual(result.delta_ns, 25_000_000)
    self.assertAlmostEqual(result.acu_rad_s, pi/2)
    self.assertEqual(result.axis_minus_yaw_rad_s, (-pi, -pi/2, 0.0))
    self.assertIs(result.fusion_eligible, False)
    result = inspect_yaw_pair(**dict(self.inputs, yaw=0, unit='rad/s', xyz_rad_s=(0, 0, 0)))
    self.assertEqual(result.axis_minus_yaw_rad_s, (0, 0, 0))
    self.assertEqual(inspect_yaw_pair(**dict(self.inputs, yaw=-0.125, unit='rad/s')).acu_rad_s, -0.125)

  def test_clock_and_age_are_applied_to_both_sources(self):
    for key, stamp in [('pose', self.pose), ('acu', self.acu)]:
      for change in [dict(source_time_ns=None, received_mono_ns=999_999_999), dict(source_time_ns=0),
                     dict(source_time_ns=899_999_999), dict(source_time_ns=1_000_000_001),
                     dict(clock_domain='monotonic'), dict(epoch_id='B'), dict(epoch_id='')]:
        with self.subTest(key=key, change=change):
          result = inspect_yaw_pair(**{**self.inputs, key:replace(stamp, **change)})
          self.assertIsNone(result.axis_minus_yaw_rad_s)
          self.assertIs(result.fusion_eligible, False)
    result = inspect_yaw_pair(**dict(self.inputs, pose=replace(self.pose, source_time_ns=925_000_001)))
    self.assertEqual(result.reason, 'skew')
    self.assertIsNone(result.axis_minus_yaw_rad_s)

  def test_missing_unknown_and_nonfinite_are_not_zero(self):
    for change in [dict(bit=None), dict(bit=0), dict(polarity_known=False), dict(calibrated=None),
                   dict(pose_valid=False), dict(frame='display'), dict(unit='unknown'), dict(yaw=True),
                   dict(yaw=float('nan')), dict(xyz_rad_s=()), dict(xyz_rad_s=(0, None, 0)),
                   dict(xyz_rad_s=(float('inf'), 1, 2)), dict(xyz_rad_s=(True, 0, 1)),
                   dict(max_age_ns=-1), dict(max_skew_ns=True), dict(epoch='')]:
      with self.subTest(change=change):
        result = inspect_yaw_pair(**dict(self.inputs, **change))
        self.assertIsNone(result.axis_minus_yaw_rad_s)
        self.assertNotEqual(result.reason, 'diagnostic_only')
        self.assertIs(result.fusion_eligible, False)
