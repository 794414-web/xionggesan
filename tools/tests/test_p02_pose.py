"""Q8B isolated copy only. Exercise the pose adapter and the learner's observation boundary."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def setUpModule():
  if sys.platform != 'linux' or not sys.flags.dont_write_bytecode:
    raise RuntimeError('Use the verified isolated Q8B tree with -B')


def live_pose():
  from cereal import log
  msg = log.LivePose.new_message(inputsOK=True, sensorsOK=True, posenetOK=True)
  for field, xyz, std in (('orientationNED', (0., 0., 0.), (.01, .01, .01)),
                          ('velocityDevice', (12., -3., .5), (.5, .25, .125)),
                          ('accelerationDevice', (2., -1., .25), (.25, .125, .0625)),
                          ('angularVelocityDevice', (.25, -.125, .0625), (.125, .0625, .03125))):
    m = msg.init(field)
    m.x, m.y, m.z = xyz
    m.xStd, m.yStd, m.zStd = std
    m.valid = True
  return msg


class CalibratedChannels(unittest.TestCase):
  def setUp(self):
    from openpilot.selfdrive.locationd import helpers
    self.assertEqual(Path(helpers.__file__).resolve(), ROOT / 'selfdrive/locationd/helpers.py')
    self.cal = helpers.PoseCalibrator()
    self.pose = helpers.Pose.from_live_pose(live_pose().as_reader())

  def check_vector(self, actual, expected):
    self.assertEqual(len(actual), 3)
    for v, target in zip(actual, expected, strict=True):
      self.assertAlmostEqual(float(v), target, delta=1e-6)

  def test_identity_does_not_substitute_angular_velocity_for_linear_velocity(self):
    result = self.cal.build_calibrated_pose(self.pose)
    self.check_vector(result.velocity.xyz, (12., -3., .5))
    self.check_vector(result.velocity.xyz_std, (.5, .25, .125))
    self.check_vector(result.angular_velocity.xyz, (.25, -.125, .0625))
    self.check_vector(result.angular_velocity.xyz_std, (.125, .0625, .03125))

  def test_quarter_turn_rotates_each_channel_and_its_own_uncertainty(self):
    # Synthetic basis check, not an installation angle or a change to the vehicle calibration.
    from cereal import log
    self.cal.feed_live_calib(log.LiveCalibrationData.new_message(rpyCalib=[0., 0., math.pi/2], calStatus='calibrated'))
    result = self.cal.build_calibrated_pose(self.pose)
    self.check_vector(result.velocity.xyz, (-3., -12., .5))
    self.check_vector(result.velocity.xyz_std, (.25, .5, .125))
    self.check_vector(result.angular_velocity.xyz, (-.125, -.25, .0625))
    self.check_vector(result.angular_velocity.xyz_std, (.0625, .125, .03125))
    self.check_vector(result.acceleration.xyz, (-1., -2., .25))
    self.check_vector(result.acceleration.xyz_std, (.125, .25, .0625))

  def test_changing_only_angular_rate_preserves_linear_motion(self):
    self.pose.angular_velocity.xyz[:] = 0.
    self.pose.angular_velocity.xyz_std[:] = 0.
    result = self.cal.build_calibrated_pose(self.pose)
    self.check_vector(result.velocity.xyz, (12., -3., .5))
    self.check_vector(result.velocity.xyz_std, (.5, .25, .125))
    self.check_vector(result.angular_velocity.xyz, (0., 0., 0.))


class LearnerBoundary(unittest.TestCase):
  def setUp(self):
    from openpilot.selfdrive.locationd import paramsd
    self.assertEqual(Path(paramsd.__file__).resolve(), ROOT / 'selfdrive/locationd/paramsd.py')
    self.paramsd = paramsd

  def test_observation_uses_negative_calibrated_z_not_velocity_or_gyro_x(self):
    p = self.paramsd
    cp = SimpleNamespace(mass=1500., rotationalInertia=2400., centerToFront=1., wheelbase=2.7,
                         tireStiffnessFront=80000., tireStiffnessRear=80000., steerRatio=15.)
    # Retain real learner, messages and calibration. Stop at the filter, no EKF or Params writes.
    real = p.CarKalman
    with patch.object(p, 'CarKalman') as kf:
      kf.initial_x, kf.P_initial = real.initial_x, real.P_initial
      kf.return_value.x = real.initial_x.copy()
      learner = p.VehicleParamsLearner(cp, 15., 1., 0.)
    learner.handle_log(1., 'carState', SimpleNamespace(steeringAngleDeg=5., vEgo=8.))
    obs = learner.kf.predict_and_observe
    for i, (valid, vision, value, sigma) in enumerate(((True, True, -.0625, .03125),
                                                     (False, True, 0., math.radians(10)), (True, False, None, None))):
      msg = live_pose()
      msg.angularVelocityDevice.valid = valid
      msg.posenetOK = vision
      obs.reset_mock()
      learner.handle_log(1.05 + i*.05, 'livePose', msg.as_reader())
      calls = [c.args for c in obs.call_args_list if c.args[1] == p.ObservationKind.ROAD_FRAME_YAW_RATE]
      if value is None:
        self.assertEqual(calls, [])
      else:
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0][2].item(), value)
        self.assertAlmostEqual(calls[0][3].item(), sigma**2)

  def test_input_gate_is_not_a_carstate_freshness_measurement(self):
    # Characterize the current gate, not a policy recommendation or a freshness guarantee.
    p = self.paramsd
    m = p.messaging
    with patch.object(m, 'sub_sock'), patch.object(m, 'Poller'):
      sm = m.SubMaster(['livePose', 'liveCalibration', 'carState'], poll='livePose')
    sm.simulation = False
    sm.update_msgs(10., [m.new_message(s, valid=True, logMonoTime=10_000_000_000) for s in sm.services])
    for n in range(1, 41):
      sm.update_msgs(10. + n * .05, [m.new_message('livePose', valid=True, logMonoTime=10_000_000_000 + n*50_000_000)])
    self.assertTrue(sm.all_checks(['livePose']))
    self.assertFalse(sm.updated['carState'])
    self.assertFalse(sm.alive['carState'])
    self.assertEqual(sm.logMonoTime['livePose'] - sm.logMonoTime['carState'], 2_000_000_000)
    self.assertTrue(p.params_inputs_ok(sm))
    sm.update_msgs(12.05, [m.new_message('carState', valid=False, logMonoTime=12_050_000_000)])
    self.assertFalse(p.params_inputs_ok(sm))
