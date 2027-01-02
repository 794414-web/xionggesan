"""Planner contracts: inspect the inputs to the solver, not vehicle response."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np


class SameCyclePlanning(unittest.TestCase):
  def setUp(self):
    from openpilot.selfdrive.carrot.carrot_functions import CarrotPlanner, DrivingMode
    from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib import long_mpc as mpc

    self.lib = mpc
    with patch.object(mpc, "AcadosOcpSolverCython"):
      self.mpc = mpc.LongitudinalMpc()
    self.mpc.set_cur_state(10., 0.)
    self.mpc.set_accel_limits(-1., 1.)
    self.carrot = CarrotPlanner.__new__(CarrotPlanner)
    self.carrot.__dict__.update(mode="acc", v_cruise=20., stop_dist=1000., comfort_brake=2., stop_distance=5.,
                                trafficStopDistanceAdjust=0., autoNaviSpeedDecelRate=1.5, j_lead_factor=0.,
                                myDrivingMode=DrivingMode.Safe, enableSpeedTF=0, tFollowGap2=1.5, t_follow_last=2.,
                                jerk_factor_apply=1., desireState=1., desireStateCount=1, dynamicTFollowLC=.8, dynamicTFollow=0.)
    self.lead = NS(status=False, modelProb=0., dRel=45., vLead=10., aLeadK=0., aLeadTau=1., jLead=0.)

  def step(self, speed=20., constrain=True):
    weights = []

    def observe(stage, field, value):
      if stage == 0 and field == "W":
        weights.append((value[4, 4], value[5, 5]))

    self.mpc.solver.cost_set.side_effect = observe
    trajectories = [np.zeros(self.lib.N + 1) for _ in range(4)]
    radar = NS(leadOne=self.lead, leadTwo=NS(status=False))
    with patch.object(self.mpc, "run") as solve:
      self.mpc.update(self.carrot, False, radar, speed, *trajectories, prev_accel_constraint=constrain)
      solve.assert_called_once()
    self.assertEqual(len(weights), 1)
    return weights[0]

  def test_lane_change_and_return_use_current_weights(self):
    np.testing.assert_allclose(self.step(), (160., 4.))
    self.assertAlmostEqual(self.mpc.t_follow, 1.2)
    self.carrot.desireState = 0.
    np.testing.assert_allclose(self.step(), (200., 5.))
    np.testing.assert_allclose(self.step(constrain=False), (10., 5.))

  def test_style_change_updates_the_first_solve(self):
    from openpilot.selfdrive.carrot.carrot_functions import DrivingMode

    self.carrot.desireState = 0.
    np.testing.assert_allclose(self.step(), (200., 5.))
    self.carrot.myDrivingMode = DrivingMode.Normal
    np.testing.assert_allclose(self.step(), (140., 3.5))

  def test_lost_lead_clears_adaptive_cost_before_solve(self):
    self.carrot.desireState = 0.
    self.lead.status, self.lead.jLead = True, 20.
    np.testing.assert_allclose(self.step(), (20., 5.))
    self.lead.status = False
    np.testing.assert_allclose(self.step(), (200., 5.))

  def test_blended_does_not_carry_acc_weights_across_switch(self):
    self.mpc.mode = self.carrot.mode = "blended"
    np.testing.assert_allclose(self.step(), (40., 1.))
    self.mpc.mode = self.carrot.mode = "acc"
    np.testing.assert_allclose(self.step(), (160., 4.))

  def test_force_decel_and_lower_carrot_cap_both_reach_solver(self):
    self.step(speed=0.)
    self.assertEqual(self.mpc.source, "cruise")
    self.assertAlmostEqual(self.mpc.params[0, 0], -1.5)
    self.carrot.v_cruise = 0.
    self.step(speed=20.)
    self.assertAlmostEqual(self.mpc.params[0, 0], -1.5)


class CurveSpeedInputs(unittest.TestCase):
  def test_only_selected_sources_compete(self):
    from openpilot.selfdrive.carrot.carrot_serv import CarrotServ

    serv = CarrotServ.__new__(CarrotServ)
    serv.xDistToTurn, serv.autoCurveSpeedLowerLimit = 100, 30
    # Signed visual turn, route and slower model prediction respectively.
    for mode, expected in ((0, []), (1, [(70, "vturn"), (30, "model")]),
                           (2, [(70, "vturn"), (50, "route"), (30, "model")]), (3, [(50, "route")])):
      serv.turnSpeedControlMode = mode
      self.assertEqual(list(serv._curve_speed_candidates(-70, 50, 20)), expected)
    serv.turnSpeedControlMode, serv.xDistToTurn = 2, 500
    self.assertEqual(list(serv._curve_speed_candidates(120, 50, 20)), [(120, "vturn")])

  def test_straight_and_missing_inputs_are_not_sharp_turns(self):
    from openpilot.selfdrive.carrot.carrot_man import CarrotMan

    man = CarrotMan.__new__(CarrotMan)
    man.params = NS(get_int=lambda _: 100)

    class Inputs(dict):
      pass

    sm = Inputs(carState=NS(vEgo=10.), modelV2=NS(orientationRate=NS(z=[0., 0.]), velocity=NS(x=[10., 10.])))
    sm.alive, sm.valid = dict.fromkeys(sm, True), dict.fromkeys(sm, True)
    self.assertEqual(man.carrot_curve_speed(sm), 250)
    sm["modelV2"].orientationRate.z = [0., -.19]
    self.assertAlmostEqual(man.carrot_curve_speed(sm), -36.)
    for flags, key in ((sm.alive, "modelV2"), (sm.valid, "carState")):
      flags[key] = False
      self.assertEqual(man.carrot_curve_speed(sm), 250)
      flags[key] = True
    for bad_velocity in ([], [1.], [10., float("nan")]):
      sm["modelV2"].velocity.x = bad_velocity
      self.assertEqual(man.carrot_curve_speed(sm), 250)
