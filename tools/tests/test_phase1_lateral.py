"""Draft: synthetic DesireHelper transitions, not steering authorization or vehicle evidence."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from cereal import log
from openpilot.selfdrive.controls.lib import desire_helper as dh
from openpilot.selfdrive.modeld.constants import ModelConstants


class TestLaneChange(unittest.TestCase):
  def prepare(self, *, delay=0., need_torque=0):
    with patch.object(dh, "Params") as params, patch.object(dh, "NavigationParamsAdapter") as nav:
      params.return_value.get_float.side_effect = lambda key: delay if key == "LaneChangeDelay" else 0.
      params.return_value.get_int.side_effect = lambda key: need_torque if key == "LaneChangeNeedTorque" else 0
      nav.return_value.get_int.return_value = 0
      self.helper = dh.DesireHelper()

    def line(y):
      return NS(y=[y] * ModelConstants.IDX_N)

    self.car = NS(vEgo=20., aEgo=0., steeringAngleDeg=0., steeringPressed=False, steeringTorque=0.,
                  leftBlinker=False, rightBlinker=False, leftLaneLine=1, rightLaneLine=1,
                  leftBlindspot=False, rightBlindspot=False)
    self.model = NS(laneLines=[line(y) for y in (-5.4, -1.8, 1.8, 5.4)], laneLineProbs=[1.] * 4,
                    roadEdges=[line(-8.), line(8.)], orientationRate=NS(z=[0.] * ModelConstants.IDX_N),
                    meta=NS(desireState=[0.] * ModelConstants.DESIRE_LEN))
    self.amap = NS(leftBlind=0, rightBlind=0, lineValid=True, leftLine=0, rightLine=0)
    for _ in range(10):  # let both geometric and object counters settle
      self.step()

  def step(self, *, active=True, prob=1.):
    return self.helper.update(self.car, self.model, active, prob,
                              NS(atcType="", carrotCmd="", carrotCmdIndex=0),
                              NS(leadLeft=None, leadRight=None), self.amap)

  def start_left(self):
    self.prepare()
    self.car.leftBlinker = True
    self.assertEqual(self.step(), log.Desire.none)
    self.assertEqual(self.step(), log.Desire.laneChangeLeft)
    self.assertEqual(self.step(), log.Desire.laneChangeLeft)
    self.assertLess(self.helper.lane_change_ll_prob, 1.)

  def test_unknown_only_inhibits_automatic_start_on_the_target_side(self):
    for side, other, desire in (("left", "right", log.Desire.laneChangeLeft),
                                ("right", "left", log.Desire.laneChangeRight)):
      self.prepare()
      setattr(self.amap, side + "Line", -1)
      setattr(self.car, side + "Blinker", True)
      for _ in range(3):
        self.assertEqual(self.step(), log.Desire.none)
      self.assertEqual(self.helper.lane_change_state, log.LaneChangeState.preLaneChange)
      setattr(self.amap, other + "Line", -1)
      setattr(self.amap, side + "Line", 0)
      self.assertEqual(self.step(), desire)
      setattr(self.amap, side + "Line", -1)
      self.assertEqual(self.step(), desire)

  def test_cancel_after_indicator_ends(self):
    self.start_left()
    self.car.leftBlinker = False
    self.assertEqual(self.step(), log.Desire.laneChangeLeft)
    self.car.steeringPressed, self.car.steeringTorque = True, -1.
    self.assertEqual(self.step(), log.Desire.none)
    self.assertEqual(self.helper.lane_change_state, log.LaneChangeState.off)
    self.assertEqual(self.helper.lane_change_ll_prob, 1.)
    self.assertEqual(self.helper.lane_change_timer, 0.)

  def test_lateral_inactive_drops_partial_weight(self):
    self.start_left()
    self.assertEqual(self.step(active=False), log.Desire.none)
    self.assertEqual(self.helper.lane_change_ll_prob, 1.)
    self.assertEqual(self.step(), log.Desire.none)  # no new indicator edge

  def test_opposite_target_does_not_inherit_elapsed_delay(self):
    self.prepare(delay=1.)  # 0.1 s
    self.car.leftBlinker = True
    self.step()
    self.step()
    self.car.leftBlinker, self.car.rightBlinker = False, True
    self.assertEqual(self.step(), log.Desire.none)
    self.assertEqual(self.step(), log.Desire.none)
    self.assertEqual(self.step(), log.Desire.laneChangeRight)

  def test_lane_marking_edge_does_not_bypass_solid_line_with_torque(self):
    self.prepare(need_torque=1)
    self.car.leftBlinker = True
    self.step()
    self.car.leftLaneLine = 20  # mod 1 -> 0 is an edge, but the line is not crossable
    self.car.steeringPressed, self.car.steeringTorque = True, 1.
    self.assertEqual(self.step(), log.Desire.none)
    self.assertEqual(self.helper.lane_change_state, log.LaneChangeState.preLaneChange)

  def test_finish_with_indicator_held_still_requires_torque(self):
    self.start_left()
    for _ in range(9):  # first fade step was in start_left
      self.assertEqual(self.step(prob=0.), log.Desire.laneChangeLeft)
    self.assertEqual(self.helper.lane_change_state, log.LaneChangeState.laneChangeFinishing)
    for _ in range(20):
      self.step(prob=0.)
    self.assertEqual(self.helper.lane_change_ll_prob, 1.)
    self.assertEqual(self.step(), log.Desire.none)
    self.assertEqual(self.helper.lane_change_state, log.LaneChangeState.preLaneChange)
    self.car.steeringPressed, self.car.steeringTorque = True, 1.
    self.assertEqual(self.step(), log.Desire.laneChangeLeft)
