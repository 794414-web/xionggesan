"""Offline Q8B only. Exercise selection and publication, not solver or hardware behavior."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


def setUpModule():
  if sys.platform != 'linux' or not sys.flags.dont_write_bytecode:
    raise RuntimeError('Use the verified isolated Q8B tree with -B')


class PlannerLeads(unittest.TestCase):
  def setUp(self):
    from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
    from tools.tests.test_local05_perception import Inputs
    self.assertEqual(Path(lp.__file__).resolve(), Path(__file__).resolve().parents[2] / 'selfdrive/controls/lib/longitudinal_planner.py')
    self.assertFalse(lp._diagnostics_enabled)
    self.lp = lp
    self.mpc = Mock(crash_cnt=0, solve_time=.01, source='cruise', t_follow=1., desired_distance=4.,
                    v_solution=[4.] * (lp.N + 1), a_solution=[0.] * (lp.N + 1), j_solution=[0.] * lp.N)
    config = NS(get_int=lambda k: -1 if k == 'DynamicExperimentalSpeed' else 0, get_float=lambda *a: 0.)
    with patch.object(lp, 'LongitudinalMpc', return_value=self.mpc), patch.object(lp.LongitudinalPlannerSP, '__init__', return_value=None):
      self.planner = lp.LongitudinalPlanner(NS(openpilotLongitudinalControl=True), sys_params=object(),
                                            navigation_params_adapter=config, radar_speed=object())
    self.carrot = NS(mode='acc', update=Mock(return_value=30.), soft_hold_active=False, jerk_factor_apply=1.,
                     get_carrot_accel=lambda v: 1., xState=NS(value=0), trafficState=NS(value=1), myDrivingMode=NS(value=1),
                     stopSignCount=0, tlFusionMode=2, trafficLightSpeedCap=None, extTrafficState=0, extTrafficStateT=0.,
                     visTrafficState=1, visTrafficAge=.15, visTrafficSourceKind='camera_live', tlGateOpenPrev=True,
                     events=NS(to_msg=lambda: []))
    lead = NS(probTime=0., prob=.875, t=[0.], x=[11.52], y=[0.], v=[3.], a=[0.])
    model = NS(leadsV3=[lead], orientationRate=NS(z=[0.]), velocity=NS(x=[5.]), position=NS(x=[]),
               meta=NS(disengagePredictions=NS(gasPressProbs=[])),
               action=NS(desiredAcceleration=0., shouldStop=False, desiredVelocity=4.))
    self.radar = lp.messaging.new_message('radarState', logMonoTime=920_000_000).radarState
    self.radar.mdMonoTime, self.radar.carStateMonoTime = 850_000_000, 300_000_000
    self.radar.leadOne = dict(status=True, radar=False, dRel=12., vRel=-2., vLead=2., aLeadK=0., modelProb=.375)
    self.radar.leadTwo = dict(status=True, radar=True, dRel=18., vLead=4., vRel=0., modelProb=.5)
    sm = self.sm = Inputs(modelV2=model, radarState=self.radar, carrotMan=NS(trafficState=0), carControl=NS(orientationNED=[]),
                          carState=NS(vEgo=4., aEgo=0., vCruise=30., vCluRatio=1., standstill=False, steeringAngleDeg=0.),
                          controlsState=NS(longControlState=lp.LongCtrlState.off, forceDecel=False),
                          selfdriveState=NS(enabled=True, personality=1, experimentalMode=False), liveParameters=NS(angleOffsetDeg=0.))
    sm.alive, sm.seen = dict.fromkeys(sm, True), dict.fromkeys(sm, True)
    # updated=False is allowed between 20 Hz radar deliveries; source age plus
    # alive/valid decide whether the retained payload is still usable.
    sm.updated, sm.valid = dict(sm.alive, radarState=False), dict(sm.alive, radarState=True)
    sm.logMonoTime = dict(modelV2=900_000_000, radarState=920_000_000, carState=890_000_000, carrotMan=0)
    self.enterContext(patch.object(self.lp.effective_radar_state.__globals__['time'], 'monotonic_ns',
                                   return_value=1_000_000_000))
    new = lp.messaging.new_message
    self.enterContext(patch.object(lp.messaging, 'new_message', side_effect=lambda name: new(name, logMonoTime=10**9)))

  def tick(self, enabled=True):
    self.sm.frame += 1
    pm = Mock(spec_set=['send'])
    with patch.object(self.lp, '_diagnostics_enabled', enabled):
      self.planner.update(self.sm, self.carrot)
      self.assertIs(self.carrot.update.call_args.kwargs['radar_state'], self.mpc.update.call_args.args[2])
      self.planner.publish(self.sm, pm, self.carrot)
    pm.send.assert_called_once()
    name, msg = pm.send.call_args.args
    self.assertEqual(name, 'longitudinalPlan')
    d = getattr(self.planner, 'perception_diagnostics', None)
    json.dumps(d, allow_nan=False)
    return msg.to_bytes(), d

  def test_speed_only_exit_keeps_ten_and_twenty_frame_windows(self):
    writes = self.planner.sys_params = Mock()
    self.planner.params = NS(get_int=lambda key: 30 if key == 'DynamicExperimentalSpeed' else 0,
                             get_float=lambda key: 0.)
    for _ in range(9):
      self.tick()
    writes.put_bool_nonblocking.assert_not_called()
    self.tick()
    writes.put_bool_nonblocking.assert_called_once_with('ExperimentalMode', True)
    writes.reset_mock()
    self.sm['selfdriveState'].experimentalMode = True
    self.sm['carState'].vEgo = 11.  # 39.6 km/h exceeds the 35 km/h exit threshold
    for _ in range(19):
      self.tick()
    writes.put_bool_nonblocking.assert_not_called()
    self.tick()
    writes.put_bool_nonblocking.assert_called_once_with('ExperimentalMode', False)

  def test_fresh_native_keeps_two_slots_and_invalid_or_timeout_falls_back(self):
    wire, d = self.tick()
    self.assertIs(self.mpc.update.call_args.args[2], self.radar)
    self.assertEqual((d['selected'], d['lead_source'], d['mpc_source']), ('radarState', 'unknown', 'cruise'))
    self.assertTrue(d['plan_valid'] and d['has_lead'])
    self.assertTrue(d['radarState']['valid'])
    self.assertFalse(d['radarState']['updated'])
    self.assertIn('lead_inputs', d, 'MISSING_PLANNER_INPUT_LINEAGE')
    inputs = d['lead_inputs']
    self.assertEqual((inputs['one']['dRel'], inputs['one']['vRel'], inputs['one']['radar']), (12., -2., False))
    self.assertEqual((inputs['two']['dRel'], inputs['two']['vRel'], inputs['two']['radar']), (18., 0., True))
    self.assertEqual((inputs['car_ego_mps'], inputs['model_ego_mps']), (4., 5.))
    self.assertEqual((d['carState']['log_ns'], d['radarState']['log_ns']), (890_000_000, 920_000_000))
    self.assertEqual(d['radar_refs']['modelV2'], dict(log_ns=850_000_000, age_at_radar_ns=70_000_000, same_as_plan=False))
    self.assertEqual(d['radar_refs']['carState'], dict(log_ns=300_000_000, age_at_radar_ns=620_000_000, same_as_plan=False))
    # An invalid or timed-out outer event must not let its old leadOne win.
    self.sm.valid['radarState'] = False
    _, invalid = self.tick()
    self.assertEqual((invalid['selected'], invalid['has_lead']), ('modelV2', True))
    self.assertIsNot(self.planner.effective_radar_state, self.radar)
    self.sm.valid['radarState'] = True
    self.sm.alive['radarState'] = False
    _, timed_out = self.tick()
    self.assertEqual((timed_out['selected'], timed_out['has_lead']), ('modelV2', True))
    self.assertIsNot(self.planner.effective_radar_state, self.radar)
    self.sm.alive['radarState'] = True
    self.sm.valid['radarState'] = True
    self.sm.logMonoTime['radarState'] = 990_000_000
    self.radar.mdMonoTime = 500_000_000  # exactly 500 ms old: strict age gate rejects it
    _, old_source = self.tick()
    self.assertEqual((old_source['selected'], old_source['has_lead']), ('modelV2', True))
    self.assertIsNot(self.planner.effective_radar_state, self.radar)
    self.sm.logMonoTime['modelV2'] = 500_000_000
    _, no_source = self.tick()
    self.assertEqual((no_source['selected'], no_source['has_lead']), ('none', False))
    self.assertIsNot(self.planner.effective_radar_state, self.radar)
    self.radar.leadOne.dRel = 99.
    self.assertEqual(inputs['one']['dRel'], 12.)  # no mutable Cap'n Proto view escapes
    self.assertTrue(wire)

  def test_direct_model_adapter_is_not_a_native_second_lead_or_mpc_decision(self):
    self.radar.leadOne.status = False
    self.mpc.source = 'lead0'
    _, d = self.tick()
    self.assertEqual((d['selected'], d['mpc_source']), ('modelV2', 'lead0'))
    one = d['lead_inputs']['one']
    self.assertAlmostEqual(one['dRel'], 10.)
    self.assertEqual((one['vRel'], one['vLead'], one['modelProb']), (-1., 3., .875))
    self.assertIsNone(d['lead_inputs']['two'])
    self.sm['modelV2'].leadsV3 = []
    _, d = self.tick()
    self.assertEqual((d['selected'], d['has_lead'], d['lead_inputs']['one']), ('none', False, None))

  def test_weak_model_cannot_bypass_selection_or_count_a_cached_frame(self):
    self.radar.leadOne.status = False
    lead = self.sm['modelV2'].leadsV3[0]

    def selected(prob, stamp):
      lead.prob = prob
      self.sm.logMonoTime['modelV2'] = stamp
      _, d = self.tick()
      self.assertEqual(d['has_lead'], self.mpc.update.call_args.args[2].leadOne.status)
      return d['has_lead']

    for prob in (.125, .25, .29, .30, float('nan'), float('inf'), 1.01):
      self.assertFalse(selected(prob, 700_000_000))
    for stamp in (750, 750, 750, 800):
      self.assertFalse(selected(.35, stamp * 1_000_000))
    self.assertTrue(selected(.35, 850_000_000))
    self.assertFalse(selected(.28, 900_000_000))
    self.assertFalse(selected(.35, 950_000_000))
    self.assertTrue(selected(.80, 1_000_000_000))

  def test_low_native_vision_is_not_a_radar_confirmation(self):
    self.sm['modelV2'].leadsV3[0].prob = .22
    self.radar.leadOne.modelProb = .24
    self.assertFalse(self.tick()[1]['has_lead'])
    self.radar.leadOne.radar = True
    self.radar.leadOne.modelProb = 0.
    self.assertEqual(self.tick()[1]['selected'], 'radarState')

  def test_unseen_future_and_equal_references_are_not_conflated(self):
    self.radar.mdMonoTime = self.sm.logMonoTime['modelV2']
    self.radar.carStateMonoTime = 920_000_001
    self.radar.leadOne.radar = True  # diagnostics of a physical track with invalid model metadata
    self.radar.leadOne.modelProb = float('nan')
    _, d = self.tick()
    self.assertIsNone(d['lead_inputs']['one']['modelProb'])
    self.assertTrue(d['radar_refs']['modelV2']['same_as_plan'])
    self.assertIsNone(d['radar_refs']['carState']['age_at_radar_ns'])
    self.assertIsNone(d['radar_refs']['carState']['same_as_plan'])
    self.sm.seen['radarState'] = False
    _, d = self.tick()
    self.assertIsNone(d['radarState']['age_s'])
    self.assertIsNone(d['radar_refs']['modelV2']['log_ns'])
    self.assertIsNone(d['radar_refs']['modelV2']['same_as_plan'])

  def test_toggle_and_capture_exception_never_change_wire_or_reuse_evidence(self):
    before, first = self.tick(False)
    self.assertIsNone(first)
    wire, active = self.tick(True)
    self.assertIn('lead_inputs', active)
    self.assertEqual(before, wire)
    self.assertEqual(self.tick(False), (before, None))
    with patch.object(self.lp, '_lead_inputs', side_effect=RuntimeError('synthetic')):
      wire, failed = self.tick()
    self.assertEqual(before, wire)
    self.assertEqual(failed['selected'], 'unknown')
    self.assertNotIn('lead_inputs', failed)


class SnapshotAge(unittest.TestCase):
  def test_repeated_reads_and_throttled_cache_expire_at_original_mtime(self):
    import os
    from tempfile import TemporaryDirectory
    from opendbc.car.neta import carcontroller as cc

    self.assertEqual(Path(cc.__file__).resolve(), Path(__file__).resolve().parents[2] /
                     'opendbc_repo/opendbc/car/neta/carcontroller.py')
    # No controller constructor, parameter thread, hardware or live snapshot.
    controller = object.__new__(cc.CarController)
    clock = NS(monotonic=lambda: clock.now, time=lambda: clock.now, now=100.1)
    with TemporaryDirectory() as root:
      path = Path(root) / 'snapshot'
      path.write_bytes(b'0.9 12.0 3.0')
      os.utime(path, (100., 100.))
      with patch.object(cc, 'time', clock), patch.object(cc, 'open', create=True,
                                               side_effect=lambda name, mode: path.open(mode)) as opener:
        self.assertEqual(controller._read_lead_observation(), (0.9, 12., 3.))
        clock.now = 100.95
        self.assertEqual(controller._read_lead_observation(), (0.9, 12., 3.))
        clock.now = 101.
        self.assertIsNone(controller._cached_lead_observation())
        self.assertIsNone(controller._read_lead_observation())
        self.assertEqual(opener.call_count, 2)
        clock.now = 101.25
        self.assertIsNone(controller._read_lead_observation())
        os.utime(path, (102., 102.))
        clock.now = 101.5
        self.assertIsNone(controller._read_lead_observation())

        # A failed read can straddle expiry; never return the pre-I/O cache.
        clock.now = 102.6
        self.assertEqual(controller._read_lead_observation(), (0.9, 12., 3.))
        clock.now = 102.95
        def fail_at_expiry(*args):
          clock.now = 103.
          raise OSError("snapshot unavailable")

        opener.side_effect = fail_at_expiry
        self.assertIsNone(controller._read_lead_observation())
        self.assertIsNone(controller._cached_lead_observation())
        opener.side_effect = lambda name, mode: path.open(mode)
        path.write_bytes(b'0.9 12.0 3.0')
        os.utime(path, (103.2, 103.2))
        clock.now = 103.25
        self.assertEqual(controller._read_lead_observation(), (0.9, 12., 3.))
        path.write_bytes(b'0.0 0.0 0.0')
        os.utime(path, (103.5, 103.5))
        clock.now = 103.5
        self.assertIsNone(controller._read_lead_observation())
        self.assertIsNone(controller._cached_lead_observation())


class LeadBrakeContinuity(unittest.TestCase):
  def setUp(self):
    from opendbc.car.neta import carcontroller as cc

    self.controller = object.__new__(cc.CarController)
    self.cs = NS(out=NS(vEgo=5., gas=0., brakePressed=False))
    self.clock = NS(now=100.)
    self.clock.monotonic = lambda: self.clock.now
    self.enterContext(patch.object(cc, "time", self.clock))
    self.enterContext(patch.object(cc, "open", create=True, side_effect=FileNotFoundError))
    self.snapshot = self.enterContext(patch.object(self.controller, "_read_lead_observation"))

  def tick(self, dt, snapshot=None, hud_distance=0., accel=0.):
    self.clock.now += dt
    self.snapshot.return_value = snapshot
    hud = NS(leadVisible=hud_distance > 0., leadDistance=hud_distance, leadRelSpeed=-1.)
    return self.controller._latched_lead_brake(self.cs, accel, hud)

  def test_missing_lead_hold_does_not_extend_latch(self):
    self.assertEqual(self.tick(0., hud_distance=6.), -2.8)
    self.assertEqual(self.tick(.75), -2.8)  # inner hold, not a new decision
    self.assertEqual(self.tick(.75), -2.8)  # original 1.5 s boundary is inclusive
    self.assertEqual(self.tick(.02), 0.)

  def test_target_swaps_do_not_extend_latch(self):
    self.assertEqual(self.tick(0., hud_distance=6.), -2.8)
    self.assertEqual(self.tick(1.25, hud_distance=30.), -2.8)
    self.assertEqual(self.tick(.25, hud_distance=60.), -2.8)
    self.assertEqual(self.tick(.02, hud_distance=60.), 0.)

  def test_recomputed_brake_renews_latch_and_respects_stronger_planner(self):
    self.assertEqual(self.tick(0., hud_distance=6.), -2.8)
    self.assertEqual(self.tick(1., hud_distance=6.), -2.8)
    self.assertEqual(self.tick(.75, accel=-3.), -3.)
    self.assertEqual(self.tick(.5), -2.8)
    self.assertEqual(self.tick(.27), 0.)

  def test_inner_hold_cannot_arm_a_previously_inactive_latch(self):
    self.assertEqual(self.tick(0., hud_distance=6., accel=-3.), -3.)
    self.assertEqual(self.tick(.5), -2.8)
    self.assertEqual(self.tick(.5), 0.)  # only the original 1 s hold applied

  def test_stop_or_override_clears_held_brake_before_resuming(self):
    for field, value in (("vEgo", .2), ("gas", .1), ("brakePressed", True)):
      with self.subTest(field=field):
        self.assertEqual(self.tick(0., hud_distance=6.), -2.8)
        with patch.object(self.cs.out, field, value):
          self.assertEqual(self.tick(.25, accel=-.5), -.5)
        self.assertEqual(self.tick(.25), 0.)

  def test_rejected_snapshot_cannot_make_first_real_lead_look_like_a_swap(self):
    self.assertEqual(self.tick(0., (.04, 30., 4.)), 0.)
    self.assertEqual(self.tick(.25, (.20, 6., 4.)), -2.8)

  def test_distance_change_must_not_mix_snapshot_and_hud(self):
    # A 4 m source offset in 1.1 s would imply closing at 3.64 m/s,
    # enough to brake at 13 m despite both reports saying 1 m/s.
    self.assertEqual(self.tick(0., (.9, 17., 4.)), 0.)
    self.assertEqual(self.tick(1.1, hud_distance=13.), 0.)
    self.assertEqual(self.tick(1.1, (.9, 9., 4.)), 0.)

  def test_invalid_probability_and_nonfinite_hud_speed_cannot_trigger_close_braking(self):
    self.assertEqual(self.tick(0., (1.01, 6., 4.)), 0.)
    self.snapshot.return_value = None
    hud = NS(leadVisible=True, leadDistance=6., leadRelSpeed=float("nan"))
    self.assertEqual(self.controller._latched_lead_brake(self.cs, 0., hud), 0.)

  def test_large_jump_still_holds_off_across_sources(self):
    self.assertEqual(self.tick(0., (.9, 30., 4.)), 0.)
    self.assertEqual(self.tick(.25, hud_distance=6.), 0.)
    self.assertEqual(self.tick(.02, hud_distance=6.), -2.8)

  def test_same_source_distance_change_still_counts(self):
    self.assertEqual(self.tick(0., hud_distance=17.), 0.)
    self.assertLess(self.tick(1.1, hud_distance=13.), 0.)

  def test_rejection_breaks_history_without_cancelling_a_latched_brake(self):
    self.assertEqual(self.tick(0., (.9, 6., 4.)), -2.8)
    self.assertEqual(self.tick(.25, (.04, 30., 4.)), -2.8)
    self.assertEqual(self.tick(1.26), 0.)


class RadarTicks(unittest.TestCase):
  def test_cached_model_is_not_a_new_receipt(self):
    from tools.tests.test_local05_radar import TestRadarInputs, T0, STEP
    case = TestRadarInputs()
    case.setUp()
    case.tick(0)
    self.assertTrue(case.rd.input_diag['model_updated'])
    case.tick(1, model=False)
    d = case.rd.input_diag
    self.assertFalse(d['model_updated'], 'CACHED_MODEL_REPORTED_AS_NEW')
    self.assertEqual(d['sources']['modelV2']['log_ns'], T0)
    self.assertFalse(d['vision_step'])  # no lead slots in this fixture
    case.tick(2)
    self.assertTrue(case.rd.input_diag['model_updated'])
    self.assertEqual(case.rd.input_diag['sources']['modelV2']['log_ns'], T0 + 2*STEP)

  def test_nonempty_model_advances_once_per_increasing_timestamp(self):
    from cereal import messaging
    from tools.tests.test_local05_radar import TestRadarInputs, T0
    case = TestRadarInputs()
    case.setUp()
    model = messaging.new_message('modelV2', valid=True, logMonoTime=T0)
    md = model.modelV2
    md.position.x, md.position.y = [float(i) for i in range(33)], [0.]*33
    md.velocity.x, md.laneLineProbs = [4.], [0., 1., 1., 0.]
    for slot in md.init('leadsV3', 2):
      slot.prob, slot.x, slot.y, slot.v, slot.a = .96, [12.], [0.], [4.], [0.]
    case.sm.update_msgs(T0 / 1e9, [model.as_reader()])
    case.tick(1, model=False)
    d = case.rd.input_diag
    self.assertEqual((d['model_updated'], d['vision_step']), (False, True))
    self.assertEqual(case.rd.vision_tracks[0].cnt, 1)
    case.tick(2, model=False)
    # Old behavior stepped a second time from the same cache entry.
    self.assertFalse(case.rd.input_diag['vision_step'])
    self.assertEqual([v.cnt for v in case.rd.vision_tracks[:2]], [1, 1])
    for step, source_ns, expected in ((3, T0, 1), (4, T0 - 1, 1), (5, T0 + 250_000_000, 2)):
      model.logMonoTime = source_ns
      case.sm.update_msgs((T0 + step * 50_000_000) / 1e9, [model.as_reader()])
      case.tick(step, model=False)
      self.assertEqual([v.cnt for v in case.rd.vision_tracks[:2]], [expected, expected])

  def test_first_vision_lead_after_a_break_matches_a_cold_start(self):
    from cereal import messaging
    from tools.tests.test_local05_radar import TestRadarInputs, T0, STEP

    def observe(step, x, v, a=0., *, valid=True, slots=2):
      ns = T0 + step * STEP
      model = messaging.new_message('modelV2', valid=valid, logMonoTime=ns)
      md = model.modelV2
      md.position.x, md.position.y = [float(i) for i in range(33)], [0.]*33
      md.velocity.x, md.laneLineProbs = [0.], [0., 1., 1., 0.]
      for slot in md.init('leadsV3', slots):
        slot.prob, slot.x, slot.y, slot.v, slot.a = 1., [x], [0.], [v], [a]
      case.sm.update_msgs(ns / 1e9, [model.as_reader()])
      case.tick(step, model=False)
      lead = case.rd.radar_state.leadOne
      if lead.status:
        return lead.dRel, lead.vRel, lead.vLead, lead.aLeadK, lead.aLeadTau
      return None

    for reason in ('invalid', 'no_slots', 'gap', 'jump'):
      with self.subTest(reason=reason):
        case = TestRadarInputs()
        case.setUp()
        target = (12., 2., -1.) if reason == 'jump' else (12., 0., 0.)
        cold = observe(0, *target)
        self.assertIsNotNone(cold)
        for i in range(1, 21):
          observe(i, 22. if reason == 'jump' else 13., 8.)
        if reason == 'invalid':
          self.assertIsNone(observe(21, 13., 8., valid=False))
          self.assertFalse(case.rd.input_diag['vision_step'])
        elif reason == 'no_slots':
          self.assertIsNone(observe(21, 13., 8., slots=0))
        step = {'gap': 30, 'jump': 21}.get(reason, 22)
        self.assertEqual(observe(step, *target), cold)

  @staticmethod
  def moving_track():
    from openpilot.selfdrive.controls.radard import Track
    track = Track(7)
    pt = NS(dRel=12., yRel=0., vRel=0., vLead=8., aLead=0., jLead=0., yvRel=0., measured=True)
    for _ in range(4):
      track.update(None, pt, False, 1., 0.)
    return track, pt

  def test_vision_only_requires_a_valid_probability_above_threshold(self):
    from openpilot.selfdrive.controls.lib.vision_follow import VISION_PROB_MIN
    from tools.tests.test_local05_radar import TestRadarInputs
    case = TestRadarInputs()
    case.setUp()
    rd = case.rd
    rd.ready, rd.enable_corner_radar = True, 0
    md = NS(position=NS(x=[0., 32.], y=[0., 0.]))
    slot = NS(x=[13.52], y=[0.], v=[8.], a=[0.])
    threshold = VISION_PROB_MIN
    for prob in (1., threshold, threshold - .01, float('nan'), float('inf'), 1.01):
      with self.subTest(prob=prob):
        slot.prob = prob
        rd.vision_tracks[0].update(slot, 8., 8., md)
        lead, _ = rd.get_lead(None, md, {}, 0, slot, 8.)
        self.assertEqual(lead['status'], prob == 1.)
        if prob == 1.:
          self.assertEqual((lead['radar'], lead['radarTrackId'], lead['modelProb']), (False, -1, 1.))

  def test_weak_vision_requires_continuous_observations_of_one_target(self):
    from tools.tests.test_local05_radar import TestRadarInputs, T0, STEP
    case = TestRadarInputs()
    case.setUp()
    rd = case.rd
    rd.ready, rd.enable_corner_radar = True, 0
    md = NS(position=NS(x=[0., 32.], y=[0., 0.]))
    slot = NS(prob=.35, x=[13.52], y=[0.], v=[8.], a=[0.])

    def seen(step, x=13.52, prob=.35):
      slot.prob, slot.x = prob, [x]
      rd.vision_tracks[0].update(slot, 8., 8., md, T0 + step * STEP)
      return rd.get_lead(None, md, {}, 0, slot, 8.)[0]['status']

    self.assertEqual([seen(i) for i in (0, 0, 1, 2)], [False, False, False, True])
    self.assertFalse(seen(3, x=24.))
    self.assertFalse(seen(4, x=24.))
    self.assertFalse(seen(8, x=24.))
    self.assertTrue(seen(9, prob=.75))
    self.assertFalse(seen(10, prob=.22))

  def test_only_matched_radar_inherits_model_probability(self):
    from tools.tests.test_local05_radar import TestRadarInputs
    case = TestRadarInputs()
    case.setUp()
    rd = case.rd
    rd.ready, rd.enable_corner_radar, rd.enable_radar_tracks = True, 0, -1
    track, _ = self.moving_track()
    slot = NS(prob=.96, x=[13.52], y=[0.], v=[8.], xStd=[1.], yStd=[1.], vStd=[1.])
    lead, _ = rd.get_lead(None, None, {7: track}, 0, slot, 8., low_speed_override=False)
    self.assertEqual((lead['radar'], lead['radarTrackId'], lead['modelProb'], lead['fcw']), (True, 7, .96, True))

    track.identifier = 0
    slot.x = [100.]  # SCC remains available, but is not the model target.
    for prob in (.96, float('nan'), float('inf')):
      with self.subTest(prob=prob):
        slot.prob = prob
        lead, _ = rd.get_lead(None, None, {0: track}, 0, slot, 8., low_speed_override=False)
        self.assertEqual((lead['status'], lead['radar'], lead['radarTrackId']), (True, True, 0))
        self.assertEqual((lead['modelProb'], lead['fcw']), (0., False))

    cs = NS(leftLatDist=1., rightLatDist=0., leftLongDist=5., vEgo=4., aEgo=0.)
    for prev in ({'status': False}, track.get_RadarState(.96)):
      lead = rd.corner_radar(cs, prev)
      self.assertEqual((lead['radar'], lead['radarTrackId'], lead['modelProb'], lead['fcw']), (True, -1, 0., False))

  def test_two_slots_score_one_velocity_sample_identically(self):
    from openpilot.selfdrive.controls.radard import match_vision_to_track
    track, pt = self.moving_track()
    lead = NS(prob=1., x=[13.52], y=[0.], v=[8.], xStd=[1.], yStd=[1.], vStd=[1.])
    tracks = {track.identifier: track}
    match_vision_to_track(8., lead, tracks)
    pt.vLead = 5.
    track.update(None, pt, False, 1., 0.)
    match_vision_to_track(8., lead, tracks)
    score = track.score
    self.assertLess(score, 1.)
    match_vision_to_track(8., lead, tracks)
    self.assertEqual(track.score, score)

  def test_short_path_does_not_reuse_previous_radar_candidates(self):
    from tools.tests.test_local05_radar import TestRadarInputs
    case = TestRadarInputs()
    case.setUp()
    case.tick(0)
    rd = case.rd
    rd.lane_line_available = True
    rd.radar_state.leadOne = dict(status=True, radar=True, dRel=6.)
    md = NS(leadsV3=[NS(prob=1., y=[0.])], position=NS(x=list(range(33))))
    track, _ = self.moving_track()
    track.in_lane_prob = 1.
    rd.compute_leads(8., {track.identifier: track}, md)
    self.assertTrue(rd.leadCenter['status'] and rd.leadTwo['status'])
    self.assertEqual((rd.leadTwo['radar'], rd.leadTwo['modelProb'], rd.leadTwo['fcw']), (True, .01, False))
    md.position.x.pop()
    rd.compute_leads(8., {}, md)
    self.assertIsNone(rd.leadCenter)
    self.assertIsNone(rd.leadTwo)
