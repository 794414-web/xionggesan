"""Draft for a staged, isolated Q8B tree: python -B -m unittest tools.tests.test_local05_perception.
Use that same tree for openpilot dependencies. No service threads, real sockets, Params or live solver.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


class Inputs(dict):
  frame = 1

  def update(self, timeout):
    assert timeout == 0

  def all_checks(self, service_list):
    return all(self.alive[key] and self.valid[key] for key in service_list)


class Perception(unittest.TestCase):
  def setUp(self):
    if sys.platform != 'linux' or not sys.flags.dont_write_bytecode:
      self.fail('Run only in a verified isolated Q8B tree with -B')

  def module(self, module, path):
    self.assertEqual(Path(module.__file__).resolve(), Path(__file__).resolve().parents[2] / path)
    self.assertFalse(getattr(module, '_diagnostics_enabled', False))
    self.enterContext(patch.object(module, '_diagnostics_enabled', True, create=True))

  def test_sr_and_tracks_hit_hold_and_expiry(self):
    from openpilot.selfdrive.carrot import blindspot_radar_lib as blind
    self.module(blind, 'selfdrive/carrot/blindspot_radar_lib.py')
    sm = Inputs(liveTracks=NS(points=[], errors=NS(to_dict=lambda: {})))
    sm.seen = sm.alive = sm.valid = dict(liveTracks=True)
    sm.logMonoTime = dict(liveTracks=9_750_000_000)
    sm.recv_time = dict(liveTracks=9.75)
    with patch.object(blind.messaging, 'SubMaster', return_value=sm):
      bs = blind.RadarBlindspot()
    bs.sr = blind.SrSideFrontSource()
    sock = Mock()
    obj = dict(id='private-id', type=5, x=10, y=-2, length=4, width=2)
    packet = dict(resp='sr_data', source='PRIVATE-demo', dynamic_objects=[obj])

    def receive(size):
      bs.sr.stop()
      return json.dumps(packet).encode(), ('127.0.0.1', 1)

    sock.recvfrom.side_effect = receive
    clock = NS(monotonic=lambda: 10., time=lambda: 5.)
    clock.monotonic_ns = lambda: int(clock.monotonic() * 1e9)
    self.enterContext(patch.object(blind, 'time', clock))
    with patch.object(blind.socket, 'socket', return_value=sock):
      bs.sr._run()
    with patch.object(blind, '_diagnostics_enabled', False):
      bs.update(.2)
      before = blind.build_packet(bs)
      self.assertIsNone(getattr(bs, 'perception_diagnostics', None))
    bs.update(.2)
    self.assertEqual(before, blind.build_packet(bs))
    self.assertTrue(before['lidar_rblind'])
    self.assertNotIn('rb_drel', before)
    d = getattr(bs, 'perception_diagnostics', None)
    self.assertIsNotNone(d)
    self.assertEqual((d['sr_source'], d['sr_recv_age_s'], d['tracks_recv_age_s']), ('simulated', 0., .25))
    self.assertNotIn('private', repr(d).lower())
    self.assertEqual(d['right']['sr_hits'], 1)
    self.assertFalse(d['right']['row_hit'] or d['right']['held'])
    sm['liveTracks'].points = [NS(dRel=x, yRel=-2, vLead=3.) for x in (2., 4., 6.)]
    bs.update(.2)
    d = bs.perception_diagnostics['right']
    self.assertEqual((d['row_hit'], d['sr_hits'], d['kind']), (True, 1, 'vehicle'))
    sm['liveTracks'].points = []
    clock.monotonic = lambda: 11.
    bs.update(.2)
    d = bs.perception_diagnostics
    self.assertFalse(d['sr_alive'] or d['right']['hit'])
    self.assertEqual(d['sr_recv_age_s'], 1.)
    self.assertTrue(d['right']['held'] and blind.build_packet(bs)['lidar_rblind'])
    self.assertEqual(blind.build_packet(bs)['detect_side'], 2)  # 保持右侧，不为左侧续期
    bs.update(1.5)
    self.assertFalse(bs.perception_diagnostics['right']['output'])
    self.assertEqual(bs.get_blindspot(), (False, False))
    self.assertIsNone(blind.build_packet(bs))  # 无有效观测，不得发布双侧无障碍
    # A new cache with no matching declaration must not inherit a simulated label.
    bs.sr = NS(latest=lambda: (11., []))
    bs.update(.2)
    d = bs.perception_diagnostics
    self.assertEqual((d['sr_source'], d['sr_alive'], d['sr_objects']), ('unknown', True, 0))
    empty = blind.build_packet(bs)
    self.assertEqual((empty['detect_side'], empty['lidar_lblind'], empty['lidar_rblind']), (3, False, False))

  def test_4211_boolean_fallback_unknown_and_independent_corner_hold(self):
    from openpilot.selfdrive.carrot import amap_navi as nav
    self.module(nav, 'selfdrive/carrot/amap_navi.py')
    runtime = nav.RuntimeBindings(new_message=lambda name: NS(amapNavi=NS()),
                                  monotonic=lambda: 10., clock_ns=lambda: 10_000_000_000)
    serv = nav.AmapNaviServ(start_net=False, runtime=runtime)
    serv.sm = Inputs(carrotMan=NS(atcType=''), modelV2=NS(meta=NS(laneWidthLeft=3., laneWidthRight=3.)))
    serv.sm.alive = dict(longitudinalPlan=False, carState=False, carrotMan=False)
    serv.pm = Mock()
    serv.frame = 1
    serv.shared_data.right_lane = 1
    serv.lane_online = True
    self.enterContext(patch.object(nav, 'Ratekeeper'))
    self.enterContext(patch.object(nav.cmd_audit, 'record_packet'))
    self.enterContext(patch.object(nav, 'time', NS(time=lambda: 100., monotonic=lambda: 10.)))

    def tick(expected):
      serv.stop_event = Mock()
      serv.stop_event.is_set.side_effect = [False, True]
      serv.pm.reset_mock()
      serv._data_deal_thread()
      self.assertFalse(serv.worker_errors)
      serv.pm.send.assert_called_once()
      name, msg = serv.pm.send.call_args.args
      self.assertEqual((name, msg.amapNavi.rightBlind, msg.amapNavi.rbDrelValid), ('amapNavi', expected, 0))
      return getattr(serv, 'perception_diagnostics', None)

    msg = dict(resp='blindspot', device='lidar', detect_side=3, lidar_lblind=False, lidar_rblind=True, dist_time=1000)
    serv._process_single_packet(json.dumps(msg).encode(), ('127.0.0.1', 1))
    with patch.object(nav, '_diagnostics_enabled', False):
      self.assertIsNone(tick(9))
    d = tick(9)
    self.assertIsNotNone(d)
    packet = serv.last_blind_input
    self.assertEqual((packet['origin'], packet['right'], packet['rb_present']), ('loopback', True, False))
    self.assertNotIn('127.0.0.1', repr((packet, d)))
    self.assertEqual((d['right_mask'], d['rb_distance_valid'], d['line_valid']), (9, False, True))
    self.assertEqual(d['merge']['mode'], 'direct')
    self.assertEqual(d['merge']['hit_wall_age_s']['right'], {'loopback': 0.})
    serv._process_single_packet(json.dumps(msg).encode(), ('192.0.2.1', 1))
    self.assertEqual(tick(9)['merge']['hit_wall_age_s']['right'], {'loopback': 0., 'other': 0.})
    serv.clients.clear()
    tick(0x49)  # 直通缺包也需区分未知与明确清除
    serv._process_single_packet(json.dumps(msg).encode(), ('127.0.0.1', 1))
    serv.dynamicBlindRange = 2
    merge = tick(9)['merge']  # No range or speed: raw right hit must not be discarded.
    self.assertEqual((merge['mode'], merge['right_or']), ('dynamic', True))
    serv.clients.clear()
    self.assertEqual(tick(0x49)['merge']['dynamic']['rf'], 'unknown')  # solid + unknown + compatibility bit
    msg['lidar_rblind'] = False
    serv._process_single_packet(json.dumps(msg).encode(), ('127.0.0.1', 1))
    tick(8)  # an explicit clear bit is different from a missing one
    serv.shared_data.right_lane = 0
    serv.params = NS(get_bool=lambda key: key == 'IsOnroad')
    serv.sm['carState'] = NS(canValid=True, canTimeout=False, vEgo=8., vEgoCluster=8., standstill=False)
    serv.sm.alive['carState'] = True
    serv.sm.valid = dict(carState=True)
    serv.sm.logMonoTime = dict(carState=9_970_000_000)
    for stamp in (1100, 1200):
      msg.update(dist_time=stamp, rf_drel=5000, lf_drel=50000, lb_drel=-50000 + stamp)
      serv._process_single_packet(json.dumps(msg).encode(), ('127.0.0.1', 1))
    self.assertEqual(tick(25)['merge']['dynamic']['rf'], 'hit')
    self.assertEqual(serv.shared_data.lf_vrel, 0.)
    self.assertGreater(serv.shared_data.lb_vrel, 0.)
    serv.sm.alive['carState'] = False
    merge = tick(25)['merge']
    self.assertEqual((merge['dynamic']['rf'], merge['right_line_held']), ('held', True))
    serv.clients.clear()
    self.assertEqual(tick(0x59)['merge']['dynamic']['rf'], 'held')  # held front + unknown

  def test_planner_selection_is_not_sensor_truth_or_stop(self):
    from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
    self.module(lp, 'selfdrive/controls/lib/longitudinal_planner.py')
    # Isolate solver, DEC, Params and policy. Keep the complete planner, model adapter and publish seam.
    mpc = Mock(crash_cnt=0, solve_time=.01, source='cruise', t_follow=1., desired_distance=4.,
               v_solution=[2.] * (lp.N + 1), a_solution=[0.] * (lp.N + 1), j_solution=[0.] * lp.N)
    params = NS(get_int=lambda k: -1 if k == 'DynamicExperimentalSpeed' else 0, get_float=lambda *a: 0.)
    with patch.object(lp, 'LongitudinalMpc', return_value=mpc), patch.object(lp.LongitudinalPlannerSP, '__init__', return_value=None):
      planner = lp.LongitudinalPlanner(NS(openpilotLongitudinalControl=True), sys_params=object(),
                                       navigation_params_adapter=params, radar_speed=object())
    lead = NS(probTime=0., prob=.95, t=[0.], x=[8.], y=[0.], v=[2.], a=[0.])
    model = NS(leadsV3=[lead], orientationRate=NS(z=[0.]), velocity=NS(x=[2.]), position=NS(x=[]),
               meta=NS(disengagePredictions=NS(gasPressProbs=[])),
               action=NS(desiredAcceleration=0., shouldStop=False, desiredVelocity=2.))
    radar = NS(leadOne=NS(status=True, radar=False, modelProb=.95), mdMonoTime=950_000_000,
               carStateMonoTime=900_000_000)
    sm = Inputs(modelV2=model, radarState=radar, carrotMan=NS(trafficState=0), carControl=NS(orientationNED=[]),
                carState=NS(vEgo=2., aEgo=0., vCruise=30., vCluRatio=1., standstill=False, steeringAngleDeg=0.),
                controlsState=NS(longControlState=lp.LongCtrlState.off, forceDecel=False),
                selfdriveState=NS(enabled=True, personality=1, experimentalMode=False), liveParameters=NS(angleOffsetDeg=0.))
    sm.updated = sm.seen = sm.alive = dict.fromkeys(sm, True)
    sm.valid = dict(sm.alive, radarState=False)
    sm.logMonoTime = dict(modelV2=900_000_000, radarState=500_000_000, carrotMan=0)
    self.enterContext(patch.object(lp.effective_radar_state.__globals__['time'], 'monotonic_ns',
                                   return_value=1_000_000_000))
    carrot = NS(mode='acc', update=Mock(return_value=30.), soft_hold_active=False, jerk_factor_apply=1.,
                get_carrot_accel=lambda v: 1., xState=NS(value=0), trafficState=NS(value=1), myDrivingMode=NS(value=1),
                stopSignCount=12, tlFusionMode=2, trafficLightSpeedCap=None,
                extTrafficState=0, extTrafficStateT=0., visTrafficState=1, visTrafficAge=.15,
                visTrafficSourceKind='camera_live', tlGateOpenPrev=True, events=NS(to_msg=lambda: []))
    pm = Mock()
    self.enterContext(patch.object(lp.messaging, 'new_message', side_effect=lambda _: NS(logMonoTime=10**9, longitudinalPlan=NS())))

    def tick():
      sm.frame += 1
      pm.reset_mock()
      planner.update(sm, carrot)
      self.assertIs(carrot.update.call_args.kwargs['radar_state'], planner.effective_radar_state)
      self.assertIs(mpc.update.call_args.args[2], planner.effective_radar_state)
      planner.publish(sm, pm, carrot)
      pm.send.assert_called_once()
      name, msg = pm.send.call_args.args
      self.assertEqual(name, 'longitudinalPlan')
      self.assertTrue(msg.valid)
      return vars(msg.longitudinalPlan)

    with patch.object(lp, '_diagnostics_enabled', False):
      before = tick()
      self.assertIsNone(getattr(planner, 'perception_diagnostics', None))
    self.assertEqual(before, tick())
    self.assertTrue(before['hasLead'])
    self.assertIsNot(planner.effective_radar_state, radar)
    d = getattr(planner, 'perception_diagnostics', None)
    self.assertIsNotNone(d)
    self.assertEqual((d['selected'], d['lead_source'], d['traffic_source']), ('modelV2', 'unknown', 'unknown'))
    self.assertEqual((d['radar_status'], d['radar_flag'], d['radarState']['valid']), (True, False, False))
    self.assertEqual(d['radarState']['age_s'], .5)
    self.assertIsNone(d['carrotMan']['age_s'])
    self.assertEqual((d['vision_cached_age_s'], d['traffic_state'], d['x_state'], d['should_stop']), (.15, 1, 0, False))
    self.assertEqual((d['model_stop_count'], d['fusion_mode'], d['traffic_cap_present']), (12, 2, False))
    # A fresh valid radar payload is preferred even when it was not updated on this control tick.
    sm.valid['radarState'] = True
    sm.logMonoTime['radarState'] = 950_000_000
    self.assertTrue(tick()['hasLead'])
    self.assertIs(planner.effective_radar_state, radar)
    self.assertEqual(planner.perception_diagnostics['selected'], 'radarState')
    # Invalid or timed-out radar falls back to a fresh model lead, never the old payload.
    sm.alive['radarState'] = False
    self.assertTrue(tick()['hasLead'])
    self.assertIsNot(planner.effective_radar_state, radar)
    self.assertEqual(planner.perception_diagnostics['selected'], 'modelV2')
    sm.alive['radarState'] = True
    radar.leadOne.status = False
    self.assertTrue(tick()['hasLead'])
    d = planner.perception_diagnostics
    self.assertEqual((d['selected'], d['model_slots'], d['has_lead']), ('modelV2', 1, True))
    self.assertAlmostEqual(d['modelV2']['age_s'], .1)
    model.leadsV3 = []
    self.assertFalse(tick()['hasLead'])
    self.assertEqual(planner.perception_diagnostics['selected'], 'none')
    sm.frame += 1
    planner.publish(sm, pm, carrot)
    self.assertEqual(planner.perception_diagnostics['selected'], 'unknown')
    # Diagnosis metadata failure must not suppress the original publication.
    del sm.updated
    self.assertFalse(tick()['hasLead'])
    self.assertIsNone(planner.perception_diagnostics)


if __name__ == '__main__':
  unittest.main()
