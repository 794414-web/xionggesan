"""Q8B only: run with -I -B in an isolated read-only /app using the selected source tree.

Synthetic inputs, real update/update_navi and cereal. No real sockets, IPC, threads,
Params, services or vehicle; not a control-chain, ETA or hardware validation.
"""
import hashlib
import logging
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

if (__name__ != "__main__" or not sys.flags.isolated or not sys.dont_write_bytecode or sys.platform != "linux" or
    os.uname().machine != 'aarch64' or Path.cwd() != Path('/app') or
    not os.statvfs('/app').f_flag & os.ST_RDONLY):
  raise RuntimeError('Q8B offline read-only harness only')


def forbidden(*args, **kwargs):
  raise RuntimeError('no live I/O in the navigation fixture')


def audit(event, args):
  if event.startswith('socket.') or event in ('os.system', 'subprocess.Popen'):
    forbidden()


sys.addaudithook(audit)
threading.Thread.start = forbidden
sys.path.insert(0, '/app')
logger = logging.Logger('offline')
sys.modules['openpilot.common.swaglog'] = NS(log=logger, cloudlog=logger)
from openpilot.common import params
params.Params = forbidden
from cereal import messaging, log
messaging.SubMaster = messaging.PubMaster = messaging.sub_sock = messaging.pub_sock = forbidden
sys.modules['openpilot.selfdrive.carrot.amap_navi'] = NS(AmapNaviServ=forbidden)
from openpilot.selfdrive.carrot import carrot_serv as cs, carrot_man as cm

for module in (cs, cm, messaging):
  file = Path(module.__file__).resolve()
  print(file.relative_to('/app'), hashlib.sha256(file.read_bytes()).hexdigest())


class Settings:
  def __init__(self, *args):
    self.values = dict(IsMetric=1, AutoCurveSpeedLowerLimit=30, MapTurnSpeedFactor=100,
                       AutoNaviSpeedDecelRate=100, AutoNaviSpeedSafetyFactor=100,
                       AutoTurnControl=0, AutoTurnControlSpeedTurn=20, AutoTurnControlTurnEnd=2,
                       AutoRoadSpeedLimitOffset=5, LanguageSetting='main_zh-CHS')

  def get(self, key): return str(self.values.get(key, 0))
  def get_int(self, key): return int(self.get(key))
  def get_bool(self, key): return bool(self.get_int(key))
  def get_float(self, key): return float(self.get(key))


class State(dict):
  def __init__(self):
    super().__init__()
    self.alive, self.valid, self.updated = {}, {}, {}
    for name in ['carState', 'selfdriveState', 'carControl', 'navInstruction', 'radarState', 'modelV2']:
      self[name] = getattr(messaging.new_message(name), name)
      self.alive[name] = self.valid[name] = self.updated[name] = name not in ('navInstruction', 'carControl')
    self['modelV2'].meta.modelTurnSpeed = 250.
    self['gpsLocation'] = None


class Publications(unittest.TestCase):
  def setUp(self):
    self.now = 100.
    self.enterContext(patch.object(cs, 'time', NS(monotonic=lambda: self.now)))
    self.enterContext(patch.object(cs, 'Params', Settings))
    self.s = cs.CarrotServ()
    self.sm = State()

  def tick(self):
    events = []

    def receive(name, message):
      with log.Event.from_bytes(message.to_bytes()) as event:
        self.assertEqual(event.which(), name)
        events.append((name, event.valid, getattr(event, name).to_dict()))

    self.s.update_navi('', self.sm, NS(send=receive), 250., [], [], 300., 'gpsLocation')
    self.assertEqual([name for name, _, _ in events], ['carrotMan', 'navInstructionCarrot'])
    self.assertTrue(events[0][1])
    self.assertEqual(events[0][2]['atcType'], 'none', 'disabled ATC must stay disabled')
    return events[0][2], events[1][1], events[1][2]

  def test_zero_switch_is_display_only_and_never_reuses_a_distance(self):
    self.s.update(dict(nRoadLimitSpeed=30, nTBTTurnType=12, nTBTDist=35, nTBTTurnTypeNext=13, nTBTDistNext=90))
    self.assertEqual(self.tick()[0]["xDistToTurn"], 35)
    self.s.update(dict(nRoadLimitSpeed=30, nTBTTurnType=13, nTBTDist=0))
    car, valid, instr = self.tick()
    self.assertTrue(valid)
    self.assertEqual((instr["maneuverModifier"], instr["maneuverDistance"]), ("right", 0.))
    self.assertEqual((car["xTurnInfo"], car["xDistToTurn"], self.s.xTurnInfoNext, self.s.xDistToTurnNext), (-1, 0, -1, 0))
    self.now += 3
    self.assertFalse(self.tick()[1])

  def test_partial_cancel_and_malformed_turn_cannot_resurrect(self):
    for bad in (dict(nTBTTurnType=13), dict(nTBTDist=7), dict(nTBTDist=9, nTBTTurnType=13),
                dict(nTBTTurnType=-1, nTBTDist=0), dict(nRoadLimitSpeed=40),
                *(dict(nRoadLimitSpeed=40, nTBTTurnType=13, nTBTDist=d) for d in (None, False, -2, 1.5, float("nan"), "?"))):
      with self.subTest(packet=bad):
        self.s.update(dict(nRoadLimitSpeed=40, nTBTTurnType=12, nTBTDist=35))
        self.tick()
        self.s.update(bad)
        self.sm["selfdriveState"].distanceTraveled += 0.5
        car, valid, _ = self.tick()
        self.assertEqual((car["xTurnInfo"], car["xDistToTurn"], valid), (-1, 0, False))
    self.s.update(dict(nRoadLimitSpeed=40, nTBTTurnType=13, nTBTDist=70))
    self.tick()
    self.s.update(dict(carrotIndex=3))
    self.sm["selfdriveState"].distanceTraveled += 5.
    car, valid, instr = self.tick()
    self.assertEqual((car["xTurnInfo"], car["xDistToTurn"], valid, instr["maneuverDistance"]), (2, 65, True, 65.))

  def test_modes_and_distance_limit_are_not_enabled_by_a_packet(self):
    for mode in (0, 1, 2, 3):
      self.s.params.values["AutoTurnControl"] = mode
      self.s.update(dict(nRoadLimitSpeed=30, nTBTTurnType=12, nTBTDist=80))
      self.s.update_navi("", self.sm, NS(send=lambda *_: None), 250., [], [], 300., "gpsLocation")
      self.assertEqual(self.s.xDistToTurnMax, 0)
      self.assertEqual(self.s.atcType, "turn left prepare" if mode in (1, 2) else "none")
      self.s.update(dict(nRoadLimitSpeed=30, nTBTTurnType=13, nTBTDist=0))
      self.s.update_navi("", self.sm, NS(send=lambda *_: None), 250., [], [], 300., "gpsLocation")
      self.assertEqual(self.s.atcType, "none")

  def test_position_pair_source_expiry_and_recovery(self):
    self.sm["gpsLocation"] = NS(hasFix=False)
    self.sm.updated.update(gpsLocation=False, carControl=True)
    for bad in ({}, {"vpPosPointLat": 31.}, {"vpPosPointLat": 0., "vpPosPointLon": 0.},
                {"vpPosPointLat": 31., "vpPosPointLon": float("inf")}, {"vpPosPointLat": True, "vpPosPointLon": 121.}):
      self.s.update(dict(nRoadLimitSpeed=40, vpPosPointLat=31., vpPosPointLon=121.))
      self.assertEqual(self.tick()[0]["xPosLat"], 31.)
      self.assertEqual(self.s.position_source, "navigation")
      self.s.update(dict(nRoadLimitSpeed=40, **bad))
      self.sm["carState"].vEgo = 6.
      self.now += .2
      car = self.tick()[0]
      self.assertEqual((car["xPosLat"], car["xPosLon"], self.s.position_source), (0., 0., "none"))
    self.s.update(dict(latitude=32., longitude=119., accuracy=5.))
    car = self.tick()[0]
    self.assertEqual((car["xPosLat"], car["xPosLon"], self.s.position_source), (32., 119., "phone"))
    self.s.update(dict(latitude=33.))
    self.assertEqual(self.tick()[0]["xPosLon"], 0.)
    self.s.update(dict(nRoadLimitSpeed=50, vpPosPointLat=31., vpPosPointLon=121., nPosAngle=0.))
    self.tick()
    self.now += .5
    self.tick()
    self.assertTrue(self.s.position_estimated)
    self.sm.updated["carControl"] = False
    self.now += 5
    self.assertEqual(self.tick()[0]["xPosLat"], 0.)
    self.assertEqual(self.s.position_source, "none")

  def test_no_heading_cannot_borrow_a_previous_heading_or_project(self):
    self.sm["gpsLocation"] = NS(hasFix=False)
    self.sm.updated.update(gpsLocation=False, carControl=True)
    self.sm["carState"].vEgo = 8.
    self.s.update(dict(latitude=31., longitude=121., accuracy=4., heading=90.))
    self.tick()
    self.assertTrue(self.s.has_current_position(self.now, require_heading=True))
    self.s.update(dict(nRoadLimitSpeed=40, vpPosPointLat=32., vpPosPointLon=119.))
    self.now += .5
    car, _, _ = self.tick()
    self.assertEqual((car["xPosLat"], car["xPosLon"]), (32., 119.))
    self.assertFalse(self.s.position_estimated)
    self.assertTrue(self.s.has_current_position(self.now))
    self.assertFalse(self.s.has_current_position(self.now, require_heading=True))
    worker = NS(carrot_serv=self.s, navi_points_active=True, navd_active=False, active_carrot_last=0)
    with patch.object(cm, "SHAPELY_AVAILABLE", True), patch.object(cm, "time", NS(monotonic=lambda: self.now)):
      self.assertEqual(cm.CarrotMan.carrot_navi_route(worker), ([], [], 300))
    self.s.update(dict(nRoadLimitSpeed=40, vpPosPointLat=32., vpPosPointLon=119., nPosAngle=0.))
    self.now += 1.
    self.assertGreater(self.tick()[0]["xPosLat"], 32.)
    self.assertTrue(self.s.has_current_position(self.now, require_heading=True))
    self.s.update(dict(vpPosPointLon=0.))
    self.assertFalse(self.s.has_current_position(self.now))
    self.assertEqual(self.tick()[0]["xPosLat"], 0.)

  def test_low_limit_after_debounce_with_active_offset(self):
    # Reproduce the old board branch, not just the independent cap helper.
    for _ in range(6):
      self.s.update(dict(nRoadLimitSpeed=25, nTBTTurnType=-1, nTBTDist=0))
    car, valid, _ = self.tick()
    self.assertGreaterEqual(car["activeCarrot"], 2)
    self.assertEqual((car["nRoadLimitSpeed"], car["desiredSpeed"], valid), (25, 25, False))

  def test_device_fallback_waits_for_valid_fix_and_does_not_renew_from_cache(self):
    self.sm["gpsLocation"] = NS(hasFix=True, latitude=32., longitude=118., bearingDeg=0.)
    self.sm.updated.update(gpsLocation=True, carControl=True)
    self.sm.valid["gpsLocation"] = True
    self.s.update(dict(nRoadLimitSpeed=40, vpPosPointLat=31., vpPosPointLon=121.))
    self.tick()
    self.assertEqual(self.s.position_source, "navigation")
    self.now += 3.
    self.sm.valid["gpsLocation"] = False
    self.tick()
    self.assertEqual(self.s.position_source, "navigation")
    self.sm.valid["gpsLocation"] = True
    self.assertEqual(self.tick()[0]["xPosLon"], 118.)
    self.assertEqual(self.s.position_source, "device")
    self.assertFalse(self.s.position_estimated)
    self.sm.updated["gpsLocation"] = False
    self.now += 5.1
    self.assertEqual(self.tick()[0]["xPosLon"], 0.)

  def test_heartbeat_cannot_extend_business_or_display_ttl(self):
    self.s.update(dict(nRoadLimitSpeed=60, nTBTTurnType=12, nTBTDist=75))
    self.assertEqual(self.tick()[0]["xTurnInfo"], 1)
    self.now += 3.
    self.s.update(dict(carrotIndex=1))
    car, valid, _ = self.tick()
    self.assertEqual((car["xTurnInfo"], car["xDistToTurn"], valid), (-1, 0, False))

  def test_stale_or_cleared_fix_is_not_a_route_origin(self):
    self.sm["gpsLocation"] = NS(hasFix=False)
    self.sm.updated.update(gpsLocation=False, carControl=True)
    self.s.update(dict(nRoadLimitSpeed=40, vpPosPointLat=31., vpPosPointLon=121.))
    self.tick()
    self.assertTrue(self.s.has_current_position(self.now))
    self.assertFalse(self.s.has_current_position(self.now+5.1))
    self.s.update(dict(nRoadLimitSpeed=40, vpPosPointLat=31.))
    self.assertFalse(self.s.has_current_position(self.now))
    worker = NS(carrot_serv=self.s, navi_points_active=True, navd_active=False, active_carrot_last=0)
    with patch.object(cm, "SHAPELY_AVAILABLE", True):
      self.assertEqual(cm.CarrotMan.carrot_navi_route(worker), ([], [], 300))
      self.assertTrue(worker.navi_points_active)
      self.s.active_carrot = 0
      self.assertEqual(cm.CarrotMan.carrot_navi_route(worker), ([], [], 300))
      self.assertFalse(worker.navi_points_active)

  def test_malformed_road_data_does_not_preserve_old_turn(self):
    self.s.update(dict(nRoadLimitSpeed=40, nTBTTurnType=12, nTBTDist=45))
    self.tick()
    with self.assertRaises(ValueError):
      self.s.update(dict(nRoadLimitSpeed="bad", nTBTTurnType=13, nTBTDist=50))
    car, valid, _ = self.tick()
    self.assertEqual((car["xTurnInfo"], valid), (-1, False))

  def test_snapshot_ignores_untrusted_counter_keys_and_nonfinite_does_not_renew(self):
    from openpilot.selfdrive.experience.assistant.status import AssistantStatus
    from openpilot.selfdrive.experience.assistant.diagnostics import _input_counts, _public_snapshot
    status = AssistantStatus()
    worker = NS(_assistant_navigation_status=status, _assistant_navigation_writer=NS(publish=lambda _: None))
    cm.CarrotMan._observe_assistant_navigation(worker, dict(nRoadLimitSpeed=40, nTBTDist=float("inf"), nTBTTurnType=12))
    row = _public_snapshot(status)["layers"]["navigation"]
    self.assertEqual((row["received"], row["accepted"], row["input_counts"]["turn_invalid"]), (1, 0, 1))
    self.assertEqual(_input_counts({"input_counts": {"fake": 1, "turn_zero": True}}), {"turn_zero": 0})

  def test_page_separates_default_from_value(self):
    from openpilot.selfdrive.carrot import cfif
    for key, default, value in (("AutoTurnControl", "0", "2"), ("AutoRoadSpeedLimitOffset", "-1", "0")):
      spec = cfif.CONFIG_DEFS[key]
      self.assertIn("注册默认值：" + default, spec["name"])
      self.assertEqual(cfif.fmt_display(spec, value), value)
      self.assertEqual(cfif.fmt_display(spec, None), "未设置")

  def test_partial_fields_do_not_refresh_accepted_tbt(self):
    from openpilot.selfdrive.experience.assistant.status import AssistantStatus
    from openpilot.selfdrive.experience.assistant.diagnostics import _public_snapshot
    status = AssistantStatus(clock_ns=lambda: int(self.now * 1e9))
    worker = NS(_assistant_navigation_status=status, _assistant_navigation_writer=NS(publish=lambda _: None))
    def feed(**kw):
      cm.CarrotMan._observe_assistant_navigation(worker, kw)
      return _public_snapshot(status)["layers"]["navigation"]
    first = feed(nRoadLimitSpeed=40, nTBTTurnType=12, nTBTDist=32, vpPosPointLat=31.25, vpPosPointLon=121.25)
    self.now += 1
    feed(nRoadLimitSpeed=40, nTBTTurnType=13)
    feed(nTBTDist=0)
    feed(vpPosPointLat=31.25)
    feed(carrotIndex=5)
    row = feed(nRoadLimitSpeed=40)
    self.assertEqual((row["received"], row["accepted"]), (5, 1))
    self.assertEqual(row["last_received_mono_ns"], first["last_received_mono_ns"])
    feed(nTBTTurnType=13, nTBTDist=0)
    row = feed(nTBTTurnType=-1, nTBTDist=0)
    counts = row["input_counts"]
    self.assertEqual([counts[k] for k in ("turn_partial", "turn_missing", "turn_zero", "turn_clear", "position_partial")], [2, 2, 1, 1, 1])
    self.assertNotIn("31.25", str(row))
    self.assertNotIn("121.25", str(first))


if __name__ == "__main__":
  unittest.main(verbosity=2)
