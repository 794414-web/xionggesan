import importlib.util
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace

_GUARD_PATH = Path(__file__).resolve().parents[2] / 'opendbc_repo' / 'opendbc' / 'car' / 'neta' / 'control_guard.py'
_SPEC = importlib.util.spec_from_file_location('neta_control_guard_standalone', _GUARD_PATH)
_guard = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _guard
_SPEC.loader.exec_module(_guard)
ControlGuard = _guard.ControlGuard
build_193_bytes = _guard.build_193_bytes
clear_longitudinal_08e = _guard.clear_longitudinal_08e
control_type_08e = _guard.control_type_08e
fresh = _guard.fresh
parser_metadata = _guard.parser_metadata
set_control_type_08e = _guard.set_control_type_08e
limit_steer_angle_to_safety = _guard.limit_steer_angle_to_safety
steer_rate_step_counts = _guard.steer_rate_step_counts


class TestNetaControlGuard(unittest.TestCase):
  def test_panda_rate_table_is_conservative_and_invalid_inputs_deny(self):
    self.assertEqual(steer_rate_step_counts(20.0, 'up'), 1)
    self.assertEqual(steer_rate_step_counts(20.0, 'down'), 4)
    self.assertEqual(steer_rate_step_counts(0.0, 'up'), 33)
    self.assertEqual(steer_rate_step_counts(0.0, 'down'), 44)
    self.assertEqual(steer_rate_step_counts(-1.0, 'up'), 0)
    self.assertEqual(steer_rate_step_counts(float('nan'), 'up'), 0)
    self.assertEqual(limit_steer_angle_to_safety(1.0, 0.0, 0.0, 20.0), 0.1)
    self.assertIsNone(limit_steer_angle_to_safety(float('nan'), 0.0, 0.0, 20.0))

  def test_rate_limiter_tracks_measured_and_previous_on_wire_angle(self):
    previous = 0.0
    measured = 0.0
    outputs = []
    for _ in range(5):
      output = limit_steer_angle_to_safety(20.0, measured, previous, 20.0)
      self.assertIsNotNone(output)
      outputs.append(output)
      self.assertLessEqual(round((output - measured) * 10), 1)
      previous = output
      measured = output
    self.assertEqual(outputs, [0.1, 0.2, 0.3, 0.4, 0.5])

  def test_rate_limiter_releases_when_feedback_and_history_diverge(self):
    self.assertIsNone(limit_steer_angle_to_safety(20.0, 0.0, 5.0, 20.0))
    self.assertIsNone(limit_steer_angle_to_safety(0.0, 0.0, 5.0, 20.0))

  def test_type_nibble_contract_and_preservation(self):
    cases = ((False, False, 0), (True, False, 2), (False, True, 3), (True, True, 3))
    for lat, lon, expected in cases:
      with self.subTest(lat=lat, lon=lon):
        self.assertEqual(control_type_08e(lat, lon), expected)
        data = bytearray(16)
        data[1] = 0x87
        result = set_control_type_08e(data, lat, lon)
        self.assertEqual((result[1] >> 3) & 0x0F, expected)
        self.assertEqual(result[1] & ~0x78, 0x87)

  def test_neutralize_longitudinal_preserves_lateral_only_request(self):
    data = bytearray([0xFF] * 16)
    data[0] = 1
    data[1] = (data[1] & ~0x78) | 0x18
    data[12] = (data[12] & 0xE0) | 0x19
    data[14] |= 0x10
    result = clear_longitudinal_08e(data)
    self.assertTrue(result[0] & 1)
    self.assertEqual((result[1] >> 3) & 0x0F, 2)
    self.assertEqual(result[12] & 0x1F, 0)
    self.assertEqual(result[14] & 0x10, 0)
    self.assertEqual(((result[13] << 3) | (result[14] >> 5)), 1023)

  def test_neutralize_no_lateral_request_has_type_zero(self):
    data = bytearray([0xFF] * 16)
    data[0] = 0
    result = clear_longitudinal_08e(data)
    self.assertEqual((result[1] >> 3) & 0x0F, 0)

  def test_build_193_preserves_status_and_neutralizes_active_fields(self):
    stock = bytearray(64)
    stock[3] = 0xA0
    stock[6] = 0xC0
    active = build_193_bytes(stock, True, 80, False)
    self.assertEqual(active[3] & 0x07, 2)
    self.assertEqual(active[4], 80)
    self.assertEqual(active[6] & 1, 1)
    self.assertEqual(active[6] & 0xC0, 0xC0)
    neutral = build_193_bytes(active, False)
    self.assertEqual(neutral[3] & 0x07, 0)
    self.assertEqual(neutral[4], 0)
    self.assertEqual(neutral[6] & 1, 0)
    self.assertEqual(neutral[6] & 0xC0, 0xC0)

  def test_freshness_rejects_future_stale_and_missing_timestamps(self):
    now = 1_000_000_000
    self.assertTrue(fresh(now - 100_000_000, now))
    self.assertFalse(fresh(now - 200_000_001, now))
    self.assertFalse(fresh(now + 1, now))
    self.assertFalse(fresh(None, now))

  def test_parser_metadata_uses_only_accepted_frames_and_source_timestamps(self):
    now = 5_000_000_000
    accepted = {0x08E: bytes(range(16)), 0x193: bytes(64)}
    ts = {0x08E: {'sig': now - 10}, 0x193: {'sig': now - 20},
          0x0B1: {'sig': now - 30}}
    fields = {0x08E: {f'STOCK_B{i}': i for i in range(16)},
              0x193: {f'STOCK_B{i}': 0 for i in range(64)}}
    pt = SimpleNamespace(ts_nanos={0x0B1: {'sig': now - 30}}, accepted_raw_frames={})
    cam = SimpleNamespace(ts_nanos=ts, accepted_raw_frames=accepted, vl=fields)
    times, frames = parser_metadata(pt, cam)
    self.assertEqual(times[(2, 0x08E)], now - 10)
    self.assertEqual(times[(2, 0x193)], now - 20)
    self.assertNotIn((0, 0x0B1), times)
    self.assertEqual(frames[0x08E], accepted[0x08E])
    self.assertEqual(frames[0x193], accepted[0x193])
    cam.accepted_raw_frames[0x08E] = bytes(15)
    times, frames = parser_metadata(pt, cam)
    self.assertNotIn((2, 0x08E), times)
    self.assertNotIn(0x08E, frames)

  def _fixture(self, now):
    times = {(0, address): now - 50_000_000 for address in
             (0x0B1, 0x0B2, 0x0C5, 0x0E3, 0x0E5, 0x12B, 0x12D)}
    times.update({(2, 0x08E): now - 50_000_000, (2, 0x193): now - 50_000_000})
    cruise = SimpleNamespace(epsAvailable=True, idbEPBActive=False)
    out = SimpleNamespace(canValid=True, canTimeout=False, gearShifter='drive',
                          brakePressed=False, gasPressed=False, parkingBrake=False,
                          vEgo=10.0, steeringAngleDeg=0.0, steeringAngleOffsetDeg=0.0,
                          steerFaultTemporary=False, steerFaultPermanent=False,
                          steeringPressed=False, cruiseState=cruise)
    cs = SimpleNamespace(out=out, _neta_rx_times=times,
                         _neta_cam_frames={0x08E: bytes(16), 0x193: bytes(64)},
                         _neta_command_valid=True, acc_enabled=True)
    cp = SimpleNamespace(openpilotLongitudinalControl=True)
    can = SimpleNamespace(ECAN=0, CAM=2)
    cc = SimpleNamespace(enabled=True, latActive=False, longActive=False,
                         actuators=SimpleNamespace(accel=0.0, steeringAngleDeg=0.0))
    return cc, cs, cp, can

  def test_authorization_requires_off_then_enable_and_rearms_after_failure(self):
    now = 10_000_000_000
    cc, cs, cp, can = self._fixture(now)
    guard = ControlGuard()
    self.assertFalse(guard.update(cc, cs, cp, can, now).lateral)
    cc.latActive = True
    self.assertTrue(guard.update(cc, cs, cp, can, now).lateral)
    cs._neta_rx_times[(0, 0x0B1)] = now - 300_000_000
    self.assertFalse(guard.update(cc, cs, cp, can, now).lateral)
    cs._neta_rx_times[(0, 0x0B1)] = now - 10_000_000
    self.assertFalse(guard.update(cc, cs, cp, can, now).lateral)
    cc.latActive = False
    self.assertFalse(guard.update(cc, cs, cp, can, now).lateral)
    cc.latActive = True
    self.assertTrue(guard.update(cc, cs, cp, can, now).lateral)

  def test_invalid_mapping_and_driver_override_fail_closed(self):
    now = 10_000_000_000
    cc, cs, cp, can = self._fixture(now)
    cc.latActive = True
    guard = ControlGuard()
    guard.update(cc, cs, cp, can, now)
    bad_bus = SimpleNamespace(ECAN=1, CAM=2)
    self.assertFalse(guard.update(cc, cs, cp, bad_bus, now).lateral)
    cc.latActive = False
    guard.update(cc, cs, cp, can, now)
    cc.latActive = True
    cs.out.brakePressed = True
    self.assertFalse(guard.update(cc, cs, cp, can, now).lateral)


if __name__ == '__main__':
  unittest.main()
