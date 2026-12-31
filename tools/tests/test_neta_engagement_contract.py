#!/usr/bin/env python3
"""Offline contract for the NETA driver engagement state machine.

The test extracts the production methods without importing cereal, Params or
CAN. It covers the user-visible transitions only; it is not a vehicle test.
"""
import ast
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS


ROOT = Path(__file__).resolve().parents[2]
CARSTATE = ROOT / 'opendbc_repo' / 'opendbc' / 'car' / 'neta' / 'carstate.py'


def extract_methods(path, names):
  src = path.read_text(encoding='utf-8')
  tree = ast.parse(src, filename=str(path))
  ns = {'time': time}
  got = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name in names:
      exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
      got.add(node.name)
  if got != set(names):
    raise AssertionError(f'missing production methods: {set(names) - got}')
  return ns


METHODS = extract_methods(CARSTATE, ('_update_acc_state_machine', '_update_safety_logic'))


class FakeState:
  def __init__(self):
    self.acc_available = False
    self.acc_off = 1
    self.acc_enabled = False
    self.lccButton = False
    self.cruise_speed = 0.0
    self._gas_th = 0.20
    self._gas_tap_seen = False
    self._start_time = 0.0
    self._brake_release_t = 0.0
    self._acc_enabled_prev = False
    self._acc_disable_t = 0.0
    self._key_add_prev = 0
    self._key_minus_prev = 0
    self._reenable_pulse = 0
    self._param_read_counter = 0
    self._dclick_lc = False
    self._gear5_last_t = -1.0
    self._gear5_cnt = 0
    self.prev_gear_pos = 0
    self.gear_shifter_raw_pre = 0
    self.steer_takeover = False
    self.lcc_steer_takeover_suspend = False
    self.lcc_auto_resume = 1
    self.steer_recenter_start_time = 0
    self.steer_torque_kf_value = 0.0
    self.debug1 = False
    self.acc_enable_cool_counter = 0
    self.curise_speed_set_cool_counter = 0
    self.acc_speed_add_up = 0
    self.acc_speed_add_down = 0
    self.acc_distance_set_cool_counter = 0
    self.lcc_aj = 4
    self.readtimedist = 0

    self._handle_force_acc_params = lambda raw: None
    self._handle_acc_speed_setting = lambda raw: None
    self._handle_acc_distance_setting = lambda raw: None
    self._init_cruise_speed = lambda raw: setattr(self, 'cruise_speed', 30.0 / 3.6)


def raw(*, gas=0.0, brake=False, gear=4, steer=0.0):
  return NS(gas=gas, brake_pressed=brake, gear_shifter_raw=gear,
            gear_pos=0, cruise_speed_add=0, cruise_speed_minus=0,
            cruise_distance_add=0, cruise_distance_minus=0,
            steering_angle_deg=steer, standstill=False)


def tick(s, r):
  METHODS['_update_acc_state_machine'](s, r)
  METHODS['_update_safety_logic'](s, r)


class EngagementContractTests(unittest.TestCase):
  def test_d_release_does_not_auto_engage(self):
    s = FakeState()
    tick(s, raw())
    self.assertFalse(s.acc_enabled)
    self.assertFalse(s.lccButton)

  def test_gas_tap_release_engages_without_brake_edge(self):
    s = FakeState()
    tick(s, raw(gas=0.30))
    self.assertFalse(s.acc_enabled, 'pressing gas alone must not engage while held')
    tick(s, raw(gas=0.0))
    self.assertTrue(s.acc_enabled)
    self.assertTrue(s.lccButton)

  def test_pending_gas_tap_is_cleared_when_leaving_drive(self):
    s = FakeState()
    tick(s, raw(gas=0.30, gear=4))
    tick(s, raw(gas=0.0, gear=3))
    self.assertFalse(s.acc_enabled)
    self.assertFalse(s.lccButton)

  def test_brake_disengages_both_and_release_does_not_resume(self):
    s = FakeState()
    s.acc_enabled = True
    s.lccButton = True
    tick(s, raw(brake=True))
    self.assertFalse(s.acc_enabled)
    self.assertFalse(s.lccButton)
    tick(s, raw(brake=False))
    self.assertFalse(s.acc_enabled)
    self.assertFalse(s.lccButton)

  def test_steering_takeover_disengages_both_and_gas_restores(self):
    s = FakeState()
    s.acc_enabled = True
    s.lccButton = True
    s.steer_takeover = True
    tick(s, raw())
    self.assertFalse(s.acc_enabled)
    self.assertFalse(s.lccButton)
    s.steer_takeover = False
    tick(s, raw(gas=0.30))
    tick(s, raw(gas=0.0))
    self.assertTrue(s.acc_enabled)
    self.assertTrue(s.lccButton)


if __name__ == '__main__':
  unittest.main()
