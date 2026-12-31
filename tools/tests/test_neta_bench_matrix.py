#!/usr/bin/env python3
"""Offline matrix for the NETA engagement and authorization bench contract.

This is a deterministic pre-bench check. It uses the production engagement
methods and ControlGuard with synthetic messages; it never opens CAN, Panda,
VisionIPC, or a device path.
"""
import time
import unittest

from tools.tests.test_neta_engagement_contract import FakeState, raw, tick
from tools.tests.test_neta_control_guard import ControlGuard


class NetaBenchMatrixTests(unittest.TestCase):
  def test_engagement_matrix(self):
    cases = []

    s = FakeState()
    tick(s, raw())
    cases.append(('D 松刹车', not s.acc_enabled and not s.lccButton))

    s = FakeState()
    tick(s, raw(gas=0.30))
    cases.append(('油门保持', not s.acc_enabled))
    tick(s, raw(gas=0.0))
    cases.append(('油门释放', s.acc_enabled and s.lccButton))

    tick(s, raw(brake=True))
    cases.append(('踩刹车退出', not s.acc_enabled and not s.lccButton))
    tick(s, raw(brake=False))
    cases.append(('松刹车不恢复', not s.acc_enabled and not s.lccButton))

    s = FakeState()
    s.acc_enabled = True
    s.lccButton = True
    s.steer_takeover = True
    tick(s, raw())
    cases.append(('方向盘接管退出', not s.acc_enabled and not s.lccButton))
    s.steer_takeover = False
    tick(s, raw(gas=0.30))
    tick(s, raw(gas=0.0))
    cases.append(('接管后油门恢复', s.acc_enabled and s.lccButton))

    s = FakeState()
    tick(s, raw(gas=0.30, gear=4))
    tick(s, raw(gas=0.0, gear=3))
    cases.append(('换出D挡清除待释放点按', not s.acc_enabled and not s.lccButton))

    self.assertTrue(all(ok for _, ok in cases), cases)

  def test_guard_rearm_brake_neutral_stale_sequence(self):
    now = 10_000_000_000
    # Import the fixture lazily so this remains a lightweight standalone test.
    from tools.tests.test_neta_control_guard import TestNetaControlGuard
    cc, cs, cp, can = TestNetaControlGuard()._fixture(now)
    guard = ControlGuard()

    # The first active request must not bypass the inactive-edge rearm.
    cc.longActive = True
    self.assertFalse(guard.update(cc, cs, cp, can, now).longitudinal)
    cc.longActive = False
    guard.update(cc, cs, cp, can, now)
    cc.longActive = True
    self.assertTrue(guard.update(cc, cs, cp, can, now).longitudinal)

    # Brake forces a neutral request and requires a fresh enable edge.
    cs.out.brakePressed = True
    cc.longActive = False
    guard.update(cc, cs, cp, can, now)
    cs.out.brakePressed = False
    cs.acc_enabled = False
    cc.longActive = True
    self.assertFalse(guard.update(cc, cs, cp, can, now).longitudinal)

    # Restore the driver request and verify a new edge can re-arm.
    cs.acc_enabled = True
    cc.longActive = False
    guard.update(cc, cs, cp, can, now)
    cc.longActive = True
    self.assertTrue(guard.update(cc, cs, cp, can, now).longitudinal)

    # Neutral and stale RX both fail closed.
    cs.out.gearShifter = 'neutral'
    self.assertFalse(guard.update(cc, cs, cp, can, now).longitudinal)
    cs.out.gearShifter = 'drive'
    cs._neta_rx_times[(0, 0x0B1)] = now - 300_000_000
    self.assertFalse(guard.update(cc, cs, cp, can, now).longitudinal)


if __name__ == '__main__':
  unittest.main(verbosity=2)
