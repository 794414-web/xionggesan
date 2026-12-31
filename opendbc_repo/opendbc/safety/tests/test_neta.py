#!/usr/bin/env python3
"""Real C NETA safety contract tests (stdlib + native ctypes harness).

Run 在线完善_20261212/neta/run_native.py. The runner rebuilds the real safety.h
before injection; never silently loads the old libsafety.so. Signal fixtures
use a generic Motorola DBC encoder, independently of the C masks under test.
"""
import re
from pathlib import Path
import unittest

NATIVE_SAFETY = None
DBC_PATH = Path(__file__).resolve().parents[2] / 'dbc' / 'neta_s_canfd.dbc'


def read_dbc():
  messages = {}
  current = None
  for line in DBC_PATH.read_text(encoding='utf-8').splitlines():
    m = re.match(r'BO_ (\d+) (\w+): (\d+)', line)
    if m:
      current = int(m[1])
      messages[current] = {'length': int(m[3]), 'signals': {}}
    s = re.match(r'\s*SG_ (\w+)\s*:\s*(\d+)\|(\d+)@([01])([+-]) \(([^,]+),([^\)]+)\)', line)
    if s and current is not None:
      messages[current]['signals'][s[1]] = (int(s[2]), int(s[3]), int(s[4]), s[5], float(s[6]), float(s[7]))
  return messages


DBC = read_dbc()


def frame(addr, **signals):
  dat = bytearray(DBC[addr]['length'])
  for name, value in signals.items():
    start, size, endian, sign, scale, offset = DBC[addr]['signals'][name]
    raw = int(round((value - offset) / scale))
    if sign == '-' and raw < 0:
      raw += 1 << size
    assert 0 <= raw < (1 << size), (name, value)
    bit = start
    for i in range(size):
      src = i if endian else size - 1 - i
      if raw & (1 << src):
        dat[bit // 8] |= 1 << (bit % 8)
      bit = bit + 1 if endian else (bit + 15 if bit % 8 == 0 else bit - 1)
  return dat


def measured(angle=0, valid=1):
  return frame(0xB1, EPS1_SteeringAngle=angle, EPS1_SteeringAngleValid=valid,
               EPS1_TorsionBarTorque=0, EPS1_TorsionBarTorqueValid=1)


def vcu(gear=4, gas=0, gear_valid=1, gas_valid=1):
  return frame(0xE3, VCU5_ActGear=gear, VCU5_ActGearValid=gear_valid,
               VCU5_AccelPosition=gas, VCU5_AccelPositionValid=gas_valid)


def switch(request=0, valid=1):
  return frame(0x114, CS1_GearPositionReqSt=request, CS1_GearPositionReqStInv=7-request,
               CS1_GearPositionReqStValid=valid)


def button(add=0, minus=0):
  return frame(0x15B, SWSM_A_CruiseSpeed_Add=add, SWSM_A_CruiseSpeed_Minus=minus)


def ring(state=0, speed=0, valid=0, aeb_status=1, main=1):
  return frame(0x193, ADCS8_ACCState=state, ADCS8_longitudCtrlSetSpeed=speed,
               ADCS8_longitudCtrlTargetValidity=valid, ADCS8_AEB_SystemStatus=aeb_status,
               ADCS8_ACCOnOffState=main)


def command(lat=False, angle=0, long=False, accel_raw=0, **overrides):
  signals = dict(ADCS2_ADAS_EPSAngleReqSt=lat, ADCS2_ADAS_EPSAngleReq=angle,
                 ADCS2_ADAS_EPSLateralCtrlType=3 if long else (2 if lat else 0),
                 ADCS2_longitudCtrlType=1 if long else 0,
                 ADCS2_LongitudCtrlAccelCtrlReq=long,
                 ADCS2_AEBTargetDeceleration=0,
                 ADCS2_LongitudCtrlTargetAccel=accel_raw * .0106875)
  signals.update(overrides)
  return frame(0x08E, **signals)


class TestNetaSafety(unittest.TestCase):
  def setUp(self):
    if NATIVE_SAFETY is None:
      raise RuntimeError('Use 在线完善_20261212/neta/run_native.py to rebuild/load real C; old .so is prohibited')
    self.safety = NATIVE_SAFETY
    self.safety.reset()

  def states(self, **changes):
    packets = {0xB1: measured(), 0xB2: frame(0xB2, EPS2_ADAS_Available=1),
               0xC5: frame(0xC5, IDB3_VehicleSpd=36, IDB3_VehicleSpdValid=1),
               0xE3: vcu(), 0xE5: frame(0xE5, IDB1_BrakePedalAppliedV=1),
               0x12B: frame(0x12B, IDB6_EPBStatus=1),
               0x12D: frame(0x12D), 0x114: switch(), 0x15B: button(),
               0x193: ring(2, 60, 1)}
    packets.update(changes)
    return packets

  def feed(self, packets=None, omit=()):
    for addr, dat in (self.states() if packets is None else packets).items():
      if addr not in omit:
        self.assertTrue(self.safety.rx(addr, dat, bus=2 if addr == 0x193 else 0))

  def engage(self, via='switch'):
    self.feed()
    self.assertFalse(self.safety.controls(), 'ready levels must not auto-authorize')
    self.assertTrue(self.safety.lib.offline_inputs_ready())
    if via == 'switch':
      self.safety.rx(0x114, switch())
      self.safety.rx(0x114, switch(5))
    else:
      self.safety.rx(0x15B, button())
      self.safety.rx(0x15B, button(add=1))
    self.assertTrue(self.safety.controls())

  def assert_controls_blocked(self):
    for bus in (0, 2):
      self.assertFalse(self.safety.tx(0x08E, command(lat=True, long=True, accel_raw=25), bus))
      self.assertFalse(self.safety.tx(0x08E, command(long=True), bus))
      self.assertEqual(self.safety.tx(0x08E, command(), bus), bus == 0, 'neutral exits are bus0-only')
    self.assertFalse(self.safety.tx(0x193, ring(2, 60, 1)))
    self.assertFalse(self.safety.tx(0x193, ring(6)))
    self.assertTrue(self.safety.tx(0x193, ring()))
    self.assertFalse(self.safety.controls())

  def test_restart_and_ready_never_authorize(self):
    self.assertFalse(self.safety.controls())
    self.assertEqual(self.safety.lib.offline_rx_count(), 10)
    self.feed()
    self.feed()
    self.assert_controls_blocked()
    self.safety.reset()
    self.assertFalse(self.safety.controls())
    self.assertFalse(self.safety.tx(0x193, ring(2, 60, 1)))

  def test_tx_cannot_engage_and_held_start_is_not_an_edge(self):
    self.feed(self.states(**{}))
    for bus in (0, 2):
      self.assertFalse(self.safety.tx(0x08E, command(long=True, accel_raw=50), bus))
      self.assertFalse(self.safety.controls())
    self.safety.reset()
    packets = self.states()
    packets[0x114] = switch(5)
    packets[0x15B] = button(add=1)
    self.feed(packets)
    self.feed(packets)
    self.assert_controls_blocked()
    self.safety.rx(0x114, switch())
    self.safety.rx(0x114, switch(5))
    self.assertTrue(self.safety.controls())

  def test_legitimate_switch_and_button_edges(self):
    for via in ('switch', 'button'):
      with self.subTest(via=via):
        self.safety.reset()
        self.engage(via)
        self.assertTrue(self.safety.tx(0x08E, command(lat=True, angle=.1, long=True, accel_raw=50), 0))
        self.assertTrue(self.safety.tx(0x193, ring(6)))
        self.assertTrue(self.safety.tx(0x193, ring(2, 60, 1)))

  def test_neutral_193_cancels_shared_lateral_and_requires_fresh_edge(self):
    self.engage()
    self.assertTrue(self.safety.tx(0x08E, command(lat=True, angle=.1, long=True, accel_raw=50), 0))
    self.assertTrue(self.safety.tx(0x193, ring(2, 60, 1)))
    self.assertTrue(self.safety.controls())
    self.assertTrue(self.safety.tx(0x193, ring()))
    self.assert_controls_blocked()
    self.assertFalse(self.safety.tx(0x08E, command(lat=True, angle=.2), 0),
                     'software must not assume lateral authority survived 0x193 neutral')
    self.safety.rx(0x114, switch())
    self.safety.rx(0x114, switch(5))
    self.assertTrue(self.safety.controls(), 'fresh physical edge may reauthorize')

  def test_longitudinal_param_and_alternative_flags(self):
    self.safety.reset(param=0)
    self.engage()
    self.assertTrue(self.safety.tx(0x08E, command(lat=True, angle=.1)))
    self.assertFalse(self.safety.tx(0x08E, command(long=True, accel_raw=10)))
    self.assertFalse(self.safety.tx(0x193, ring(2, 60, 1)))
    self.safety.lib.offline_set_alternative(1 | 4 | 8 | 16)
    self.safety.rx(0xE3, vcu(gas=6))
    self.assert_controls_blocked()

  def test_bus_length_and_unlisted_tx_rejected(self):
    self.engage()
    for bus in range(4):
      with self.subTest(addr='08e', bus=bus):
        self.assertEqual(self.safety.tx(0x08E, command(long=True, accel_raw=50), bus), bus == 0)
      with self.subTest(addr='193', bus=bus):
        self.assertEqual(self.safety.tx(0x193, ring(2, 60, 1), bus), bus == 0)
    for addr, n in ((0x08E, 8), (0x08E, 12), (0x08E, 20), (0x193, 8), (0x193, 48)):
      self.assertFalse(self.safety.tx(addr, bytes(n)))
    self.assertFalse(self.safety.tx(0x777, bytes(8)))

  def test_rx_only_frames_cannot_be_directly_transmitted(self):
    self.engage()
    for addr, data, buses in (
      (0x0B1, measured(), (0, 2)),
      (0x110, bytes(8), (0, 2)),
      (0x114, switch(5), (0, 2)),
      (0x136, bytes(16), (0,)),
    ):
      for bus in buses:
        with self.subTest(addr=hex(addr), bus=bus):
          self.assertFalse(self.safety.tx(addr, data, bus), 'RX-only/state frame must never be authored')
    # Removing direct TX must not disable the physical 0x114 RX engage edge.
    self.safety.reset()
    self.engage(via='switch')
    self.assertTrue(self.safety.controls())

  def test_15b_tx_is_disabled_until_a_rate_limited_scheduler_is_verified(self):
    self.engage()
    for bus in range(4):
      for data in (button(), button(add=1), button(minus=1), bytes(8)):
        with self.subTest(bus=bus, data=data.hex()):
          self.assertFalse(self.safety.tx(0x15B, data, bus=bus))
    # Driver button/switch receive still contributes physical engage edges.
    self.assertTrue(self.safety.controls())

  def test_accel_limits_on_authorized_bus0(self):
    self.engage()
    for accel in (-351, 201, -1023, 1024):
      self.assertFalse(self.safety.tx(0x08E, command(long=True, accel_raw=accel), 0))
    for accel in (-350, -100, 0, 100, 200):
      self.assertTrue(self.safety.tx(0x08E, command(long=True, accel_raw=accel), 0))

  def test_angle_absolute_rate_error_and_inactive_measurement(self):
    self.engage()
    for bus in (0, 2):
      for angle in (-400, 400, 20):
        self.assertFalse(self.safety.tx(0x08E, command(lat=True, angle=angle), bus))
      self.assertEqual(self.safety.tx(0x08E, command(lat=True, angle=.1), bus), bus == 0)
      self.assertFalse(self.safety.tx(0x08E, command(angle=10), bus))
    self.safety.rx(0xB1, measured(12.3))
    a = self.safety.lib.offline_angle() / 10
    self.assertTrue(self.safety.tx(0x08E, command(angle=a)))
    self.assertFalse(self.safety.tx(0x08E, command(angle=0)))

  def test_neutral_08e_has_no_lat_long_start_stop_or_aeb_residue(self):
    self.feed()
    known = {'ADCS2_longitudCtrlType':1, 'ADCS2_LongitudCtrlAccelCtrlReq':1,
             'ADCS2_LongitudCtrlDriveOff':1, 'ADCS2_LongitudCtrlDecToStopReq':1,
             'ADCS2_AEBVehicleHoldReq':1, 'ADCS2_AEBFullBrake':1,
             'ADCS2_AEBPartialBrake':1, 'ADCS2_AEB_DBSLevel':1,
             'ADCS2_AEBPrefillReq':1, 'ADCS2_AEB_JerkReq':1,
             'ADCS2_AEBTargetDeceleration':-1, 'ADCS2_AEB_JerkLevel':1,
             'ADCS2_ACC_EpbReq':1, 'ADCS2_ADAS_EPSLateralCtrlType':2}
    for bus in (0, 2):
      for name, value in known.items():
        with self.subTest(bus=bus, signal=name):
          self.assertFalse(self.safety.tx(0x08E, command(**{name:value}), bus))
      self.assertFalse(self.safety.tx(0x08E, command(accel_raw=1), bus))
      self.assertEqual(self.safety.tx(0x08E, command(), bus), bus == 0)

  def test_lateral_only_type_contract(self):
    self.engage()
    for bus in (0, 2):
      # Lateral-only uses type 2; type 3 is reserved for longitudinal+laterals.
      self.assertEqual(self.safety.tx(0x08E, command(lat=True, angle=.1, long=False), bus), bus == 0)
      self.assertFalse(self.safety.tx(0x08E, command(lat=True, angle=.1, long=False,
                                                    ADCS2_ADAS_EPSLateralCtrlType=3), bus))
      self.assertEqual(self.safety.tx(0x08E, command(lat=False, long=False), bus), bus == 0)
      self.assertFalse(self.safety.tx(0x08E, command(lat=False, long=False,
                                                    ADCS2_ADAS_EPSLateralCtrlType=2), bus))

  def test_active_request_consistency_and_aeb_always_blocked(self):
    self.engage()
    for bus in (0, 2):
      self.assertFalse(self.safety.tx(0x08E, command(long=True, ADCS2_longitudCtrlType=2), bus))
      self.assertFalse(self.safety.tx(0x08E, command(long=True, ADCS2_LongitudCtrlAccelCtrlReq=0), bus))
      self.assertFalse(self.safety.tx(0x08E, command(long=True, ADCS2_LongitudCtrlDriveOff=1,
                                                ADCS2_LongitudCtrlDecToStopReq=1), bus))
      self.assertEqual(self.safety.tx(0x08E, command(long=True, ADCS2_LongitudCtrlDriveOff=1), bus), bus == 0)
      self.safety.lib.offline_set_alternative(16)
      self.assertFalse(self.safety.tx(0x08E, command(long=True, ADCS2_AEBFullBrake=1), bus))

  def test_193_state_speed_validity_and_preserved_status(self):
    self.engage()
    for state in range(8):
      for speed in (0, 19, 20, 136, 137, 255):
        for valid in (0, 1):
          # Neutral explicitly cancels; test independently after reinitialization.
          if (state, speed, valid) == (0, 0, 0):
            continue
          expected = (state == 6 and speed == 0 and not valid) or (state == 2 and 20 <= speed <=136 and valid)
          self.assertEqual(self.safety.tx(0x193, ring(state, speed, valid)), bool(expected), (state,speed,valid))
    for status in range(4):
      self.assertTrue(self.safety.tx(0x193, ring(2, 60, 1, aeb_status=status)))
    self.assertTrue(self.safety.tx(0x193, ring(aeb_status=3)))
    self.assert_controls_blocked()

  def test_each_pedal_gear_epb_parking_brake_cancels(self):
    invalid_packets = [(0xE3,vcu(gas=6)), (0xE5,frame(0xE5, IDB1_BrakePedalApplied=1,IDB1_BrakePedalAppliedV=1)),
                       *((0xE3,vcu(gear=g)) for g in (0,1,2,3,5,7)),
                       *((0x12B,frame(0x12B,IDB6_EPBStatus=s)) for s in (0,2,3,4,5,6,7)),
                       (0x12D,frame(0x12D,IDB7_DynParkBrkByIDBActive=1))]
    for addr,data in invalid_packets:
      with self.subTest(addr=hex(addr), data=data.hex()):
        self.safety.reset()
        self.engage()
        self.safety.lib.offline_set_alternative(1|4|8|16)
        self.safety.rx(addr,data)
        self.assert_controls_blocked()
        self.feed()  # Physical fault clearing is not another engage event.
        self.assertFalse(self.safety.controls())
        self.safety.rx(0x114,switch())
        self.safety.rx(0x114,switch(5))
        self.assertTrue(self.safety.controls())

  def test_invalid_quality_and_bad_length_cancels_without_reauthorization(self):
    invalid = [(0xB1,measured(valid=0)), (0xC5,frame(0xC5,IDB3_VehicleSpd=36,IDB3_VehicleSpdValid=0)),
               (0xE3,vcu(gear_valid=0)), (0xE3,vcu(gas_valid=0)), (0xE5,frame(0xE5)),
               (0xB2,frame(0xB2)), (0x114,switch(valid=0))]
    for addr,data in invalid:
      with self.subTest(quality=hex(addr)):
        self.safety.reset(); self.engage(); self.safety.rx(addr,data)
        self.assert_controls_blocked()
    for addr,data in self.states().items():
      with self.subTest(length=hex(addr)):
        self.safety.reset(); self.engage()
        self.assertFalse(self.safety.rx(addr, data[:4], bus=2 if addr==0x193 else 0))
        self.assert_controls_blocked()

  def test_every_required_rx_missing_stale_and_wrong_bus(self):
    for missing in self.states():
      with self.subTest(missing=hex(missing)):
        self.safety.reset(); self.feed(omit=(missing,))
        self.safety.rx(missing,self.states()[missing],bus=1)
        self.assertFalse(self.safety.controls())
      with self.subTest(stale=hex(missing)):
        self.safety.reset(); self.engage()
        self.safety.lib.offline_advance(250001)
        self.feed(omit=(missing,))
        self.assert_controls_blocked()
        self.feed()
        self.assertFalse(self.safety.controls())
    self.safety.reset(); self.engage()
    self.safety.lib.offline_advance(250001)
    self.assert_controls_blocked()  # No RX or 1Hz tick is needed to reject stale TX.

  def test_acc_cancel_and_handshake_terminate(self):
    self.engage()
    self.assertTrue(self.safety.tx(0x193,ring(6)))
    self.safety.rx(0x193,ring(0),bus=2)
    self.assert_controls_blocked()
    self.safety.reset(); self.engage()
    self.safety.rx(0x193,ring(2,60,1,main=0),bus=2)
    self.assert_controls_blocked()
    self.safety.reset(); self.engage()
    self.assertTrue(self.safety.tx(0x193,ring()))
    self.assert_controls_blocked()

  def test_fwd_topology_preserves_oem_auxiliary_frames(self):
    for addr in (0, 0x08E, 0x193, 0x110, 0x114, 0x15B, 0x0B1, 0x0C5, 0x777):
      self.assertEqual(self.safety.lib.offline_fwd(0, addr), 2,
                       f'bus0 OEM traffic must remain forwarded: {addr:#x}')
      self.assertEqual(self.safety.lib.offline_fwd(2, addr), -1 if addr in (0x08E, 0x193) else 0)
      self.assertEqual(self.safety.lib.offline_fwd(1, addr), -1)

  def test_dbc_vehicle_speed_and_angle_scaling(self):
    self.feed()
    self.assertEqual(self.safety.lib.offline_speed(),10000)
    self.safety.rx(0xC5,frame(0xC5,IDB3_VehicleSpd=72,IDB3_VehicleSpdValid=1))
    self.assertEqual(self.safety.lib.offline_speed(),20000)
    for angle in (-200,-12.3,0,12.3,200):
      self.safety.rx(0xB1,measured(angle))
      self.assertLessEqual(abs(self.safety.lib.offline_angle()/10-angle),.1)


  def test_cancelled_hardware_authority_stays_off_until_fresh_physical_edge(self):
    for via in ('switch', 'button'):
      with self.subTest(via=via):
        self.safety.reset()
        self.engage(via)
        self.safety.lib.offline_set_controls(False)  # e.g. heartbeat cancellation
        self.feed()
        self.assertFalse(self.safety.controls())
        self.assertFalse(self.safety.lib.offline_authorized())
        # Merely restoring healthy input/ready levels is not an engage event.
        self.feed()
        self.assertFalse(self.safety.controls())
        if via == 'switch':
          self.safety.rx(0x114, switch())
          self.safety.rx(0x114, switch(5))
        else:
          self.safety.rx(0x15B, button())
          self.safety.rx(0x15B, button(add=1))
        self.assertTrue(self.safety.controls())

  def test_fault_does_not_reuse_release_observed_before_fault(self):
    for via in ('switch', 'button'):
      with self.subTest(via=via):
        self.safety.reset(); self.engage(via)
        self.safety.rx(0x114, switch())
        self.safety.rx(0x15B, button())
        self.safety.rx(0xE5, frame(0xE5, IDB1_BrakePedalApplied=1, IDB1_BrakePedalAppliedV=1))
        self.assertFalse(self.safety.controls(), 'pedal RX must revoke before any TX')
        # A press during the fault and its held level after clearing cannot engage.
        pressed = self.states()
        pressed[0x114] = switch(5)
        pressed[0x15B] = button(add=1)
        self.feed(pressed)
        self.feed(pressed)
        self.assertFalse(self.safety.controls())
        if via == 'switch':
          self.safety.rx(0x114, switch())
          self.safety.rx(0x114, switch(5))
        else:
          self.safety.rx(0x15B, button())
          self.safety.rx(0x15B, button(add=1))
        self.assertTrue(self.safety.controls())

  def test_wrong_bus_and_wrong_length_cannot_seed_angle_window(self):
    self.engage()
    before = self.safety.lib.offline_last_angle()
    self.assertFalse(self.safety.tx(0x08E, command(lat=True, angle=.1), bus=2))
    self.assertEqual(self.safety.lib.offline_last_angle(), before)
    self.assertFalse(self.safety.tx(0x08E, bytes(8), bus=0))
    self.assertEqual(self.safety.lib.offline_last_angle(), before)
    self.assertTrue(self.safety.tx(0x08E, command(lat=True, angle=.1), bus=0))

  def test_rx_fault_immediately_revokes_and_tick_cannot_reauthorize(self):
    for addr, data in ((0xE3, vcu(gas=6)),
                       (0xE5, frame(0xE5, IDB1_BrakePedalApplied=1, IDB1_BrakePedalAppliedV=1)),
                       (0x12B, frame(0x12B, IDB6_EPBStatus=2)),
                       (0x114, switch(valid=0))):
      with self.subTest(addr=hex(addr)):
        self.safety.reset(); self.engage()
        self.safety.rx(addr, data)
        self.assertFalse(self.safety.controls())
        self.assertFalse(self.safety.lib.offline_authorized())
        self.feed()
        self.safety.lib.offline_tick()
        self.assertFalse(self.safety.controls())

  def test_timeout_across_timer_wrap_latches_cancellation(self):
    self.safety.lib.offline_set_time(0xfffffff0)
    self.engage()
    self.safety.lib.offline_advance(250001)
    self.assertFalse(self.safety.tx(0x08E, command(lat=True, angle=.1)))
    self.assertFalse(self.safety.controls())
    self.feed()
    self.assertFalse(self.safety.controls())
    self.safety.rx(0x114, switch())
    self.safety.rx(0x114, switch(5))
    self.assertTrue(self.safety.controls())


  def test_param0_never_allows_longitudinal_with_alternative_flags(self):
    for flags in (0, 1, 4, 8, 16, 1 | 4 | 8 | 16, 31):
      with self.subTest(flags=flags):
        self.safety.reset(param=0)
        self.engage()
        self.safety.lib.offline_set_alternative(flags)
        self.assertTrue(self.safety.tx(0x08E, command(lat=True, angle=.1), 0))
        for accel in (-350, -1, 0, 1, 200):
          self.assertFalse(self.safety.tx(0x08E, command(long=True, accel_raw=accel), 0))
        for state, speed, valid in ((6, 0, 0), (2, 60, 1)):
          self.assertFalse(self.safety.tx(0x193, ring(state, speed, valid), 0))
        self.assertTrue(self.safety.controls(), 'rejected longitudinal requests cannot create or revoke authority')

  def test_rejected_bus2_193_neutral_and_08e_do_not_change_authority(self):
    self.engage()
    before = self.safety.lib.offline_last_angle()
    for bus in range(1, 8):
      with self.subTest(bus=bus):
        self.assertFalse(self.safety.tx(0x08E, command(lat=True, angle=.1), bus))
        self.assertFalse(self.safety.tx(0x193, ring(), bus))
        self.assertFalse(self.safety.tx(0x193, ring(2, 60, 1), bus))
        self.assertEqual(self.safety.lib.offline_last_angle(), before)
        self.assertTrue(self.safety.controls())
        self.assertTrue(self.safety.lib.offline_authorized())
    self.assertTrue(self.safety.tx(0x08E, command(lat=True, angle=.1), 0))


# NETA mode 35 uses the DBC signal fixtures above. Shared helper authority
# matrices run separately in 在线完善_20261212/neta/test_public_authority.py;
# full per-policy RX/TX, MCU firmware and hardware validation remain separate.

if __name__ == '__main__':
  import subprocess
  import sys
  root = Path(__file__).resolve().parents[6]
  raise SystemExit(subprocess.call([sys.executable,str(root/'在线完善_20261212'/'neta'/'run_native.py')]))
