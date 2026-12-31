"""Q8B offline observer contracts. No IPC, no live services and no device access."""
from collections import UserDict
import contextlib
import io
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from tools import eps_watch as watch
from tools.lat_lon_recorder import Recorder


def setUpModule():
  if sys.platform != 'linux' or not sys.flags.dont_write_bytecode:
    raise RuntimeError('Use the verified isolated Q8B tree with -B')


def frame(addr, src, payload):
  return NS(address=addr, src=src, dat=bytes.fromhex(payload), busTime=77)


def trace(*frames, valid=True, topic='can', **options):
  ev = NS(which=lambda: topic, valid=valid, logMonoTime=1_000, **{topic:frames})
  row = watch.observe(ev, 1_100, 1_200, **options)
  json.dumps(row, allow_nan=False)
  return row


def record(topic, frames):
  class Samples(UserDict):
    updated = valid = alive = {topic:True}
    logMonoTime = {topic:10_000_000_000}
    recv_time = {topic:10.0}
  sm = Samples({topic:frames})
  recorder = Recorder(10)
  recorder.ingest(sm, 10)
  return recorder.snapshot(sm, 10)


class RecorderContract(unittest.TestCase):
  def test_rejected_is_not_returned_or_an_rx_template(self):
    frames = [frame(0x08E, src, f'{src:02x}'+'00'*15) for src in (2, 130, 194, 192)]
    row = record('can',frames)
    self.assertEqual([(x['bus'], x['is_echo']) for x in row['can_frames']],
                     [(2,False),(2,True),(2,False),(0,False)])
    self.assertEqual([x['kind'] for x in row['can_frames']], ['RX','RETURNED','REJECTED','REJECTED'])
    self.assertEqual(list(row['can_last']), ['can:2:08E'])
    self.assertEqual(row['e8ecar'], frames[0].dat.hex())

  def test_mode_and_bit_must_agree_for_a_request(self):
    for mode,bit,result in [(0,0,False),(1,1,True),(0,1,None),(1,0,None),(2,1,None)]:
      with self.subTest(mode=mode,bit=bit):
        row = record('sendcan', [frame(0x08E,0,'00'*12+f'{mode:02x}7f{0xe0+16*bit:02x}00')])
        self.assertIs(row['a_cmd_can_requested'], result)
        self.assertIs(row['can_frames'][0]['decoded']['accel_req'], bool(bit))
        self.assertEqual(row['acm'], 0.0)

  def test_separate_boot_event_time_from_monotonic_receive_age(self):
    class Samples(UserDict):
      updated = valid = alive = {'sendcan': True, 'carControl': True, 'pandaStates': True}
      logMonoTime = {'sendcan': 75_000_000_000, 'carControl': 10_000_000_000, 'pandaStates': 75_000_000_000}
      recv_time = {key: 10. for key in ('sendcan', 'carControl', 'pandaStates')}

    sm = Samples(sendcan=[frame(0x08E, 0, '00'*12+'017ff000')],
                 carControl=NS(actuators=NS(accel=0.)), pandaStates=[])
    recorder = Recorder(10.)
    recorder.ingest(sm, 10.)
    row = recorder.snapshot(sm, 10.01, boot=75.02)
    self.assertTrue(row['a_cmd_can_requested'])
    self.assertTrue(row['panda_states_fresh'])
    self.assertAlmostEqual(row['a_cmd_upper_age_s'], .01)
    self.assertAlmostEqual(row['a_cmd_can_age_s'], .02)
    self.assertAlmostEqual(row['services']['sendcan']['source_age_s'], .02)
    self.assertAlmostEqual(row['can_frames'][0]['receive_age_s'], .01)
    # No new sample; after suspend only boot time advances substantially.
    sm.updated = {}
    row = recorder.snapshot(sm, 10.02, boot=76.)
    self.assertFalse(row['a_cmd_can_valid'])
    self.assertIsNone(row['a_cmd_can_requested'])
    self.assertTrue(row['a_cmd_can_bit'])
    self.assertEqual(row['a_cmd_can_mode_raw'], 1)
    self.assertFalse(row['panda_states_fresh'])
    self.assertEqual(row['can_frames'], [])

  def test_invalid_or_dead_publisher_does_not_reuse_request(self):
    class Samples(UserDict):
      updated = {'sendcan': True}
      valid = {'sendcan': True}
      alive = {'sendcan': True}
      logMonoTime = {'sendcan': 10_000_000_000}
      recv_time = {'sendcan': 10.}

    sm = Samples(sendcan=[frame(0x08E, 0, '00'*12+'017ff000')])
    recorder = Recorder(10.)
    recorder.ingest(sm, 10.)
    sm.updated = {}
    for valid, alive, clock in ((False, True, 10.), (True, False, 10.), (True, True, 9.)):
      sm.valid['sendcan'], sm.alive['sendcan'] = valid, alive
      row = recorder.snapshot(sm, 10.01, boot=clock)
      self.assertIsNone(row['a_cmd_can_requested'])
      self.assertFalse(row['a_cmd_can_valid'])


class TraceContract(unittest.TestCase):
  def test_default_projection_keeps_legacy_scope_and_indices(self):
    rows = (frame(0x129,0,'00'*8),frame(0x08E,2,'00'*16))
    self.assertEqual(trace(*rows)['frames'],[dict(index=1,addr=142,src=2,bus=2,kind='RX',hex='00'*16)])
    extended = trace(*rows,longitudinal=True)
    self.assertEqual(extended['age_ns'],200)
    self.assertEqual([q['index'] for q in extended['frames']], [0,1])

  def test_only_valid_bus_zero_rx_is_decoded(self):
    raw = '00000002'+'801c0000'
    for src, topic, ok, reason in [(2,'can',True,'other_bus'),(128,'can',True,'not_rx'),
                                    (192,'can',True,'not_rx'),(0,'sendcan',True,'not_rx'),(0,'can',False,'invalid_event')]:
      with self.subTest(src=src,topic=topic,ok=ok):
        f = trace(frame(0x129,src,raw),topic=topic,valid=ok,longitudinal=True)['frames'][0]
        self.assertEqual(f['hex'],raw)
        self.assertEqual(f['feedback'],{'status':reason})

  def test_all_lengths_and_duplicate_index_are_preserved(self):
    lengths = {0x0aa:16,0x0c5:8,0x0c7:32,0x0c9:16,0x0e3:8,0x0e5:8,0x108:8,0x129:8}
    frames = [frame(a,0,'00' * n) for a,size in lengths.items() for n in (size-1,size,size+1)]
    r = trace(*frames,longitudinal=True)['frames']
    self.assertEqual([f['index'] for f in r],list(range(24)))
    self.assertEqual([f['feedback']['status'] for f in r],['invalid_length','decoded','invalid_length']*8)

  def test_idb_flags_and_torque_requests_are_not_motor_measurements(self):
    state,torques,ready = trace(frame(0x129,0,'00000002 803c0000'),
      frame(0x0c9,0,'00'*5+'01'+'00'*6+'7d14 7cec'),frame(0x108,0,'04'+'00'*7),longitudinal=True)['frames']
    s = state['feedback']
    self.assertEqual((s['limit_raw'],s['enable_raw'],s['state_raw'],s['reference_raw']), (2,3,1,1025))
    self.assertEqual(torques['feedback']['drive_request_nm'],10.0)
    self.assertIsNone(torques['feedback']['regen_request_nm'])
    self.assertEqual(torques['feedback']['regen_req_bit'],0)
    self.assertEqual(ready['feedback']['ready_bit'],1)

  def test_valid_zero_is_distinct_from_invalid_or_out_of_range(self):
    for raw,expected in [('0bb800',0.),('0bb880',None),('0c1c00',1.),('ffff00',None)]:
      f = trace(frame(0xc5,0,'00'*4+raw+'00'),longitudinal=True)['frames'][0]
      self.assertEqual(f['feedback']['pressure_bar'],expected)
    for raw,expected in [('1f4080',0.),('1f4000',None),('9f5480',1.),('7fff80',None)]:
      f = trace(frame(0xaa,0,'00'*9+raw+'00'*4),longitudinal=True)['frames'][0]
      self.assertEqual(f['feedback']['motor_current_nm'],expected)

  def test_upper_command_cancel_and_estimate_have_distinct_fields(self):
    cc = NS(enabled=False,latActive=False,longActive=False,actuators=NS(steeringAngleDeg=0.,accel=0.,longControlState='off'),
            cruiseControl=NS(cancel=True,override=False))
    ev = NS(which=lambda:'carControl', valid=True,logMonoTime=1000,carControl=cc)
    row = watch.observe(ev,1100,1200,longitudinal=True)
    self.assertEqual((row['age_ns'],row['upper_mps2'],row['cancel'],row['override']), (100,0.,True,False))
    self.assertNotIn('a_ego_mps2',row)
    cc.actuators.accel = float('nan')
    self.assertIsNone(watch.observe(ev,1100,1200,longitudinal=True)['upper_mps2'])

  def test_rear_wheel_validity_is_not_in_the_rear_right_speed_word(self):
    # 1, 2, 3, 4 km/h, RR valid in byte 9, not byte 11.
    f = frame(0x0c7, 0, '0082 0100 0000 0500 0183 0200'+'00'*20)
    w = trace(f, longitudinal=True)['frames'][0]['feedback']
    self.assertEqual([w[n+'_kph'] for n in ('fl','fr','rl','rr')], [1.,None,3.,4.])
    self.assertEqual(w['counter_raw'], 5)
    f = frame(0x0c7, 0, 'fffe 0102 0000 0000 0182 0203'+'00'*20)
    w = trace(f, longitudinal=True)['frames'][0]['feedback']
    self.assertEqual([w[n+'_kph'] for n in ('fl','fr','rl','rr')], [None,2.,3.,None])

  def test_pedals_quality_and_regen_are_not_driver_intent(self):
    rows = trace(frame(0xe3, 0, '8c80 0000 1380 8f00'), frame(0xe5, 0, '0301 9020 00a0 0b00'),
                 frame(0xc9, 0, '00'*5+'03'+'00'*6+'ffff 7cec'), longitudinal=True)['frames']
    gas, brake, torque = [q['feedback'] for q in rows]
    self.assertEqual((gas['gear_raw'],gas['gear_valid_bit'],gas['pedal_pct'],gas['overtake_bit']), (4,1,19,1))
    self.assertEqual((brake['brake_bit'],brake['brake_v_bit'],brake['displacement_raw'],
                      brake['displacement_q_bit'],brake['failed_raw']), (1,1,400,1,5))
    self.assertIsNone(torque['drive_request_nm'])
    self.assertEqual(torque['regen_request_nm'], -10.)

  def test_retain_bad_timestamp_payload_and_command_provenance(self):
    for stamp in (0, 1_201):
      ev = NS(which=lambda:'can', valid=True,logMonoTime=stamp,can=[frame(0x108,0,'04'+'00'*7)])
      f = watch.observe(ev,1_100,1_200,longitudinal=True)['frames'][0]
      self.assertEqual(f['feedback'], {'status':'invalid_time'})
      self.assertEqual(f['hex'], '04'+'00'*7)
    cmd = frame(0x08e,0,'00'*12+'017ff000')
    pub = trace(cmd,topic='sendcan',longitudinal=True)['frames'][0]
    self.assertEqual((pub['kind'],pub['length'],pub['command']['long_requested']), ('PUBLISHED',16,True))
    self.assertNotIn('feedback',pub)
    self.assertNotIn('command',trace(cmd,longitudinal=True)['frames'][0])
    self.assertNotIn('command',trace(cmd,topic='sendcan',valid=False,longitudinal=True)['frames'][0])

  def test_extended_car_state_is_not_an_upper_command_or_a_snapshot_column(self):
    cs = NS(enabled=True,lccButton=True,epsAvailable=True,epsActive=False,idbEPBActive=False)
    state = NS(cruiseState=cs,steerFaultTemporary=False,steerFaultPermanent=False,vEgo=5.,steeringAngleDeg=0.,
               steeringTorque=0.,brakePressed=False,steeringPressed=False,gasPressed=False,canValid=True,
               canTimeout=False,gearShifter='drive',aEgo=-.5,vEgoRaw=4.9,gas=.12,parkingBrake=False,vCruise=32.,standstill=False)
    ev = NS(which=lambda:'carState', valid=True,logMonoTime=1000,carState=state)
    base, ext = [watch.observe(ev,1100,1200,longitudinal=flag) for flag in (False,True)]
    self.assertNotIn('a_ego_mps2',base)
    self.assertNotIn('upper_mps2',ext)
    self.assertEqual((ext['gas'],ext['gas_fraction'],ext['a_ego_mps2']), (False,.12,-.5))
    self.assertEqual(watch.snapshot({'carState':base},1100,1200),watch.snapshot({'carState':ext},1100,1200))

  def test_cli_rejects_unbounded_or_unrecorded_extension_before_ipc(self):
    for args in ([], ['--secs','2'], ['--trace','never-opened'], ['--trace','never-opened','--secs','nan']):
      with patch.object(sys, 'argv', ['eps_watch','--longitudinal',*args]), contextlib.redirect_stderr(io.StringIO()):
        with patch.object(watch, 'open', create=True, side_effect=AssertionError('unexpected file access')):
          with self.assertRaises(SystemExit) as error:
            watch.main()
          self.assertEqual(error.exception.code, 2)


# Field names only, independently source Motorola bit locations from the staged DBC.
RAW_FIELDS = {
  0x0AA: {'motor_current_raw': 'MCU1_CurrentTorque', 'motor_valid_bit': 'MCU1_CurrentTorqueValid',
          'fault_raw': 'MCU1_presentActivityFault', 'counter_raw': 'MCU1_AliveCounter'},
  0x0C5: {'speed_raw': 'IDB3_VehicleSpd', 'speed_valid_bit': 'IDB3_VehicleSpdValid',
          'pressure_raw': 'IDB3_MasterCylPressure', 'pressure_invalid_bit': 'IDB3_MasterCylPressureInvalid',
          'counter_raw': 'IDB3_MsgCounter'},
  0x0C7: {'fl_raw': 'IDB4_FLWhlVelocity', 'fr_raw': 'IDB4_FRWhlVelocity',
          'rl_raw': 'IDB4_RLWhlVelocity', 'rr_raw': 'IDB4_RRWhlVelocity',
          'fl_valid_bit': 'IDB4_FLWhlVelocityValid', 'fr_valid_bit': 'IDB4_FRWhlVelocityValid',
          'rl_valid_bit': 'IDB4_RLWhlVelocityValid', 'rr_valid_bit': 'IDB4_RRWhlVelocityValid',
          'counter_raw': 'IDB4_MsgCounter'},
  0x0C9: {'drive_req_bit': 'IDB10_ADAS_DrvTorqueReq', 'regen_req_bit': 'IDB10_ADAS_RegenTorqueReq',
          'drive_raw': 'IDB10_ADAS_DrvTorque', 'regen_raw': 'IDB10_ADAS_RegenTorque'},
  0x0E3: {'gear_raw': 'VCU5_ActGear', 'gear_valid_bit': 'VCU5_ActGearValid',
          'powertrain_fault_raw': 'VCU5_PwrTrainFailureLevel', 'pedal_raw': 'VCU5_AccelPosition',
          'pedal_valid_bit': 'VCU5_AccelPositionValid', 'overtake_bit': 'VCU5_DriverOvertakeMode',
          'counter_raw': 'VCU5_AliveCounter'},
  0x0E5: {'brake_bit': 'IDB1_BrakePedalApplied', 'brake_v_bit': 'IDB1_BrakePedalAppliedV',
          'displacement_raw': 'IDB1_BrakPedalDisp', 'displacement_q_bit': 'IDB1_BrakPedalDisp_Q',
          'failed_raw': 'IDB1_FailedState', 'counter_raw': 'IDB1_Fr01_MsgCounter'},
  0x108: {'ready_bit': 'VCU14_ACC_Ready', 'counter_raw': 'VCU14_Fr0E_MsgCounter'},
  0x129: {'limit_raw': 'IDB5_ACC_ReqLim', 'enable_raw': 'IDB5_ACC_Enable', 'state_raw': 'IDB5_ACC_Sta',
          'reference_raw': 'IDB5_ACC_ReferenceAccel', 'aeb_active_bit': 'IDB5_AEBactive', 'counter_raw': 'IDB5_MsgCounter'},
}


class DbcContract(unittest.TestCase):
  def test_one_hot_payloads_against_dbc(self):
    dbc = Path(__file__).resolve().parents[2] / 'opendbc_repo/opendbc/dbc/neta_s_canfd.dbc'
    spans, lengths = {}, {}
    for line in dbc.read_text(encoding='latin1').splitlines():
      if line.startswith('BO_ '):
        addr, size = int(line.split()[1]), int(line.split()[3])
        lengths[addr] = size
      elif match := re.match(r'\s*SG_ (\w+)\s*:\s*(\d+)\|(\d+)@0\+', line):
        name, start, width = match.groups()
        # Linear MSB-first offset, independent of the byte masks under test.
        spans[addr, name] = int(start) ^ 7, int(width)
    self.assertEqual(set(RAW_FIELDS), set(watch.LONG_RX_DLC))
    for addr, names in RAW_FIELDS.items():
      n = lengths[addr]
      self.assertEqual(n, watch.LONG_RX_DLC[addr])
      for bit in range(8*n):
        data = (1 << (8*n-1-bit)).to_bytes(n, 'big')
        out = watch.decode_feedback(addr, data, 0, 'RX', True)
        for key, name in names.items():
          first, width = spans[addr, name]
          expected = 1 << (first+width-1-bit) if first <= bit < first+width else 0
          self.assertEqual(out[key], expected, (hex(addr), name, bit))
