"""Explicit stdlib tests only: do not discover/import unrelated tools tests.

Run from the CP root: python -B -m unittest -v tools.tests.test_neta_observability
Each file fixture owns a TemporaryDirectory and is removed on failure or success.
"""
import builtins
import copy
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from contextlib import contextmanager
import tempfile

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
TOOLS = ROOT / 'tools'


def load_module(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


# Direct-file loading avoids importing any OP package or tools/tests/__init__.
sys.path.insert(0, str(TOOLS))
helpers = load_module('neta_log_test_subject', TOOLS / 'neta_log.py')
recorder = load_module('recorder_test_subject', TOOLS / 'lat_lon_recorder.py')
perf = load_module('perf_test_subject', TOOLS / 'perf_probe.py')
longitudinal = load_module('long_test_subject', ROOT.parent / '05_工具' / 'long_identify.py')


class FakeSM:
  def __init__(self):
    self.updated = {s: False for s in recorder.SERVICES}
    self.valid = {s: True for s in recorder.SERVICES}
    self.alive = {s: True for s in recorder.SERVICES}
    self.logMonoTime = {s: 0 for s in recorder.SERVICES}
    self.recv_time = {s: 0 for s in recorder.SERVICES}
    self.data = {}

  def put(self, service, value, now=10.0, source=None):
    self.data[service] = value
    self.updated[service] = True
    self.recv_time[service] = now
    self.logMonoTime[service] = round((now if source is None else source) * 1e9)

  def clear(self):
    self.updated = dict.fromkeys(self.updated, False)

  def __getitem__(self, key):
    return self.data[key]


def frame(address, bus, payload):
  return NS(address=address, src=bus, dat=payload, busTime=123)


def state(a=-0.6):
  return NS(vEgo=5.0, aEgo=a, steeringAngleDeg=1.2, steeringTorque=0,
            steeringPressed=False, steeringRateDeg=float('nan'), gearShifter=1,
            gasPressed=False, brakePressed=False,
            cruiseState=NS(available=True, enabled=True, speed=10.0))


def control(acc=-1.0):
  return NS(enabled=True, latActive=True, longActive=True,
            actuators=NS(accel=acc, steeringAngleDeg=2.0, longControlState=1))


@contextmanager
def artifact_prefix():
  with tempfile.TemporaryDirectory(prefix='neta-observation-') as directory:
    yield Path(directory) / 'fixture'


def write_fixture_input(path, raw):
  """An input fixture must never overwrite a pre-existing file, even in temp."""
  with Path(path).open('xb') as stream:
    stream.write(raw)


def valid_row(time_value, command, feedback, **changes):
  row = {'t': time_value, 'en': True, 'lon': True, 'lcs': 1, 'gear': 1,
         'acc': command * 0.9, 'acm': command, 'a_ego': feedback,
         'a_ego_source': 'carState.aEgo', 'a_ego_valid': True, 'a_ego_age_s': 0.01,
         'a_cmd_can_valid': True, 'a_cmd_can_age_s': 0.01, 'a_cmd_can_requested': True,
         'a_cmd_upper_valid': True, 'a_cmd_upper_age_s': 0.01,
         'services': {
           'carState': {'seen': True, 'valid': True, 'alive': True, 'receive_age_s': 0.01, 'source_age_s': 0.01},
           'carControl': {'seen': True, 'valid': True, 'alive': True, 'receive_age_s': 0.01, 'source_age_s': 0.01},
         }}
  row.update(changes)
  return row


class RecorderTests(unittest.TestCase):
  def test_import_never_imports_cereal(self):
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
      if name == 'cereal' or name.startswith('cereal.'):
        raise AssertionError('runtime dependency imported')
      return original_import(name, *args, **kwargs)

    with patch('builtins.__import__', side_effect=guarded):
      load_module('no_cereal_recorder', TOOLS / 'lat_lon_recorder.py')
      load_module('no_cereal_perf', TOOLS / 'perf_probe.py')
      load_module('no_cereal_long', ROOT.parent / '05_工具' / 'long_identify.py')

  def test_absent_data_not_default_zero_or_healthy(self):
    sm = FakeSM()
    result = recorder.Recorder(10).snapshot(sm, 10)
    for key in ('a_ego', 'acc', 'acm', 'v', 'lat', 'lon', 'en', 'curv'):
      self.assertIsNone(result[key], key)
    self.assertFalse(result['a_ego_valid'])
    self.assertIsNone(result['services']['carState']['valid'])
    self.assertIsNone(result['services']['carState']['receive_age_s'])
    json.loads(helpers.json_line(result))

  def test_feedback_and_commands_are_separate_and_finite(self):
    sm = FakeSM()
    sm.put('carState', state())
    sm.put('carControl', control())
    sm.put('sendcan', [frame(0x08E, 0, bytes(16))])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertEqual(row['a_ego'], -0.6)
    self.assertEqual(row['a_ego_source'], 'carState.aEgo')
    self.assertEqual(row['acc'], row['a_cmd_upper_mps2'])
    self.assertEqual(row['acm'], row['a_cmd_can_mps2'])
    self.assertNotEqual(row['a_ego'], row['acc'])
    self.assertTrue(row['a_ego_valid'])
    self.assertIsNone(row['srt'])
    self.assertNotIn('NaN', helpers.json_line(row))

  def test_only_updated_refreshes_service_and_can_cache_age(self):
    sm = FakeSM()
    sm.put('carState', state())
    sm.put('sendcan', [frame(0x08E, 0, bytes(16))])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    self.assertTrue(r.snapshot(sm, 10)['services']['carState']['updated'])
    sm.clear()
    # A stale SubMaster payload is deliberately changed; it must not enter cache.
    sm.data['carState'] = state(99)
    r.ingest(sm, 10.5)
    row = r.snapshot(sm, 10.5)
    self.assertEqual(row['a_ego'], -0.6)
    self.assertFalse(row['a_ego_valid'])
    self.assertFalse(row['services']['carState']['updated'])
    self.assertAlmostEqual(row['services']['carState']['receive_age_s'], 0.5)
    self.assertAlmostEqual(row['can_last']['sendcan:0:08E']['source_age_s'], 0.5)
    self.assertEqual(row['can_frames'], [])

  def test_can_fresh_requires_alive(self):
    sm = FakeSM()
    sm.put('carState', state())
    sm.put('carControl', control())
    sm.put('sendcan', [frame(0x08E, 0, bytes(16))])
    sm.alive['sendcan'] = False
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertFalse(row['a_cmd_can_valid'])

  def test_strict_bus2_templates_193_and_nonzero_echo(self):
    sm = FakeSM()
    stock08 = bytes([2] * 16)
    stock193 = bytearray(64)
    stock193[3], stock193[4], stock193[6] = 6, 45, 0x41
    sm.put('can', [frame(0x08E, 2, stock08), frame(0x08E, 1, bytes([1] * 16)),
                   frame(0x193, 2, stock193), frame(0x193, 1, bytes([1] * 64)),
                   frame(0x193, 0x82, bytes([9] * 64))])
    sm.put('sendcan', [frame(0x193, 0, stock193), frame(0x08E, 0, bytes(16)),
                       frame(0x08E, 2, bytes([3] * 16))])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertEqual(row['e8ecar'], stock08.hex())
    self.assertEqual(row['e193car'], bytes(stock193).hex())
    self.assertEqual(row['e8e'], bytes(16).hex())
    self.assertEqual(len(row['can_frames']), 8)
    entry = row['can_last']['sendcan:0:193']
    self.assertEqual(entry['decoded']['acc_state_raw'], 6)
    self.assertEqual(entry['decoded']['set_speed_kph_raw'], 45)
    self.assertTrue(entry['decoded']['target_valid'])
    self.assertEqual(entry['decoded']['b6'], 0x41)
    self.assertNotIn('longitudinal_enable', entry['decoded'])
    self.assertEqual(entry['busTime_raw'], 123)
    self.assertEqual(entry['logMonoTime'], 10_000_000_000)
    self.assertIn('sendcan:2:08E', row['can_last'])
    self.assertEqual(row['observed_template_193_age_s'], 0)

  def test_bus1_alone_does_not_become_stock(self):
    sm = FakeSM()
    sm.put('can', [frame(0x08E, 1, bytes(16)), frame(0x193, 1, bytes(64))])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertIsNone(row['e8ecar'])
    self.assertIsNone(row['e193car'])

  def test_short_frames_record_raw_without_decoding_or_crash(self):
    sm = FakeSM()
    sm.put('sendcan', [frame(0x08E, 0, b'\x01'), frame(0x193, 0, b'\x06')])
    sm.put('can', [frame(0x0B1, 0, b'\x01'), frame(0x0B2, 0, b''),
                   frame(0x15B, 0, b'\x00'), frame(0x08E, 2, b'\x00')])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertIsNone(row['cmd'])
    self.assertIsNone(row['acm'])
    self.assertIsNone(row['b1a'])
    self.assertFalse(row['a_cmd_can_valid'])
    self.assertEqual(row['can_last']['sendcan:0:193']['decoded']['status'], 'invalid_length')
    helpers.json_line(row)

  def test_source_stale_future_time_and_invalid_status(self):
    for source, valid, alive in ((9.0, True, True), (11.0, True, True),
                                 (10.0, False, True), (10.0, True, False)):
      sm = FakeSM()
      sm.put('carState', state(), source=source)
      sm.valid['carState'], sm.alive['carState'] = valid, alive
      r = recorder.Recorder(10)
      r.ingest(sm, 10)
      self.assertFalse(r.snapshot(sm, 10)['a_ego_valid'])

  def test_physical_newline_exclusive_destination(self):
    with artifact_prefix() as prefix:
      path = prefix.with_suffix('.new.jsonl')
      with helpers.open_new(path) as stream:
        stream.write(helpers.json_line({'a': 1}))
        stream.write(helpers.json_line({'a': 2}))
      raw = path.read_bytes()
      self.assertEqual(raw.count(b'\n'), 2)
      self.assertNotIn(b'\\n', raw)
      with self.assertRaises(FileExistsError):
        helpers.open_new(path)
      self.assertEqual(path.read_bytes(), raw)

  def test_hz_validation_and_effective_hz(self):
    for hz in (0, -1, float('nan'), float('inf')):
      with self.assertRaises(ValueError):
        recorder.Recorder(10, hz)
    r = recorder.Recorder(10, 25)
    sm = FakeSM()
    self.assertIsNone(r.snapshot(sm, 10)['effective_hz'])
    self.assertAlmostEqual(r.snapshot(sm, 10.04)['effective_hz'], 25)


  def test_panda_absence_is_unknown_not_permitted(self):
    row = recorder.Recorder(10).snapshot(FakeSM(), 10)
    self.assertIsNone(row['panda_states'])
    self.assertFalse(row['panda_states_fresh'])

  def test_panda_list_preserves_denial_counters_and_identity(self):
    sm = FakeSM()
    sm.put('pandaStates', [NS(controlsAllowed=True, safetyModel=35, safetyParam=1,
                            safetyTxBlocked=0, safetyRxInvalid=0, safetyRxChecksInvalid=False),
                          NS(controlsAllowed=False, safetyModel=0, safetyParam=0,
                            safetyTxBlocked=7, safetyRxInvalid=2, safetyRxChecksInvalid=True)])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertTrue(row['panda_states_fresh'])
    self.assertEqual([p['controls_allowed'] for p in row['panda_states']], [True, False])
    self.assertEqual(row['panda_states'][0]['safety_param'], 1)
    self.assertEqual(row['panda_states'][1]['safety_tx_blocked'], 7)
    self.assertTrue(row['panda_states'][1]['safety_rx_checks_invalid'])
    sm.clear()
    sm.data['pandaStates'] = []
    r.ingest(sm, 10.5)
    stale = r.snapshot(sm, 10.5)
    self.assertFalse(stale['panda_states_fresh'])
    self.assertEqual(stale['panda_states'], row['panda_states'])
    self.assertAlmostEqual(stale['services']['pandaStates']['source_age_s'], .5)

  def test_empty_partial_and_invalid_panda_message(self):
    sm = FakeSM()
    sm.put('pandaStates', [])
    r = recorder.Recorder(10)
    r.ingest(sm, 10)
    self.assertEqual(r.snapshot(sm, 10)['panda_states'], [])
    sm.put('pandaStates', [NS(controlsAllowed=False)])
    sm.valid['pandaStates'] = False
    r.ingest(sm, 10)
    row = r.snapshot(sm, 10)
    self.assertFalse(row['panda_states_fresh'])
    self.assertIsNone(row['panda_states'][0]['safety_param'])
    self.assertIsNone(row['panda_states'][0]['safety_tx_blocked'])


class LongitudinalTests(unittest.TestCase):
  def test_old_acc_is_only_command_not_actual_brake_gain(self):
    rows = [{'t': i * .02, 'en': True, 'lon': True, 'acc': -i / 100,
             'acm': -i / 110} for i in range(100)]
    report = longitudinal.analyze_rows(rows)
    self.assertEqual(report['status'], 'unknown')
    self.assertEqual(report['accepted_feedback_samples'], 0)
    self.assertEqual(report['command_mapping_only']['fit']['status'], 'estimated')
    self.assertIn('NOT actual', report['field_semantics']['acc'])
    self.assertNotIn('PASS', json.dumps(report['vehicle_feedback']))

  def test_fit_has_intercept_and_correct_residual(self):
    pairs = [(i / 10, 2 * (i / 10) + 0.7) for i in range(50)]
    result = longitudinal.linear_fit(pairs)
    self.assertAlmostEqual(result['gain'], 2)
    self.assertAlmostEqual(result['intercept_mps2'], .7)
    self.assertLess(result['rmse_mps2'], 1e-12)
    rows = [valid_row(i * .02, x, y) for i, (x, y) in enumerate(pairs)]
    report = longitudinal.analyze_rows(rows)
    self.assertEqual(report['status'], 'estimated')
    self.assertAlmostEqual(report['vehicle_feedback']['all']['median_dt_s'], .02)

  def test_alias_aEgo_requires_explicit_validity_and_age(self):
    row = valid_row(1, -1, -0.5)
    row['aEgo'] = row.pop('a_ego')
    row['aEgo_valid'] = row.pop('a_ego_valid')
    row['aEgo_age_s'] = row.pop('a_ego_age_s')
    self.assertEqual(longitudinal.analyze_rows([row])['accepted_feedback_samples'], 1)
    del row['aEgo_valid']
    self.assertEqual(longitudinal.analyze_rows([row])['accepted_feedback_samples'], 0)

  def test_reject_missing_nan_stale_invalid_async_and_off_state(self):
    cases = [dict(a_ego=float('nan')), dict(a_ego=None), dict(a_ego_valid=False),
             dict(a_ego_age_s=.4), dict(a_cmd_can_age_s=.4), dict(a_cmd_can_valid=False),
             dict(a_ego_age_s=.01, a_cmd_can_age_s=.15), dict(lon=False), dict(en=False),
             dict(a_cmd_can_requested=False), dict(gas=True), dict(brk=True), dict(epb=True),
             dict(t=float('inf')), dict(acm=float('nan'))]
    for change in cases:
      with self.subTest(change=change):
        row = valid_row(1, -1, -.5)
        row.update(change)
        report = longitudinal.analyze_rows([row])
        self.assertEqual(report['accepted_feedback_samples'], 0)
        self.assertEqual(report['status'], 'unknown')

  def test_no_lag_across_missing_gap_time_reversal_or_state(self):
    rows = [valid_row(1, 1, 1), valid_row(1.02, 2, 2),
            valid_row(1.04, 3, None), valid_row(1.06, 4, 4),
            valid_row(2, 5, 5), valid_row(1.8, 6, 6), valid_row(1.82, 7, 7, lcs=2)]
    report = longitudinal.analyze_rows(rows, min_samples=3, max_gap=.1)
    self.assertEqual(report['continuity_boundaries'], {'time_gap': 1, 'time_not_increasing': 1, 'state_change': 1})
    self.assertIsNone(report['vehicle_feedback']['all']['delay_seconds'])
    # No interpolation can cross any listed barrier; max continuous group is 2.
    self.assertEqual(report['vehicle_feedback']['all']['delay_fit']['status'], 'unknown')

  def test_bounded_lag_uses_seconds_and_irregular_real_dt(self):
    t = 0.0
    rows = []
    for i in range(300):
      t += .018 if i % 2 else .022
      cmd = math.sin(7 * t) + .3 * math.sin(19 * t)
      feedback = 1.5 * (math.sin(7 * (t - .08)) + .3 * math.sin(19 * (t - .08))) + .2
      rows.append(valid_row(t, cmd, feedback))
    result = longitudinal.analyze_rows(rows)['vehicle_feedback']['all']
    self.assertAlmostEqual(result['delay_seconds'], .08, delta=.022)
    self.assertAlmostEqual(result['delay_fit']['gain'], 1.5, delta=.03)
    self.assertAlmostEqual(result['delay_fit']['intercept_mps2'], .2, delta=.03)

  def test_split_sign_segments_never_join_separate_braking_runs(self):
    rows = [valid_row(i * .02, -1 if i % 2 else 1, .8 if i % 2 else -.8) for i in range(100)]
    result = longitudinal.analyze_rows(rows)['vehicle_feedback']['brake']
    self.assertEqual(result['segments'], 50)
    self.assertIsNone(result['delay_seconds'])

  def test_bad_lines_reported_and_input_never_overwritten(self):
    with artifact_prefix() as prefix:
      path = prefix.with_suffix('.input.jsonl')
      raw = (json.dumps(valid_row(.02, -1, -.7)) + '\nBROKEN\n[]\n' +
             json.dumps(valid_row(.04, -2, -1.7)) + '\n').encode()
      write_fixture_input(path, raw)
      report = longitudinal.analyze_file(path)
      self.assertEqual(report['input']['bad_lines'], 2)
      self.assertEqual([e['line'] for e in report['input']['bad_line_examples']], [2, 3])
      self.assertEqual(report['vehicle_feedback']['all']['segments'], 2)
      with self.assertRaises(FileExistsError):
        longitudinal.write_json_new(path, report)
      self.assertEqual(path.read_bytes(), raw)
      dest = prefix.with_suffix('.report.json')
      longitudinal.write_json_new(dest, report)
      self.assertEqual(json.loads(dest.read_text('utf-8'))['status'], 'unknown')

  def test_service_validity_dedup_and_source_dt(self):
    meta = {'seen': True, 'valid': True, 'alive': True, 'receive_age_s': .01,
            'source_age_s': .01, 'logMonoTime': 100}
    cc_meta = copy.deepcopy(meta)
    rows = [valid_row(.1, 1, 2, services={'carState': copy.deepcopy(meta), 'carControl': copy.deepcopy(cc_meta)}),
            valid_row(.12, 1, 2, services={'carState': copy.deepcopy(meta), 'carControl': copy.deepcopy(cc_meta)})]
    report = longitudinal.analyze_rows(rows)
    self.assertEqual(report['accepted_feedback_samples'], 1)
    self.assertEqual(report['duplicate_feedback_snapshots'], 1)
    rows[0]['services']['carState']['valid'] = False
    self.assertEqual(longitudinal.analyze_rows(rows[:1])['accepted_feedback_samples'], 0)

  def test_unknown_for_constant_input_no_false_pass(self):
    rows = [valid_row(i * .02, -1, -.8) for i in range(100)]
    self.assertEqual(longitudinal.analyze_rows(rows)['status'], 'unknown')


class PerformanceTests(unittest.TestCase):
  def test_top_level_seconds_percent_and_zero_drop(self):
    window = perf.ModelWindow()
    model = NS(modelExecutionTime=.012, frameDropPerc=0,
               meta=NS(modelExecutionTime=99, frameDropPerc=90))
    window.observe(model, updated=True, valid=True, alive=True)
    s = window.summary()
    self.assertEqual(s['exec_avg_ms'], 12)
    self.assertEqual(s['drop_avg_percent'], 0)
    self.assertEqual(s['exec_samples'], 1)

  def test_missing_meta_only_nan_and_zero_execution_are_unknown(self):
    window = perf.ModelWindow()
    for model in (NS(meta=NS(modelExecutionTime=.02, frameDropPerc=0)),
                  NS(modelExecutionTime=float('nan'), frameDropPerc=float('nan')),
                  NS(modelExecutionTime=0, frameDropPerc=0)):
      window.observe(model, updated=True, valid=True, alive=True)
    s = window.summary()
    self.assertIsNone(s['exec_avg_ms'])
    self.assertEqual(s['drop_avg_percent'], 0)
    self.assertEqual(s['drop_samples'], 1)
    self.assertEqual(s['counts']['modelExecutionTime_nonpositive'], 1)
    self.assertIn('exec unknown', perf.format_window(window))

  def test_only_new_valid_alive_messages_count(self):
    window = perf.ModelWindow()
    model = NS(modelExecutionTime=.02, frameDropPerc=1)
    window.observe(model, updated=False, valid=True, alive=True)
    self.assertEqual(window.summary()['counts'], {})
    window.observe(model, updated=True, valid=False, alive=True)
    window.observe(model, updated=True, valid=True, alive=False)
    self.assertEqual(window.summary()['exec_samples'], 0)
    self.assertEqual(window.counts['invalid_or_not_alive'], 2)
    window.observe(model, updated=True, valid=True, alive=True)
    self.assertEqual(window.summary()['exec_samples'], 1)

  def test_proc_stat_with_spaces_and_parentheses(self):
    tail = ['S'] + ['0'] * 19
    tail[11], tail[12], tail[19] = '120', '30', '456'
    parsed = perf.parse_proc_stat('42 (model thread ) name) ' + ' '.join(tail))
    self.assertEqual(parsed, {'ticks': 150, 'starttime': 456, 'comm': 'model thread ) name'})
    with self.assertRaises(ValueError):
      perf.parse_proc_stat('42 (x) S 0')

  def test_cpu_zero_is_valid_restart_negative_delta_unknown(self):
    previous = {'42': {'ticks': 100, 'starttime': 4}}
    self.assertEqual(perf.cpu_percent(previous, copy.deepcopy(previous), 1, 100), 0)
    self.assertEqual(perf.cpu_percent(previous, {'42': {'ticks': 125, 'starttime': 4}}, 1, 100), 25)
    self.assertIsNone(perf.cpu_percent(previous, {'42': {'ticks': 110, 'starttime': 5}}, 1, 100))
    self.assertIsNone(perf.cpu_percent(previous, {'42': {'ticks': 90, 'starttime': 4}}, 1, 100))
    self.assertIsNone(perf.cpu_percent(previous, {'43': {'ticks': 110, 'starttime': 4}}, 1, 100))
    self.assertIsNone(perf.cpu_percent(previous, previous, 0, 100))


if __name__ == '__main__':
  unittest.main()
