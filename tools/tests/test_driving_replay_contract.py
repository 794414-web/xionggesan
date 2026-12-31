"""Real output contracts for motion quality, command shaping and frozen replay.

No native-controller mocks. The algorithm and runtime-independent output seam
are imported in full. Source-equivalence checks separately cover the off branch
of the native-dependent LongControl module; they do not claim native execution.
"""
import ast
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import unittest
import zipfile

CP = Path(__file__).resolve().parents[2]
WORKSPACE = CP.parents[1]
EVIDENCE = WORKSPACE / 'OP体验升级_20261212/driving'
sys.path.insert(0, str(CP))
from selfdrive.experience.contracts import SourceStamp
from selfdrive.experience.motion import AccelerationCommandSmoother, MotionSample, ReplayReport, quality
from selfdrive.experience.motion.control_output import LocalAccelerationCommandShaper
from selfdrive.experience.motion.replay import decode_legacy_row, iter_legacy_frames, logger_command_view


def sample(value, t_ns=0, sequence=None, epoch='test', **kwargs):
  return MotionSample(value, 'acceleration_command', 'm/s^2',
                      SourceStamp('commands', 'synthetic', 'replay', t_ns, sequence=sequence, epoch_id=epoch),
                      True, 'ok', **kwargs)


def apply(smoother, item, now_ns=None, epoch='test', lower=-4., upper=2.5, **kwargs):
  return smoother.update(item, now_ns=item.stamp.source_time_ns if now_ns is None else now_ns,
                          clock_domain='replay', epoch_id=epoch, lower=lower, upper=upper, **kwargs)


class QualityTests(unittest.TestCase):
  def test_zero_is_present_and_valid_when_stamp_is_zero(self):
    self.assertTrue(quality(sample(0.), 0, 'replay', 'test', .1).usable)

  def test_missing_value_and_nonfinite_are_unknown(self):
    for value in (None, math.nan, math.inf, -math.inf, True, '0', 10**500):
      with self.subTest(value=repr(value)[:20]):
        self.assertFalse(quality(sample(value), 0, 'replay', 'test', .1).usable)

  def test_validity_is_explicit_and_not_inferred_from_numeric_value(self):
    for valid in (False, None, 1):
      self.assertFalse(quality(replace(sample(0), valid=valid), 0, 'replay', 'test', .1).usable)

  def test_missing_future_and_cross_domain_times_do_not_get_retimestamped(self):
    for item in (sample(0,None), sample(0,2), replace(sample(0),stamp=SourceStamp('s','synthetic','wall',0,epoch_id='test'))):
      self.assertFalse(quality(item, 1, 'replay', 'test', .1).usable)

  def test_epoch_mismatch_and_missing_identity_are_unknown(self):
    self.assertFalse(quality(sample(0,epoch='old'), 0, 'replay', 'test', .1).usable)
    self.assertFalse(quality(replace(sample(0),stamp=SourceStamp('','synthetic','replay',0,epoch_id='test')),0,'replay','test',.1).usable)

  def test_exact_age_budget_and_unit_boundary(self):
    self.assertTrue(quality(sample(0),100_000_000,'replay','test',.1).usable)
    self.assertFalse(quality(sample(0),100_000_001,'replay','test',.1).usable)
    self.assertFalse(quality(replace(sample(0),unit='deg/s'),0,'replay','test',.1).usable)

  def test_invalid_sequence_is_unusable(self):
    for seq in (True, -1, '1', 1.0):
      self.assertFalse(quality(sample(0,sequence=seq),0,'replay','test',.1).usable)


class SmootherTests(unittest.TestCase):
  def test_disabled_is_exact_bounded_baseline(self):
    shaper = AccelerationCommandSmoother()
    for index, value in enumerate((-5., -4., -1., 0., 1.2, 2.5, 4., -0.0)):
      result = apply(shaper,sample(value,index*10_000_000))
      self.assertEqual(result.value,min(2.5,max(-4.,value)))
      self.assertFalse(result.applied)
      self.assertEqual(result.reason,'disabled')

  def test_hand_computed_finite_window_step(self):
    shaper = AccelerationCommandSmoother(enabled=True)
    self.assertEqual(apply(shaper,sample(0.,0)).value,0.)
    values = [apply(shaper,sample(.06,i*10_000_000)).value for i in range(1,5)]
    for observed, expected in zip(values,(0.,.02,.04,.06)):
      self.assertAlmostEqual(observed,expected,places=12)

  def test_large_step_has_hard_deviation_bound(self):
    shaper=AccelerationCommandSmoother(enabled=True)
    apply(shaper,sample(-2.,0))
    result=apply(shaper,sample(1.,10_000_000))
    self.assertAlmostEqual(result.value,.9)
    self.assertLessEqual(result.delay_bound_s,.05+1e-12)

  def test_every_decrease_passes_immediately_and_resets_history(self):
    shaper=AccelerationCommandSmoother(enabled=True)
    apply(shaper,sample(0.,0))
    self.assertAlmostEqual(apply(shaper,sample(.06,10_000_000)).value,0.)
    result=apply(shaper,sample(.03,20_000_000))
    self.assertEqual(result.value,.03)
    self.assertEqual(result.reason,'decrease_passthrough')
    self.assertEqual(apply(shaper,sample(-4.,30_000_000)).value,-4.)

  def test_tightened_bounds_are_not_smoothed_away(self):
    shaper=AccelerationCommandSmoother(enabled=True)
    apply(shaper,sample(-1.,0))
    self.assertEqual(apply(shaper,sample(1.,10_000_000),lower=.98).value,.98)
    self.assertEqual(apply(shaper,sample(1.,20_000_000),upper=-.5).value,-.5)

  def test_invalid_command_or_bounds_are_explicit_unknown(self):
    shaper=AccelerationCommandSmoother(enabled=True)
    for value, lo, hi in ((None,-4,2.5),(math.nan,-4,2.5),(1,2,1),(1,-4,math.inf)):
      self.assertIsNone(apply(shaper,sample(value),lower=lo,upper=hi).value)

  def test_filtered_or_inertial_feedback_cannot_be_used_as_command(self):
    for signal in ('acceleration_speed_kf','acceleration_inertial_long','acceleration_can_command'):
      result=apply(AccelerationCommandSmoother(enabled=True),replace(sample(1.),signal=signal))
      self.assertIsNone(result.value)
      self.assertEqual(result.reason,'not_an_acceleration_command')

  def test_stale_future_invalid_and_incompatible_clock_clear_history(self):
    for bad, now, epoch in ((sample(.06,0),100_000_001,'test'),(sample(.06,20_000_001),20_000_000,'test'),
                             (replace(sample(.06,20_000_000),valid=False),20_000_000,'test'),
                             (sample(.06,20_000_000,epoch='old'),20_000_000,'test')):
      shaper=AccelerationCommandSmoother(enabled=True)
      apply(shaper,sample(0.,0))
      result=apply(shaper,bad,now_ns=now,epoch=epoch)
      self.assertEqual(result.value,.06)
      self.assertFalse(result.applied)
      seeded=apply(shaper,sample(.06,200_000_000))
      self.assertEqual(seeded.reason,'source_reset')
      self.assertEqual(seeded.value,.06)

  def test_repeated_and_regressed_source_or_sequence_cannot_accumulate(self):
    for stamp_t, seq, now in ((0,2,10_000_000),(-1,2,10_000_000),(10_000_000,1,10_000_000)):
      shaper=AccelerationCommandSmoother(enabled=True)
      apply(shaper,sample(0.,0,sequence=1))
      result=apply(shaper,sample(.06,stamp_t,sequence=seq),now_ns=now)
      self.assertEqual(result.value,.06)
      self.assertFalse(result.applied)

  def test_gap_epoch_reset_and_bypass_have_no_old_tail(self):
    for mode in ('gap','epoch','bypass'):
      shaper=AccelerationCommandSmoother(enabled=True)
      apply(shaper,sample(0.,0))
      kwargs={'epoch':'new'} if mode=='epoch' else {}
      item=sample(.06,21_000_000 if mode=='gap' else 10_000_000,epoch='new' if mode=='epoch' else 'test')
      result=apply(shaper,item,bypass=mode=='bypass',**kwargs)
      self.assertEqual(result.value,.06)
      self.assertFalse(result.applied)

  def test_irregular_constant_steps_settle_within_fifty_ms(self):
    for intervals in ((15_000_000,)*6,(5_000_000,20_000_000,19_000_000,6_000_000,10_000_000)):
      shaper=AccelerationCommandSmoother(enabled=True)
      apply(shaper,sample(-.04,0))
      now=0
      settled=None
      step_at=intervals[0]
      for dt in intervals:
        now+=dt
        if abs(apply(shaper,sample(.04,now)).value-.04)<1e-12 and settled is None:
          settled=now-step_at
      self.assertIsNotNone(settled)
      self.assertLessEqual(settled,50_000_000)

  def test_seeded_property_sequence_preserves_bounds_and_braking(self):
    rng=random.Random(79193)
    shaper=AccelerationCommandSmoother(enabled=True)
    now=0
    previous=None
    for i in range(2500):
      target=round(rng.uniform(-4,2.5),5)
      now+=rng.randint(5_000_000,20_000_000)
      result=apply(shaper,sample(target,now,sequence=i))
      self.assertLessEqual(result.value,target+1e-12)
      self.assertGreaterEqual(result.value,target-.1-1e-12)
      self.assertGreaterEqual(result.value,-4.)
      self.assertLessEqual(result.value,2.5)
      if previous is not None and target<previous:
        self.assertEqual(result.value,target)
      previous=target

  def test_pathological_update_rate_has_bounded_storage(self):
    shaper=AccelerationCommandSmoother(enabled=True)
    reasons=[]
    for i in range(2000):
      reasons.append(apply(shaper,sample(.001*i,i)).reason)
      self.assertLessEqual(len(shaper._segments),512)
    self.assertIn('sample_rate_reset',reasons)

  def test_invalid_or_unbounded_budgets_reject(self):
    for key, value in (('enabled',1),('window_s',0),('window_s',1e-12),('window_s',.051),('max_gap_s',.101),
                       ('max_deficit_mps2',.201),('max_age_s',math.nan),('max_age_s',True)):
      with self.assertRaises(ValueError):
        AccelerationCommandSmoother(**{key:value})


class LocalOutputSeamTests(unittest.TestCase):
  def kwargs(self,now):
    return dict(lower=-4.,upper=2.5,now_ns=now,pid_active=True,can_valid=True,can_timeout=False,
                brake_pressed=False,gas_pressed=False,soft_hold=False,plan_receive_age_s=0.)

  def test_default_returns_exact_object_even_without_a_clock(self):
    seam=LocalAccelerationCommandShaper()
    baseline=object()
    self.assertIs(seam.update(baseline,**self.kwargs(None)),baseline)

  def test_enabled_local_command_outputs_are_real_algorithm_results(self):
    seam=LocalAccelerationCommandShaper(enabled=True)
    self.assertEqual(seam.update(0.,**self.kwargs(0)),0.)
    self.assertAlmostEqual(seam.update(.06,**self.kwargs(10_000_000)),0.)
    self.assertEqual(seam.last_result.reason,'shaped')
    self.assertEqual(seam.update(-1.,**self.kwargs(20_000_000)),-1.)

  def test_overrides_can_failure_stopping_and_receive_expiry_bypass(self):
    for change in ({'pid_active':False},{'can_valid':False},{'can_timeout':True},{'brake_pressed':True},
                   {'gas_pressed':True},{'soft_hold':True},{'plan_receive_age_s':.100001},
                   {'plan_receive_age_s':-.001},{'plan_receive_age_s':None}):
      with self.subTest(change=change):
        seam=LocalAccelerationCommandShaper(enabled=True)
        seam.update(0.,**self.kwargs(0))
        args=self.kwargs(10_000_000)
        args.update(change)
        self.assertEqual(seam.update(.06,**args),.06)
        self.assertEqual(seam.last_result.reason,'bypass')

  def test_reset_and_disabling_do_not_leave_history(self):
    seam=LocalAccelerationCommandShaper(enabled=True)
    seam.update(0.,**self.kwargs(0))
    seam.reset()
    self.assertEqual(seam.update(.06,**self.kwargs(10_000_000)),.06)
    seam.smoother.enabled=False
    self.assertEqual(seam.update(.07,**self.kwargs(None)),.07)
    self.assertIsNone(seam.last_result)

  def test_native_dependent_off_algorithm_is_structurally_unchanged(self):
    path='selfdrive/controls/lib/longcontrol.py'
    with zipfile.ZipFile(EVIDENCE/'baseline_owned_sources.zip') as archive:
      original=ast.parse(archive.read(path))
    current=ast.parse((CP/path).read_bytes())
    current.body=[node for node in current.body if not (isinstance(node,ast.Import) and any(x.name=='time' for x in node.names))
                  and not (isinstance(node,ast.ImportFrom) and node.module=='openpilot.selfdrive.experience.motion.control_output')]
    klass=next(x for x in current.body if isinstance(x,ast.ClassDef) and x.name=='LongControl')
    init=next(x for x in klass.body if isinstance(x,ast.FunctionDef) and x.name=='__init__')
    # Only the reviewed keyword-only injection may be folded back to the default store.
    self.assertEqual([ast.dump(arg) for arg in init.args.kwonlyargs], [ast.dump(ast.arg(arg='params'))])
    self.assertEqual(len(init.args.kw_defaults), 1)
    self.assertIsInstance(init.args.kw_defaults[0], ast.Constant)
    self.assertIsNone(init.args.kw_defaults[0].value)
    stores = [node for node in ast.walk(init) if isinstance(node, ast.Attribute)
              and isinstance(node.ctx, ast.Store) and ast.unparse(node) == 'self.params']
    self.assertEqual(len(stores), 1)
    assignment = next(node for node in init.body if isinstance(node, ast.Assign) and stores[0] in node.targets)
    expected = ast.parse('self.params = Params() if params is None else params').body[0]
    self.assertEqual(ast.dump(assignment), ast.dump(expected))
    init.args.kwonlyargs.pop()
    init.args.kw_defaults.pop()
    assignment.value = assignment.value.body
    self.assertEqual(init.args.args[-1].arg,'command_smoothing_enabled')
    self.assertIs(init.args.defaults[-1].value,False)
    init.args.args.pop()
    init.args.defaults.pop()
    init.body=[x for x in init.body if not (isinstance(x,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr=='command_shaper' for t in x.targets))]
    reset=next(x for x in klass.body if isinstance(x,ast.FunctionDef) and x.name=='reset')
    reset.body=[x for x in reset.body if 'self.command_shaper.reset()'!=ast.unparse(x)]
    update=next(x for x in klass.body if isinstance(x,ast.FunctionDef) and x.name=='update')
    hook=[x for x in update.body if isinstance(x,ast.If) and ast.unparse(x.test)=='self.command_shaper.enabled']
    self.assertEqual(len(hook),1)
    self.assertIn('float(self.last_output_accel)',ast.unparse(hook[0]))
    update.body.remove(hook[0])
    self.assertEqual(ast.dump(original,include_attributes=False),ast.dump(current,include_attributes=False))


class FrozenReplayTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    entries=json.loads((WORKSPACE/'OP体验升级_20261212/requirements/evidence/replay_data_identity.json').read_text(encoding='utf-8'))['files']
    cls.reports=[]
    cls.inputs=[]
    for entry in entries:
      report=ReplayReport(Path(entry['path']).name,entry['sha256'])
      current=[]
      for frame in iter_legacy_frames(WORKSPACE/entry['path'],entry['sha256'],report):
        eligible=frame.pid_active and frame.brake is False and frame.gas is False
        if eligible:
          current.append((frame,logger_command_view(frame)))
        elif current:
          cls.inputs.append(current)
          current=[]
      if current:
        cls.inputs.append(current)
      cls.reports.append(report)

  def test_five_hash_frozen_sources_and_exclusions_are_explicit(self):
    self.assertEqual([x.signal_rows for x in self.reports],[3098,395,321,81165,42813])
    self.assertEqual([x.invalid_json_lines for x in self.reports],[[],[],[],[81166],[]])
    self.assertEqual(sum(len(x) for x in self.inputs),7470)
    self.assertEqual(len(self.inputs),24)

  def test_no_missing_acu_imu_or_feedback_is_filled_from_commands(self):
    for report in self.reports:
      for signal in ('acceleration_inertial_long','acceleration_inertial_lat','yaw_rate'):
        self.assertEqual(report.coverage[signal]['present'],0)
      for counts in report.coverage.values():
        self.assertEqual(counts['producer_time_known'],0)
        self.assertEqual(counts['age_known'],0)
    for frame,view in self.inputs[0]:
      self.assertIsNone(frame.signals['acceleration_speed_kf'].value)
      self.assertIsNone(frame.signals['acceleration_command'].stamp.source_time_ns)
      self.assertEqual(view.timing_basis,'logger_sample_only')
      self.assertEqual(view.stamp.source_time_ns,frame.logger_time_ns)

  def test_nested_kf_acceleration_is_never_relabelled_as_inertial(self):
    frame=decode_legacy_row({'t':0.,'cs':{'aEgo':0.,'vEgo':0.,'valid':True,'tmo':False}},'nested',1)
    self.assertEqual(frame.signals['acceleration_speed_kf'].value,0.)
    self.assertIsNone(frame.signals['acceleration_command'].value)
    self.assertIsNone(frame.signals['acceleration_inertial_long'].value)
    self.assertFalse(quality(frame.signals['acceleration_speed_kf'],0,'replay','nested',.1).usable)

  def test_actual_same_input_outputs_clear_selection_gate_without_weaker_braking(self):
    selected=[]
    global_baseline=[]
    global_candidate=[]
    decreases=0
    for segment in self.inputs:
      on=AccelerationCommandSmoother(enabled=True)
      off=AccelerationCommandSmoother()
      prev=None
      for frame,view in segment:
        kwargs=dict(now_ns=frame.logger_time_ns,clock_domain='replay',epoch_id=frame.source_id,lower=-4.,upper=2.5)
        baseline=off.update(view,**kwargs)
        candidate=on.update(view,**kwargs)
        self.assertEqual(baseline.value,view.value)
        self.assertLessEqual(candidate.value,baseline.value+1e-12)
        self.assertLessEqual(baseline.value-candidate.value,.1+1e-12)
        self.assertTrue(-4.<=candidate.value<=2.5)
        if prev:
          global_baseline.append(abs(baseline.value-prev[0]))
          global_candidate.append(abs(candidate.value-prev[1]))
          if baseline.value<prev[0]:
            decreases+=1
            self.assertEqual(candidate.value,baseline.value)
          if frame.source_id=='run_20261130_040531.jsonl' and 26658<frame.line<=27023:
            selected.append((abs(baseline.value-prev[0]),abs(candidate.value-prev[1])))
        prev=(baseline.value,candidate.value)
    def p95(values):
      values=sorted(values)
      return values[math.ceil(.95*len(values))-1]
    self.assertEqual(len(selected),365)
    self.assertEqual(decreases,1524)
    self.assertGreaterEqual(1-p95([c for b,c in selected])/p95([b for b,c in selected]),.1)
    self.assertGreaterEqual(1-p95(global_candidate)/p95(global_baseline),.1)


if __name__=='__main__':
  unittest.main(verbosity=2)
