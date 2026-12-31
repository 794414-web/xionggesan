"""Behavioral traffic profile, spatial, provenance and causal temporal contracts.

No network/camera/device/weight installation. Pinned local ONNX headers are read
only; model inference is measured separately by the paired evaluation tool.
"""
from pathlib import Path
import contextlib
import io
from dataclasses import replace
import importlib.util
import itertools
import json
import os
import stat
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.perception import vision_state
from openpilot.selfdrive.experience.perception import profiles as p
from openpilot.selfdrive.experience.perception.signals import adapt_detections, choose_group
from openpilot.selfdrive.experience.perception.temporal import TemporalLightDecision
from openpilot.selfdrive.carrot import trafficlight_vision as v
WORKSPACE = ROOT.parents[1]
MODEL_DIR = WORKSPACE/'红绿灯模型核验_20261212/onnx_candidates'
if 'OP_TEST_MODEL_DIR' in os.environ:
  # Read-only external fixtures for a private source mirror, never a model override.
  MODEL_DIR = Path(os.environ['OP_TEST_MODEL_DIR'])
  if not MODEL_DIR.is_absolute() or not MODEL_DIR.is_dir():
    raise ValueError('OP_TEST_MODEL_DIR requires an existing absolute fixture directory')
  for profile, size in zip(p.PROFILES[1:], (512, 640)):
    model = MODEL_DIR/f'yolov8n_sixclass_{size}_fp32.onnx'
    if not stat.S_ISREG(model.lstat().st_mode):
      raise ValueError('OP_TEST_MODEL_DIR fixture must be a regular file: ' + str(model))
    if p.select_profile(model) != profile or p.validate_static_onnx(profile, model) != profile:
      raise ValueError('OP_TEST_MODEL_DIR fixture contract mismatch: ' + str(model))


def stamp(i=1, t=None, epoch='test', domain='replay', kind='historical_replay'):
  return SourceStamp('test-frames', kind, domain, i * 125000000 if t is None else t,
                     9000000000 + i, i, epoch)


def rows(cls, box=(270., 100., 310., 140.), conf=.9):
  return [(cls, conf, *box)]


def run(engine, cls, i, profile=p.PROFILES[1], box=(270., 100., 310., 140.)):
  s = stamp(i)
  ds = adapt_detections(rows(cls, box), profile, s)
  return engine.update(ds, s, now_ns=s.source_time_ns, clock_domain=s.clock_domain, epoch_id=s.epoch_id)


class ProfileContractTests(unittest.TestCase):
  def test_actual_three_models_have_pinned_sha_names_static_io_and_licenses(self):
    models = [ROOT/'tools/camerastream/best.onnx'] + [
      MODEL_DIR/f'yolov8n_sixclass_{size}_fp32.onnx' for size in (512, 640)]
    for profile, path in zip(p.PROFILES, models):
      with self.subTest(profile=profile.profile_id):
        self.assertEqual(p.select_profile(path), profile)
        self.assertEqual(p.validate_static_onnx(profile, path), profile)
        self.assertIn('AGPL', profile.license)
        with self.assertRaises(p.ProfileError): p.select_profile(path, 'unknown-profile')

  def test_unregistered_bytes_are_refused_before_a_backend_is_imported(self):
    with tempfile.TemporaryDirectory() as temp:
      model = Path(temp)/'unregistered.onnx'; model.write_bytes(b'looks like 6 classes')
      with self.assertRaises(p.ProfileError): v.YoloBackend(str(model))

  def test_lookalike_or_changed_semantics_are_not_a_profile(self):
    bad = p.PROFILES[1]._replace(semantics=p.LEGACY_SEMANTICS[:6])
    with self.assertRaises(p.ProfileError): adapt_detections(rows(0), bad, stamp())

  def test_io_names_order_and_every_shape_dtype_layout_boundary(self):
    profile = p.PROFILES[1]
    good_in = [(profile.input_name, profile.input_shape, profile.dtype)]
    good_out = [(profile.output_name, profile.output_shape, profile.dtype)]
    names = str(dict(enumerate(profile.names)))
    self.assertEqual(p.validate_io(profile, good_in, good_out, names), profile)
    for inputs, outputs, metadata in [
      ([('wrong', profile.input_shape, 'float32')], good_out, names),
      ([('images', (2, 3, 512, 512), 'float32')], good_out, names),
      ([('images', (1, 512, 512, 3), 'float32')], good_out, names),
      ([('images', (1, 3, 640, 640), 'float32')], good_out, names),
      ([('images', profile.input_shape, 'float16')], good_out, names),
      (good_in, [('output0', (1, 5376, 10), 'float32')], names),
      (good_in, [('output0', (1, 100, 6), 'float32')], names),
      (good_in, good_out * 2, names),
      (good_in, good_out, str(dict(enumerate(profile.names[::-1])))),
      (good_in, good_out, "__import__('os').system('false')"),
      (good_in, good_out, "{1:'green_light'}"),
      (good_in, good_out, "{False:'traffic_light'}")]:
      with self.subTest(inputs=inputs, outputs=outputs, metadata=metadata):
        with self.assertRaises(p.ProfileError): p.validate_io(profile, inputs, outputs, metadata)

  def test_array_dtype_batch_layout_finite_and_probability_are_strict(self):
    profile = p.PROFILES[1]
    out = np.zeros(profile.output_shape, np.float32)
    self.assertIs(p.validate_array(profile, out, output=True), out)
    invalid = [out.astype(np.float16), out.transpose(0, 2, 1), out[0],
               np.full(profile.output_shape, np.nan, np.float32),
               np.full(profile.output_shape, np.inf, np.float32)]
    neg_box = out.copy(); neg_box[0, 2, 0] = -1; invalid.append(neg_box)
    for probability in (-.01, 1.01):
      bad = out.copy(); bad[0, 4, 0] = probability; invalid.append(bad)
    for value in invalid:
      with self.assertRaises(p.ProfileError): p.validate_array(profile, value, output=True)
    for dtype in (np.float16, np.int8):
      with self.assertRaises(p.ProfileError): p.validate_array(profile, np.zeros(profile.input_shape, dtype))
    with self.assertRaises(p.ProfileError): p.validate_array(profile, np.full(profile.input_shape, 1.01, np.float32))

  def test_yellow_generic_and_direction_never_create_green_for_sixclass(self):
    for profile in p.PROFILES[1:]:
      for cls, expected_color in enumerate(('unknown', 'green', 'unknown', 'red', 'unknown', 'yellow')):
        with self.subTest(profile=profile.profile_id, cls=cls):
          ds = adapt_detections(rows(cls), profile, stamp())
          self.assertEqual(ds[0].color, expected_color)
          out = choose_group(ds, 640, 640)
          self.assertEqual(out.color, expected_color)
          self.assertNotEqual(out.state, 2 if cls != 1 else -1)

  def test_legacy_seven_is_independent_and_does_not_erase_direction(self):
    expected = [('green', 'unspecified'), ('green', 'unspecified'), ('red', 'unspecified'),
                ('red', 'left'), ('yellow', 'unspecified'), ('green', 'left'), ('red_yellow', 'unspecified')]
    for cls, semantic in enumerate(expected):
      d = adapt_detections(rows(cls), p.PROFILES[0], stamp())[0]
      self.assertEqual((d.color, d.direction), semantic)
    for cls in (3, 5):
      self.assertEqual(choose_group(adapt_detections(rows(cls), p.PROFILES[0], stamp()), 640, 640).color, 'unknown')

  def test_bad_class_confidence_coordinates_and_raw_decoder_are_rejected(self):
    for row in [(True, .9, 1., 1., 20., 20.), (6, .9, 1., 1., 20., 20.),
                (-1, .9, 1., 1., 20., 20.), (1, 1.1, 1., 1., 20., 20.),
                (1, .9, 1., 1., float('nan'), 20.), (1, .9, 20., 1., 1., 20.)]:
      with self.assertRaises(p.ProfileError): adapt_detections([row], p.PROFILES[1], stamp())
    for value in (np.zeros((2, 10, 5376), np.float32), np.zeros((1, 9, 5376), np.float32),
                  np.full((1, 10, 5376), np.nan, np.float32)):
      with self.assertRaises(ValueError): v.decode_yolo_output(value, .35, .45, 1, 0, 0, 512)

  def test_runtime_sixclass_profile_is_passed_to_facade(self):
    sm = v.LightStateMachine(profile=p.PROFILES[1])
    for cls in (0, 2, 4, 5):
      cand = sm.candidate_from(rows(cls), 640, 640)
      self.assertNotEqual(cand[0], 2)
    self.assertEqual(sm.candidate_from(rows(5), 640, 640)[0], 3)


class SpatialAndTemporalTests(unittest.TestCase):
  def test_colored_signal_wins_over_housing_and_unknown_does_not_bridge_groups(self):
    ds = rows(0, (230., 70., 350., 200.)) + rows(3)
    result = choose_group(adapt_detections(ds, p.PROFILES[1], stamp()), 640, 640)
    self.assertEqual(result.color, 'red')
    self.assertEqual(result.group_size, 1)

  def test_connected_components_are_permutation_invariant_and_red_yellow_veto_green(self):
    ds = rows(1) + rows(3, (310., 102., 350., 142.), .36) + rows(5, (350., 100., 390., 140.))
    for order in itertools.permutations(ds):
      result = choose_group(adapt_detections(order, p.PROFILES[1], stamp()), 640, 640)
      self.assertEqual(result.color, 'red')
      self.assertEqual(result.group_size, 3)
    result = choose_group(adapt_detections(rows(1) + rows(5), p.PROFILES[1], stamp()), 640, 640)
    self.assertEqual(result.color, 'yellow')

  def test_unknown_direction_overlap_prevents_color_assignment(self):
    ds = adapt_detections(rows(1) + rows(2), p.PROFILES[1], stamp())
    out = choose_group(ds, 640, 640)
    self.assertEqual(out.color, 'unknown')
    self.assertEqual(out.reason, 'direction_color_ambiguous')

  def test_green_yellow_unknown_cannot_preserve_old_green(self):
    for interrupter in (0, 2, 4, 5, 3):
      engine = TemporalLightDecision(640, 640)
      self.assertEqual(run(engine, 1, 1).value.state, 0)
      self.assertEqual(run(engine, 1, 2).value.state, 2)
      out = run(engine, interrupter, 3)
      self.assertNotEqual(out.value.state, 2)
      self.assertEqual(run(engine, 1, 4).value.state, 0)
      self.assertEqual(run(engine, 1, 5).value.state, 2)

  def test_different_spatial_track_cannot_aggregate_green_votes(self):
    engine = TemporalLightDecision(640, 640)
    self.assertEqual(run(engine, 1, 1, box=(40., 100., 80., 140.)).value.state, 0)
    self.assertEqual(run(engine, 1, 2, box=(550., 100., 590., 140.)).value.state, 0)
    self.assertEqual(run(engine, 1, 3, box=(550., 100., 590., 140.)).value.state, 2)

  def test_duplicate_regression_future_stale_missing_and_clock_mismatch_retract_green(self):
    for bad, now, domain, epoch in [(stamp(2), 250000000, 'replay', 'test'),
       (stamp(1), 250000000, 'replay', 'test'), (stamp(3, t=999999999), 250000000, 'replay', 'test'),
       (stamp(3), 875000000, 'replay', 'test'), (replace(stamp(3), source_time_ns=None), 375000000, 'replay', 'test'),
       (stamp(3), 375000000, 'wall', 'test'), (stamp(3), 375000000, 'replay', 'different')]:
      engine = TemporalLightDecision(640, 640)
      run(engine, 1, 1); self.assertEqual(run(engine, 1, 2).value.state, 2)
      ds = adapt_detections(rows(1), p.PROFILES[1], bad)
      out = engine.update(ds, bad, now_ns=now, clock_domain=domain, epoch_id=epoch)
      self.assertFalse(out.valid)
      self.assertEqual(out.value.state, 0)
      self.assertEqual(engine.hist, [])
      self.assertEqual(run(engine, 1, 3).value.state, 0)

  def test_new_epoch_requires_new_confirmation_and_source_time_is_preserved(self):
    engine = TemporalLightDecision(640, 640)
    run(engine, 1, 1); run(engine, 1, 2)
    s = stamp(1, epoch='new-session')
    out = engine.update(adapt_detections(rows(1), p.PROFILES[1], s), s,
                        now_ns=s.source_time_ns, clock_domain='replay', epoch_id='new-session')
    self.assertEqual(out.value.state, 0)
    self.assertIs(out.stamp, s)
    self.assertNotEqual(out.stamp.received_mono_ns, out.stamp.source_time_ns)

  def test_equal_time_flood_cannot_confirm_green_and_positive_age_boundary_is_exact(self):
    engine = TemporalLightDecision(640, 640)
    run(engine, 1, 1)
    s = stamp(2, t=125000000)
    out = engine.update(adapt_detections(rows(1), p.PROFILES[1], s), s,
                        now_ns=125000000, clock_domain='replay', epoch_id='test')
    self.assertEqual(out.value.state, 0)
    for age, valid in ((499999999, True), (500000000, False)):
      engine = TemporalLightDecision(640, 640); s = stamp(1)
      out = engine.update(adapt_detections(rows(3), p.PROFILES[1], s), s,
                          now_ns=s.source_time_ns + age, clock_domain='replay', epoch_id='test')
      self.assertEqual(out.reason.startswith('confirming'), valid)

  def test_runtime_inference_failure_publishes_unknown_and_returns_nonzero(self):
    image = np.zeros((120, 160, 3), np.uint8)
    args = NS(force=True,hz=10.,model='injected',imgsz=0,conf=.35,iou=.45,resize='letterbox',window=.8,
              video='',stream='road',audit='',audit_max=0,verbose=False,lat_limit=10000.,once=True,
              snapshot='',allow_heuristic=False)
    with tempfile.TemporaryDirectory() as temp:
      args.state_path = str(Path(temp)/'state')
      backend = NS(kind='injected',resize='letterbox',profile=p.PROFILES[1],infer=lambda _: (_ for _ in ()).throw(p.ProfileError('nonfinite')))
      with patch.object(v,'YoloBackend',return_value=backend),patch.object(v,'param_num',return_value=0), \
           patch.object(v,'Nv12Source',return_value=NS(read=lambda _: (image,1,1.))), \
           patch.object(v.LiveFrameGate,'check',return_value={'reason':'fresh_frame'}), \
           patch.object(v,'nav_gate',return_value=(None,False)):
        self.assertEqual(v.run_loop(args), 2)
      payload = json.loads(Path(args.state_path).read_text())
      self.assertEqual(payload['state'],0)


class RuntimeProfileIntegrationTests(unittest.TestCase):
  def run_frames(self, classes, *, video=False, failure_at=None):
    image=np.zeros((240,320,3),np.uint8)
    events=iter(enumerate(classes));current={};outputs=[]
    class Clock:
      CLOCK_BOOTTIME=7
      def __init__(self): self.boot=1000.;self.mono=50.;self.wall=1800000000.
      def clock_gettime(self,domain):
        if video: raise AssertionError('video must not read BOOTTIME')
        return self.boot
      def monotonic(self):return self.mono
      def time(self):return self.wall
      def sleep(self,duration):pass
    clock=Clock()
    closed=[]
    src=NS(source_time_ns=0)
    src.close=lambda:closed.append('source')
    def read(timeout=0):
      try:i,cls=next(events)
      except StopIteration:raise KeyboardInterrupt
      clock.boot=1000.+i*.125;clock.mono=50.+i*.125
      src.source_time_ns=1000000000000+i*125000000-50000000+7
      current.update(i=i,cls=cls)
      return image,i,src.source_time_ns/1e9
    src.read=read
    def infer(bgr):
      if current['i']==failure_at:raise p.ProfileError('output_nonfinite')
      return [] if current['cls'] is None else rows(current['cls'],(140.,50.,170.,80.))
    class Capture:
      def isOpened(self):return True
      def read(self):
        try:got=read()
        except KeyboardInterrupt:return False,None
        return True,got[0]
      def get(self,prop):return current['i']*125.
      def release(self):closed.append('video')
    with tempfile.TemporaryDirectory() as temp:
      args=NS(force=True,hz=10.,model='injected',imgsz=0,conf=.35,iou=.45,resize='letterbox',window=.8,
              video='recorded.mp4' if video else '',stream='road',audit='',audit_max=0,verbose=False,
              lat_limit=10000.,once=False,snapshot='',allow_heuristic=False,state_path=str(Path(temp)/'state'))
      backend=NS(kind='controlled-profile',resize='letterbox',profile=p.PROFILES[1],infer=infer,
                 close=lambda:closed.append('backend'))
      original_publish=v.publish
      def capture(*args,**kwargs):
        original_publish(*args,**kwargs)
        outputs.append(json.loads(Path(args[0]).read_text()))
      with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(v,'YoloBackend',return_value=backend))
        stack.enter_context(patch.object(v,'param_num',return_value=0))
        stack.enter_context(patch.object(v,'Nv12Source',return_value=src))
        stack.enter_context(patch.object(v,'nav_gate',return_value=(None,False)))
        stack.enter_context(patch.object(v,'publish',side_effect=capture))
        stack.enter_context(patch.object(v,'time',clock))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        if video:
          stack.enter_context(patch.dict(sys.modules,{'cv2':NS(VideoCapture=lambda _:Capture(),CAP_PROP_POS_MSEC=0)}))
        code=v.run_loop(args)
      self.assertEqual(closed, ['video', 'backend'] if video else ['source', 'backend'])
    return code,outputs

  def test_actual_loop_sixclass_generic_yellow_and_missing_immediately_retract_green(self):
    for cls in (0,2,4,5,None):
      code,outputs=self.run_frames([1,1,cls])
      frames=[r for r in outputs if 'rz' in r]
      self.assertEqual(code,0)
      self.assertEqual([r['state'] for r in frames[:2]],[0,2])
      self.assertEqual(len(frames),3,'unknown withdrawal must bypass the half-second publication throttle')
      self.assertEqual(frames[-1]['state'],3 if cls==5 else 0)
      self.assertEqual(frames[-1]['profile_id'],'six-class-512-v1')
      self.assertEqual(frames[-1]['source_kind'],'camera_live')
      self.assertEqual(frames[-1]['source_time_ns'],1000200000007)
      self.assertNotEqual(frames[-1]['source_time_ns'],frames[-1]['received_mono_ns'])

  def test_actual_loop_video_uses_replay_pts_instead_of_playback_wall_and_mono(self):
    code,outputs=self.run_frames([1,1,5],video=True)
    frames=[r for r in outputs if 'rz' in r]
    self.assertEqual(code,0)
    self.assertEqual([r['state'] for r in frames],[0,2,3])
    self.assertEqual([r['source_time_ns'] for r in frames],[0,125000000,250000000])
    self.assertTrue(all(r['source_kind']=='historical_replay' and r['source_clock']=='replay' for r in frames))

  def test_actual_loop_inference_contract_failure_withdraws_existing_green_and_returns_two(self):
    code,outputs=self.run_frames([1,1,1],failure_at=2)
    self.assertEqual(code,2)
    self.assertIn(2,[r['state'] for r in outputs])
    failed=next(i for i,r in enumerate(outputs) if r.get('reason')=='inference_contract_failed')
    self.assertTrue(all(r['state']==0 for r in outputs[failed:]))

  def test_direct_detection_invalid_semantics_finite_and_stamp_fail_unknown(self):
    s=stamp(1);good=adapt_detections(rows(1),p.PROFILES[1],s)[0]
    for bad in (good._replace(color='invented'),good._replace(direction='straight-guessed'),
                good._replace(confidence=float('nan')),good._replace(box=(1.,1.,float('inf'),20.)),
                good._replace(stamp=stamp(2))):
      engine=TemporalLightDecision(640,640)
      out=engine.update([bad],s,now_ns=s.source_time_ns,clock_domain='replay',epoch_id='test')
      self.assertFalse(out.valid);self.assertEqual(out.value.state,0);self.assertEqual(engine.hist,[])
    for bad_stamp,bad_decision in ((s,None),(None,good),('malformed',None)):
      engine=TemporalLightDecision(640,640)
      out=engine.advance(bad_decision,bad_stamp,now_ns=0,clock_domain='replay',epoch_id='test')
      self.assertFalse(out.valid);self.assertEqual(out.value.state,0)
    engine=TemporalLightDecision(640,640)
    out=engine.observe(0,None,s)
    self.assertFalse(out.valid);self.assertEqual(out.value.state,0)


class BackendLifecycleContracts(unittest.TestCase):
  def test_yolo_backend_closes_owned_inference_resource_once_after_failure(self):
    import builtins
    resource = NS(closes=0)
    resource.setPreferableBackend = lambda value: None
    resource.setPreferableTarget = lambda value: None
    resource.close = lambda: setattr(resource, 'closes', resource.closes + 1)
    fake_cv2 = NS(dnn=NS(DNN_BACKEND_OPENCV=1, DNN_TARGET_CPU=2,
                         readNetFromONNX=lambda path: resource))
    original_import = builtins.__import__
    def import_without_ort(name, *args, **kwargs):
      if name == 'onnxruntime':
        raise ImportError('offline test selects installed OpenCV backend')
      return original_import(name, *args, **kwargs)
    with patch('builtins.__import__', side_effect=import_without_ort), \
         patch.dict(sys.modules, {'cv2': fake_cv2}), \
         patch.object(p, 'validate_static_onnx', return_value=p.PROFILES[0]):
      backend = v.YoloBackend(str(ROOT / 'tools/camerastream/best.onnx'))
      self.assertTrue(backend._loaded)
      def fail(_image):
        raise RuntimeError('injected inference failure')
      backend._infer = fail
      with self.assertRaisesRegex(RuntimeError, 'injected inference failure'):
        backend.infer(None)
      self.assertTrue(backend._failed)
      self.assertTrue(backend._closed)
      backend.close()
      self.assertEqual(resource.closes, 1)
      with self.assertRaisesRegex(RuntimeError, 'backend_not_available'):
        backend.infer(None)


class SharedVisionStateContracts(unittest.TestCase):
  @staticmethod
  def payload(*, source='camera:road', epoch='boot-a', sequence=1, source_ns=10_000_000_000,
              state=2, confidence=.9, kind='camera_live'):
    return {'observation_version': 1, 'source_id': source, 'source_kind': kind,
            'source_clock': 'boottime', 'source_time_ns': source_ns,
            'sequence': sequence, 'epoch_id': epoch,
            'frame_clock': 'CLOCK_BOOTTIME', 'frame_id': sequence,
            'frame_ts': source_ns / 1e9, 'state': state, 'conf': confidence}

  @staticmethod
  def evaluate(payload, previous=None, now=None):
    return vision_state.evaluate_vision_state(payload, now_boottime_ns=now, previous=previous)

  def test_frozen_records_and_signature(self):
    self.assertEqual(vision_state.VisionWatermark._fields,
                     ('source_id', 'epoch_id', 'sequence', 'source_time_ns', 'payload_digest',
                      'diagnostic_state', 'fusion_state', 'confidence', 'confirmed', 'retired_epochs'))
    self.assertEqual(vision_state.VisionEvaluation._fields,
                     ('diagnostic_state', 'fusion_state', 'confidence', 'reason', 'source_kind',
                      'source_age_s', 'watermark', 'new_observation'))
    self.assertEqual(tuple(vision_state.evaluate_vision_state.__annotations__),
                     ('payload', 'now_boottime_ns', 'previous', 'return'))

  def test_pending_then_strictly_increasing_live_sample_confirms(self):
    first_payload = self.payload()
    first = self.evaluate(first_payload, now=first_payload['source_time_ns'])
    self.assertEqual((first.diagnostic_state, first.fusion_state, first.reason, first.new_observation),
                     (2, 0, 'source_epoch_pending', True))
    next_payload = self.payload(sequence=2, source_ns=10_100_000_000)
    confirmed = self.evaluate(next_payload, first.watermark, now=next_payload['source_time_ns'])
    self.assertEqual((confirmed.fusion_state, confirmed.watermark.confirmed, confirmed.reason),
                     (2, True, 'live_observation'))

  def test_duplicate_only_keeps_original_eof_lease(self):
    first_payload = self.payload()
    first = self.evaluate(first_payload, now=first_payload['source_time_ns'])
    next_payload = self.payload(sequence=2, source_ns=10_100_000_000)
    confirmed = self.evaluate(next_payload, first.watermark, now=next_payload['source_time_ns'])
    duplicate = self.evaluate(next_payload, confirmed.watermark,
                              now=next_payload['source_time_ns'] + 499_999_999)
    self.assertEqual(duplicate.fusion_state, 2)
    self.assertFalse(duplicate.new_observation)
    self.assertEqual(duplicate.watermark, confirmed.watermark)
    stale = self.evaluate(next_payload, duplicate.watermark,
                          now=next_payload['source_time_ns'] + 500_000_000)
    self.assertEqual(stale.fusion_state, 0)
    self.assertFalse(stale.watermark.confirmed)
    replay = self.evaluate(next_payload, stale.watermark,
                           now=next_payload['source_time_ns'] + 100_000_000)
    self.assertEqual((replay.fusion_state, replay.reason), (0, 'duplicate_observation'))

  def test_eof_exact_boundary_and_bad_payload_do_not_advance_watermark(self):
    first_payload = self.payload()
    first = self.evaluate(first_payload, now=first_payload['source_time_ns'])
    candidate = self.payload(sequence=2, source_ns=10_100_000_000)
    fresh = self.evaluate(candidate, first.watermark,
                          now=candidate['source_time_ns'] + 499_999_999)
    stale = self.evaluate(candidate, first.watermark,
                          now=candidate['source_time_ns'] + 500_000_000)
    self.assertEqual(fresh.fusion_state, 2)
    self.assertAlmostEqual(fresh.source_age_s, 0.499999999, places=9)
    self.assertEqual((stale.fusion_state, stale.reason), (0, 'source_stale'))
    self.assertEqual(stale.watermark.sequence, 1)
    bad = self.payload(sequence=3, source_ns=10_300_000_000, confidence=float('nan'))
    rejected = self.evaluate(bad, first.watermark, now=bad['source_time_ns'])
    self.assertEqual(rejected.watermark.sequence, 1)
    valid = self.payload(sequence=2, source_ns=10_200_000_000)
    accepted = self.evaluate(valid, rejected.watermark, now=valid['source_time_ns'])
    self.assertEqual((accepted.fusion_state, accepted.watermark.sequence), (2, 2))
    changed = self.evaluate(dict(valid, state=1), accepted.watermark, now=valid['source_time_ns'])
    self.assertEqual((changed.fusion_state, changed.reason, changed.watermark.sequence),
                     (0, 'same_sequence_changed', 2))

  def test_source_epoch_switch_pending_and_retired_epoch_rejected(self):
    first_payload = self.payload()
    pending = self.evaluate(first_payload, now=first_payload['source_time_ns'])
    next_payload = self.payload(sequence=2, source_ns=10_100_000_000)
    current = self.evaluate(next_payload, pending.watermark, now=next_payload['source_time_ns'])
    changed = self.payload(source='camera:wide', epoch='boot-b', sequence=1,
                           source_ns=10_200_000_000)
    switched = self.evaluate(changed, current.watermark, now=changed['source_time_ns'])
    self.assertEqual((switched.fusion_state, switched.reason), (0, 'source_epoch_pending'))
    self.assertIn(('camera:road', 'boot-a'), switched.watermark.retired_epochs)
    confirmed_payload = dict(changed, sequence=2, source_time_ns=10_300_000_000,
                             frame_id=2, frame_ts=10.3)
    confirmed = self.evaluate(confirmed_payload, switched.watermark,
                              now=confirmed_payload['source_time_ns'])
    retired = self.evaluate(next_payload, confirmed.watermark, now=next_payload['source_time_ns'])
    self.assertEqual((confirmed.fusion_state, retired.fusion_state, retired.reason),
                     (2, 0, 'retired_epoch'))

  def test_missing_legacy_replay_synthetic_and_bad_values_stay_non_fusing(self):
    missing = self.evaluate({}, now=None)
    self.assertEqual((missing.fusion_state, missing.reason, missing.watermark),
                     (0, 'observation_missing', None))
    legacy = self.evaluate({'state': 1, 'conf': .8, 'ts': 10.0})
    self.assertEqual((legacy.diagnostic_state, legacy.fusion_state, legacy.reason),
                     (1, 0, 'legacy_provenance_unknown'))
    yellow = self.payload(state=3)
    yellow_result = self.evaluate(yellow, now=yellow['source_time_ns'])
    self.assertEqual((yellow_result.diagnostic_state, yellow_result.fusion_state,
                      yellow_result.reason), (3, 0, 'diagnostic_state_not_fusable'))
    for kind in ('historical_replay', 'synthetic'):
      row = self.payload(kind=kind)
      diagnostic = self.evaluate(row, now=None)
      self.assertEqual((diagnostic.diagnostic_state, diagnostic.fusion_state, diagnostic.reason),
                       (2, 0, 'diagnostic_source_only'))
    for bad in (True, 3, -1, float('inf'), float('nan')):
      row = self.payload(confidence=bad)
      self.assertEqual(self.evaluate(row, now=row['source_time_ns']).fusion_state, 0)

  def test_missing_payload_withdraws_but_preserves_high_watermark(self):
    first_payload = self.payload()
    first = self.evaluate(first_payload, now=first_payload['source_time_ns'])
    next_payload = self.payload(sequence=2, source_ns=10_100_000_000)
    confirmed = self.evaluate(next_payload, first.watermark, now=next_payload['source_time_ns'])
    missing = self.evaluate({}, confirmed.watermark)
    self.assertEqual((missing.fusion_state, missing.watermark.sequence, missing.watermark.confirmed),
                     (0, 2, False))
    repeated = self.evaluate(next_payload, missing.watermark, now=10_200_000_000)
    self.assertEqual(repeated.fusion_state, 0)

  def test_retired_epoch_table_is_bounded_and_fail_closed_when_full(self):
    seed = self.payload(source='camera', epoch='epoch-0', sequence=0)
    watermark = self.evaluate(seed, now=seed['source_time_ns']).watermark
    seed_next = self.payload(source='camera', epoch='epoch-0', sequence=1,
                             source_ns=10_000_000_001)
    watermark = self.evaluate(seed_next, watermark, now=seed_next['source_time_ns']).watermark
    for number in range(1, 17):
      candidate = self.payload(source='camera', epoch='epoch-%d' % number,
                               sequence=0, source_ns=10_000_000_000 + number * 100)
      pending = self.evaluate(candidate, watermark, now=candidate['source_time_ns'])
      watermark = pending.watermark
      if number < 16:
        accepted = self.payload(source='camera', epoch='epoch-%d' % number, sequence=1,
                                source_ns=10_000_000_001 + number * 100)
        watermark = self.evaluate(accepted, watermark, now=accepted['source_time_ns']).watermark
    self.assertEqual(len(watermark.retired_epochs), vision_state.MAX_RETIRED_EPOCHS)
    next_frame = self.payload(source='camera', epoch='epoch-16', sequence=1,
                              source_ns=10_000_000_001 + 16 * 100)
    blocked = self.evaluate(next_frame, watermark, now=next_frame['source_time_ns'])
    self.assertEqual((blocked.fusion_state, blocked.reason), (0, 'retired_epoch_limit_reached'))
    another_epoch = self.payload(source='camera', epoch='epoch-17', sequence=0,
                                 source_ns=10_000_000_002 + 17 * 100)
    still_blocked = self.evaluate(another_epoch, blocked.watermark, now=another_epoch['source_time_ns'])
    self.assertEqual(still_blocked.fusion_state, 0)
    self.assertEqual(len(still_blocked.watermark.retired_epochs), 16)


if __name__ == '__main__':
  unittest.main(verbosity=2)
