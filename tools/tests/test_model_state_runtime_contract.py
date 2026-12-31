"""Normal-import contracts for the shared modeld state and runtime lifecycle."""
from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.experience.compute import BackendQualification, BackendSpec, GraphSpec, InferenceSession, TensorSpec
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.model_artifacts import MODEL_FILES, describe_bundle
from openpilot.selfdrive.modeld.model_state import InputQueues, ModelState
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.runners.inference_backend import SessionBundleRunner
from openpilot.selfdrive.modeld.runners.tinygrad_backend import TinygradBackend
from openpilot.selfdrive.modeld import modeld


VISION_SLICES = {
  'meta': slice(0, 55), 'desire_pred': slice(55, 87), 'pose': slice(87, 99),
  'wide_from_device_euler': slice(99, 105), 'road_transform': slice(105, 117),
  'lane_lines': slice(117, 645), 'lane_lines_prob': slice(645, 653),
  'road_edges': slice(653, 917), 'lead': slice(917, 1061), 'lead_prob': slice(1061, 1064),
  'hidden_state': slice(1064, 1576), 'pad': slice(0, None),
}
POLICY_SLICES = {'plan': slice(0, 990), 'desire_state': slice(990, 998), 'pad': slice(-2, None)}
VISION_INPUTS = {'img': (1, 1)}
POLICY_INPUTS = {'desire_pulse': (1, 25, 8), 'traffic_convention': (1, 2), 'features_buffer': (1, 25, 512)}
RUNTIME_SHA = 'd' * 64


def metadata(inputs, slices, size):
  return {'input_shapes': inputs, 'output_shapes': {'outputs': (1, size)}, 'output_slices': slices}


def write_bundle(directory):
  directory.mkdir(parents=True, exist_ok=True)
  (directory / MODEL_FILES[0]).write_bytes(pickle.dumps(['GPU']))
  (directory / MODEL_FILES[1]).write_bytes(pickle.dumps(['GPU']))
  (directory / MODEL_FILES[2]).write_bytes(pickle.dumps(metadata(VISION_INPUTS, VISION_SLICES, 1576)))
  (directory / MODEL_FILES[3]).write_bytes(pickle.dumps(metadata(POLICY_INPUTS, POLICY_SLICES, 1000)))
  return tuple(directory / name for name in MODEL_FILES)


def model_output(name):
  size = 1576 if name == 'vision' else 1000
  return TensorSpec('outputs', (1, size), 'float32')


class RuntimeFrame:
  def __init__(self, name, events):
    self.name, self.events = name, events
  def prepare(self, buf, transform):
    self.events.append(('prepare', self.name))
    return buf
  def buffer_from_cl(self, image):
    return image


class BaselineRunner:
  def __init__(self, name):
    self.name = name


class InjectedRuntime:
  def __init__(self, *, fail_policy=False):
    self.events = []
    self.fail_policy = fail_policy
    self.closed = 0
    self.refs = {}
  def create_frame(self, context, frame_count):
    self.events.append(('frame', frame_count))
    return RuntimeFrame('img', self.events)
  def tensor_from_numpy(self, value, *, device='NPY', dtype=None):
    self.events.append(('tensor', device))
    self.refs[id(value)] = value
    return value
  def load_runner(self, path):
    self.events.append(('runner', Path(path).name))
    return BaselineRunner('vision' if 'vision' in Path(path).name else 'policy')
  def prepare_inputs(self, frames, bufs, transforms, input_shapes):
    return {name: np.asarray(bufs[name], dtype=np.uint8).reshape(input_shapes[name]) for name in frames}
  def run_graph(self, runner, inputs):
    marker = float(np.asarray(inputs['img']).reshape(-1)[0]) if runner.name == 'vision' else None
    self.events.append(('baseline', runner.name, marker))
    if runner.name == 'policy' and self.fail_policy:
      raise RuntimeError('baseline policy failure')
    value = np.zeros((1576 if runner.name == 'vision' else 1000,), np.float32)
    if runner.name == 'vision':
      value[VISION_SLICES['hidden_state']] = float(np.asarray(inputs['img']).reshape(-1)[0])
    return value
  def close(self):
    self.closed += 1
    self.events.append(('runtime-close',))


class CandidateDriver:
  runtime_identity = (RUNTIME_SHA,)
  def __init__(self, *, fail_policy=False):
    self.events = []
    self.vision_frames = []
    self.fail_policy = fail_policy
    self.run_count = 0
    self.closed = 0
  def execute(self, graph, inputs):
    self.events.append(graph)
    is_vision = graph in ('vision', 'vision_graph')
    is_policy = graph in ('policy', 'policy_graph')
    if is_policy and self.fail_policy:
      raise RuntimeError('candidate policy failure')
    self.run_count += 1
    output = np.zeros((1, 1576 if is_vision else 1000), np.float32)
    if is_vision:
      frame = float(inputs['img'].reshape(-1)[0])
      self.vision_frames.append(frame)
      output[0, VISION_SLICES['hidden_state']] = frame
    return {'outputs': output}
  def close(self):
    self.closed += 1


def candidate_for(directory, *, fail_policy=False):
  """Use a deterministic test qualification to exercise wiring only, never parity evidence."""
  profile = describe_bundle(directory, 'GPU')
  vision_path = directory / 'candidate_vision.onnx'
  policy_path = directory / 'candidate_policy.onnx'
  vision_path.write_bytes(b'candidate-vision')
  policy_path.write_bytes(b'candidate-policy')
  vision_input = TensorSpec('img', (1, 1), 'uint8')
  policy_input = tuple(TensorSpec(key, shape, 'float32') for key, shape in POLICY_INPUTS.items())
  graphs = (
    GraphSpec('vision_graph', vision_path, hashlib.sha256(vision_path.read_bytes()).hexdigest(),
              (vision_input,), (model_output('vision'),)),
    GraphSpec('policy_graph', policy_path, hashlib.sha256(policy_path.read_bytes()).hexdigest(),
              policy_input, (model_output('policy'),)),
  )
  spec = BackendSpec('DSP', graphs, profile, directory)
  driver = CandidateDriver(fail_policy=fail_policy)
  session = InferenceSession(lambda _spec: driver).open(spec)
  runner = SessionBundleRunner(session, spec, profile, {'vision': 'vision_graph', 'policy': 'policy_graph'}, (RUNTIME_SHA,))
  identity = tuple(row.sha256 for row in profile.artifacts) + runner.artifact_identity
  qualification = BackendQualification('DSP', identity, 'fixture-input-v1', True, True, True, True, True,
                                       100.0, 90.0, 110.0, 110.0)
  return runner, qualification, profile, driver, session


class ModelStateRuntimeTests(unittest.TestCase):
  def make_state(self, root, *, runtime=None, fail_policy=False):
    bundle = root / 'models'
    paths = write_bundle(bundle)
    runtime = runtime or InjectedRuntime(fail_policy=fail_policy)
    state = ModelState(object(), paths, runtime=runtime)
    return state, runtime, bundle

  def run_frame(self, state, frame, desire=0, *, prepare_only=False):
    vector = np.zeros(ModelConstants.DESIRE_LEN, np.float32)
    if desire:
      vector[desire] = 1
    return state.run({'img': np.array([[frame]], np.uint8)}, {'img': np.eye(3, dtype=np.float32)},
                     {'desire_pulse': vector, 'traffic_convention': np.array([1, 0], np.float32)}, prepare_only)

  def test_normal_import_constructor_uses_real_parser_and_one_reexported_state(self):
    self.assertIs(modeld.InputQueues, InputQueues)
    self.assertIs(modeld.ModelState, ModelState)
    with tempfile.TemporaryDirectory() as tmp:
      state, runtime, _ = self.make_state(Path(tmp))
      self.assertIsInstance(state.parser, Parser)
      self.assertEqual(runtime.events[0], ('frame', ModelConstants.MODEL_RUN_FREQ // ModelConstants.MODEL_CONTEXT_FREQ))
      self.assertEqual([row[1] for row in runtime.events if row[0] == 'tensor'], ['NPY'] * len(POLICY_INPUTS))
      self.assertEqual(state._staged_policy_inputs['features_buffer'].shape, POLICY_INPUTS['features_buffer'])
      state.close()
      self.assertEqual(runtime.closed, 1)

  def test_prepare_only_does_not_commit_and_three_frame_desire_pulse_is_transactional(self):
    with tempfile.TemporaryDirectory() as tmp:
      state, _, bundle = self.make_state(Path(tmp))
      candidate, qualification, profile, driver, _ = candidate_for(bundle)
      state.install_candidate_backend(candidate, qualification, profile)
      before = state._snapshot_state()
      desire = np.zeros(ModelConstants.DESIRE_LEN, np.float32)
      desire[3] = 1
      self.assertIsNone(state.run({'img': np.array([[1]], np.uint8)}, {'img': np.eye(3)},
                                 {'desire_pulse': desire, 'traffic_convention': np.array([1, 0], np.float32)}, True))
      np.testing.assert_array_equal(state.prev_desire, before['desire'])
      for frame, pulse in ((1, 3), (2, 3), (3, 0)):
        self.run_frame(state, frame, pulse)
      self.assertEqual(state._bundle.commit_count, 3)
      self.assertEqual(driver.events, ['vision_graph', 'policy_graph'] * 3)
      self.assertEqual(driver.run_count, 6)
      np.testing.assert_array_equal(state.full_input_queues.q['features_buffer'][0, -3:, 0], [1, 2, 3])
      self.assertEqual(state.full_input_queues.q['desire_pulse'][0, -3:, 3].tolist(), [1, 0, 0])
      np.testing.assert_array_equal(state.prev_desire, np.zeros(ModelConstants.DESIRE_LEN, np.float32))
      state.close()

  def test_candidate_policy_failure_replays_both_graphs_then_latches_baseline(self):
    with tempfile.TemporaryDirectory() as tmp:
      state, runtime, bundle = self.make_state(Path(tmp))
      candidate, qualification, profile, driver, _ = candidate_for(bundle, fail_policy=True)
      state.install_candidate_backend(candidate, qualification, profile)
      self.run_frame(state, 7, 2)
      self.assertEqual(driver.events, ['vision_graph', 'policy_graph'])
      self.assertEqual(driver.vision_frames, [7.0])
      self.assertEqual(runtime.events[-2:], [('baseline', 'vision', 7.0), ('baseline', 'policy', None)])
      self.assertEqual(state._bundle.commit_count, 1)
      self.assertEqual(state._bundle.last_backend, 'GPU')
      self.assertIn('candidate policy failure', state._bundle.failure)
      np.testing.assert_array_equal(state.prev_desire[2], 1.)
      self.assertEqual(state._bundle.candidate, None)
      state.close()

  def test_dual_failure_commits_nothing_and_commit_exception_does_not_replay(self):
    with tempfile.TemporaryDirectory() as tmp:
      state, runtime, bundle = self.make_state(Path(tmp), fail_policy=True)
      candidate, qualification, profile, driver, _ = candidate_for(bundle, fail_policy=True)
      state.install_candidate_backend(candidate, qualification, profile)
      before = state._snapshot_state()
      with self.assertRaisesRegex(Exception, 'complete GPU bundle failed'):
        self.run_frame(state, 9, 1)
      self.assertEqual(state._bundle.commit_count, 0)
      np.testing.assert_array_equal(state.prev_desire, before['desire'])
      np.testing.assert_array_equal(state.full_input_queues.q['features_buffer'], before['queues']['features_buffer'])
      state.close()

    with tempfile.TemporaryDirectory() as tmp:
      state, runtime, bundle = self.make_state(Path(tmp))
      candidate, qualification, profile, driver, _ = candidate_for(bundle)
      state.install_candidate_backend(candidate, qualification, profile)
      state._commit_bundle = lambda *_: (_ for _ in ()).throw(RuntimeError('external commit failed'))
      with self.assertRaisesRegex(RuntimeError, 'external commit failed'):
        self.run_frame(state, 5, 1)
      self.assertEqual(driver.events, ['vision_graph', 'policy_graph'])
      self.assertFalse(any(row[:1] == ('baseline',) for row in runtime.events))
      self.assertEqual(state._bundle.commit_count, 0)
      state.close()

  def test_bad_opened_spec_profile_directory_and_runtime_never_execute_candidate(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      state, _, bundle_a = self.make_state(root / 'selected')
      bundle_b = root / 'declared'
      write_bundle(bundle_b)
      candidate_b, qualification_b, profile_b, driver_b, _ = candidate_for(bundle_b)
      with self.assertRaisesRegex(Exception, 'lacks matching numerical'):
        state.install_candidate_backend(candidate_b, qualification_b, profile_b)
      self.assertEqual(driver_b.run_count, 0)
      state.close()

    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      state, _, bundle = self.make_state(root)
      candidate, qualification, profile, driver, session = candidate_for(bundle)
      (bundle / MODEL_FILES[0]).write_bytes(pickle.dumps(['GPU', 'drift']))
      with self.assertRaisesRegex(Exception, 'profile drifted before installation'):
        state.install_candidate_backend(candidate, qualification, profile)
      self.assertEqual(driver.run_count, 0)
      state.close()

    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      bundle = root / 'models'
      write_bundle(bundle)
      runner, qualification, profile, driver, session = candidate_for(bundle)
      unopened = InferenceSession()
      with self.assertRaisesRegex(Exception, 'successful opened descriptor'):
        SessionBundleRunner(unopened, runner.spec, profile, {'vision': 'vision_graph', 'policy': 'policy_graph'},
                            (RUNTIME_SHA,))
      wrong_spec = replace(runner.spec, backend='GPU')
      with self.assertRaisesRegex(Exception, 'opened session descriptor'):
        SessionBundleRunner(session, wrong_spec, profile, {'vision': 'vision_graph', 'policy': 'policy_graph'}, (RUNTIME_SHA,))
      wrong_profile = profile._replace(profile_id='different')
      with self.assertRaises(Exception):
        SessionBundleRunner(session, runner.spec, wrong_profile, {'vision': 'vision_graph', 'policy': 'policy_graph'}, (RUNTIME_SHA,))
      with self.assertRaisesRegex(Exception, 'runtime identity'):
        SessionBundleRunner(session, runner.spec, profile, {'vision': 'vision_graph', 'policy': 'policy_graph'}, ('e' * 64,))
      self.assertEqual(driver.run_count, 0)
      session.close()
      with self.assertRaisesRegex(Exception, 'session unavailable'):
        SessionBundleRunner(session, runner.spec, profile, {'vision': 'vision_graph', 'policy': 'policy_graph'},
                            (RUNTIME_SHA,))

  def test_runtime_and_graph_identity_drift_latches_before_execute(self):
    with tempfile.TemporaryDirectory() as tmp:
      bundle = Path(tmp) / 'models'
      write_bundle(bundle)
      runner, _, _, driver, session = candidate_for(bundle)
      driver.runtime_identity = ('e' * 64,)
      with self.assertRaisesRegex(Exception, 'runtime identity drifted'):
        runner.run_graph('vision', {'img': np.zeros((1, 1), np.uint8)})
      self.assertEqual(driver.run_count, 0)
      session.close()

    with tempfile.TemporaryDirectory() as tmp:
      bundle = Path(tmp) / 'models'
      write_bundle(bundle)
      profile = describe_bundle(bundle, 'GPU')
      vision_path, policy_path = bundle / 'candidate_vision.onnx', bundle / 'candidate_policy.onnx'
      vision_path.write_bytes(b'candidate-vision')
      policy_path.write_bytes(b'candidate-policy')
      graphs = (GraphSpec('vision_graph', vision_path, hashlib.sha256(vision_path.read_bytes()).hexdigest(),
                          (TensorSpec('img', (1, 1), 'uint8'),), (model_output('vision'),)),
                GraphSpec('policy_graph', policy_path, hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                          tuple(TensorSpec(key, shape, 'float32') for key, shape in POLICY_INPUTS.items()),
                          (model_output('policy'),)))
      spec = BackendSpec('DSP', graphs, profile, bundle)
      driver = CandidateDriver()
      session = InferenceSession(lambda _spec: driver).open(spec)
      vision_path.write_bytes(b'drifted graph bytes')
      with self.assertRaisesRegex(Exception, 'SHA256 mismatch'):
        SessionBundleRunner(session, spec, profile, {'vision': 'vision_graph', 'policy': 'policy_graph'}, (RUNTIME_SHA,))
      self.assertEqual(driver.run_count, 0)
      session.close()

  def test_close_is_idempotent_partial_construction_unwinds_and_borrowed_context_stays_open(self):
    with tempfile.TemporaryDirectory() as tmp:
      directory = Path(tmp) / 'models'
      paths = write_bundle(directory)
      events = []
      class OwnedResource:
        def __init__(self, name):
          self.name = name
        def close(self):
          events.append(('release', self.name))
      class PartialRuntime(InjectedRuntime):
        def __init__(self):
          super().__init__()
          self.owned = []
        def create_frame(self, context, frame_count):
          self.owned.append(OwnedResource('frame'))
          return self.owned[-1]
        def tensor_from_numpy(self, value, *, device='NPY', dtype=None):
          if len([row for row in self.owned if row.name == 'tensor']) == 1:
            raise RuntimeError('tensor construction failed')
          self.owned.append(OwnedResource('tensor'))
          return self.owned[-1]
        def close(self):
          events.append(('runtime-close',))
          for resource in reversed(self.owned):
            resource.close()
      runtime = PartialRuntime()
      context = object()
      with self.assertRaisesRegex(RuntimeError, 'tensor construction failed'):
        ModelState(context, paths, runtime=runtime)
      self.assertIsNotNone(context)
      self.assertEqual(events, [('runtime-close',), ('release', 'tensor'), ('release', 'frame')])

    with tempfile.TemporaryDirectory() as tmp:
      state, runtime, _ = self.make_state(Path(tmp))
      state.close()
      state.close()
      self.assertEqual(runtime.closed, 1)
      with self.assertRaisesRegex(RuntimeError, 'closed'):
        self.run_frame(state, 1)

  def test_default_tinygrad_npy_tensor_alias_is_preserved(self):
    with patch.dict(os.environ):
      runtime = TinygradBackend()
      value = np.arange(8, dtype=np.float32)
      tensor = runtime.tensor_from_numpy(value, device='NPY')
      value[3] = 123
      np.testing.assert_array_equal(tensor.numpy(), value)
      runtime.close()
      runtime.close()


if __name__ == '__main__':
  unittest.main()
