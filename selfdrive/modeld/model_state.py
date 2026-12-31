"""Reusable modeld state machine and recurrent input queues.

The module has no camera, OpenCL, QCOM or tinygrad device import at module
import time. Those details are supplied by a small runtime leaf; the default
leaf is selected only when ModelState is constructed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openpilot.selfdrive.experience.compute import TransactionalBundle
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.model_artifacts import MODEL_FILES, bundle_preflight, metadata_contract, ModelArtifactError

if TYPE_CHECKING:
  from openpilot.selfdrive.modeld.runners.tinygrad_backend import ModelRuntime

SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

VISION_PKL_PATH = Path(__file__).parent / 'models/driving_vision_tinygrad.pkl'
POLICY_PKL_PATH = Path(__file__).parent / 'models/driving_policy_tinygrad.pkl'
VISION_METADATA_PATH = Path(__file__).parent / 'models/driving_vision_metadata.pkl'
POLICY_METADATA_PATH = Path(__file__).parent / 'models/driving_policy_metadata.pkl'


class InputQueues:
  """Own the 20Hz→5Hz recurrent feature/desire history."""
  def __init__(self, model_fps, env_fps, n_frames_input):
    assert env_fps % model_fps == 0
    assert env_fps >= model_fps
    self.model_fps = model_fps
    self.env_fps = env_fps
    self.n_frames_input = n_frames_input
    self.dtypes = {}
    self.shapes = {}
    self.take_indices = {}
    self.q = {}

  def update_dtypes_and_shapes(self, input_dtypes, input_shapes) -> None:
    self.dtypes.update(input_dtypes)
    if self.env_fps == self.model_fps:
      self.shapes.update(input_shapes)
    else:
      for key in input_shapes:
        shape = list(input_shapes[key])
        if 'img' in key:
          n_channels = shape[1] // self.n_frames_input
          shape[1] = (self.env_fps // self.model_fps + (self.n_frames_input - 1)) * n_channels
        else:
          shape[1] = (self.env_fps // self.model_fps) * shape[1]
        self.shapes[key] = tuple(shape)
        if 'img' in key:
          self.take_indices[key] = np.linspace(0, shape[1] - n_channels, self.n_frames_input, dtype=int)
        elif 'pulse' not in key:
          self.take_indices[key] = np.arange(-1, -shape[1], -self.env_fps // self.model_fps)[::-1]

  def reset(self) -> None:
    self.q = {key: np.zeros(self.shapes[key], dtype=self.dtypes[key]) for key in self.dtypes}

  def enqueue(self, inputs: dict[str, np.ndarray]) -> None:
    for key, value in inputs.items():
      if value.dtype != self.dtypes[key]:
        raise ValueError(f'supplied input <{key}({value.dtype})> has wrong dtype, expected {self.dtypes[key]}')
      input_shape = list(self.shapes[key])
      input_shape[1] = -1
      single_input = value.reshape(tuple(input_shape))
      size = single_input.shape[1]
      self.q[key][:, :-size] = self.q[key][:, size:]
      self.q[key][:, -size:] = single_input

  def get(self, *names) -> dict[str, np.ndarray]:
    if self.env_fps == self.model_fps:
      return {key: self.q[key] for key in names}
    out = {}
    for key in names:
      shape = self.shapes[key]
      if 'img' in key:
        n_channels = shape[1] // (self.env_fps // self.model_fps + (self.n_frames_input - 1))
        out[key] = np.concatenate([self.q[key][:, s:s + n_channels] for s in self.take_indices[key]], axis=1)
      elif 'pulse' in key:
        out[key] = self.q[key].reshape((shape[0], shape[1] * self.model_fps // self.env_fps,
                                        self.env_fps // self.model_fps, -1)).max(axis=2)
      else:
        out[key] = self.q[key][:, self.take_indices[key]]
    return out


class ModelState:
  """Complete vision+policy state with one atomic recurrent commit."""
  def __init__(self, context, model_paths=None, *, runtime: ModelRuntime | None = None):
    enabled, required = (os.getenv(key, '0') for key in ('Q8B_ENABLE_DSP', 'Q8B_DSP_REQUIRED'))
    if enabled not in ('0', '1') or required not in ('0', '1') or (required == '1' and enabled != '1'):
      raise RuntimeError('invalid Q8B_ENABLE_DSP/Q8B_DSP_REQUIRED; refusing implicit fallback')
    self._dsp_required = enabled == '1'
    if runtime is None and self._dsp_required:
      from openpilot.selfdrive.modeld.runners.tinygrad_backend import PcDspFrames
      runtime = PcDspFrames()
    if runtime is None:
      from openpilot.selfdrive.modeld.runners.tinygrad_backend import TinygradBackend
      runtime = TinygradBackend()
    self._runtime = runtime
    self._closed = False
    self._bundle = None
    self._candidate_runner = None
    self._backend_attempted = False
    self.frames = {}
    self.policy_inputs = {}
    self.vision_inputs = {}
    self.vision_run = self.policy_run = None
    try:
      if model_paths is None:
        from openpilot.selfdrive.modeld.modeld import get_model_paths
        model_paths = get_model_paths()
      self._initialize(context, model_paths)
    except BaseException as exc:
      try:
        self.close()
      except Exception as cleanup:
        exc.add_note('model construction cleanup: ' + str(cleanup))
      raise

  def _initialize(self, context, model_paths):
    runtime = self._runtime
    vision_path, policy_path, vision_metadata_path, policy_metadata_path = model_paths
    self._model_directory = Path(vision_path).parent
    self._model_paths = tuple(Path(path) for path in (vision_path, policy_path, vision_metadata_path, policy_metadata_path))
    if self._model_paths != tuple(self._model_directory / name for name in MODEL_FILES):
      raise ModelArtifactError('model loader requires one ordered four-artifact bundle')
    expected_device = 'AMD' if 'USBGPU' in os.environ else ('QCOM' if os.path.isfile('/TICI') else 'GPU')
    preflight = bundle_preflight(self._model_directory, expected_device)
    if preflight.profile is None:
      raise ModelArtifactError('model loader preflight: ' + '; '.join(preflight.reasons))
    self._model_profile = preflight.profile
    vision_metadata = metadata_contract(Path(vision_metadata_path))
    policy_metadata = metadata_contract(Path(policy_metadata_path))
    if vision_metadata is None or policy_metadata is None:
      raise ModelArtifactError('model metadata failed the shared structure contract')
    self.vision_input_shapes, vision_output_shapes, self.vision_output_slices = vision_metadata
    self.vision_input_names = list(self.vision_input_shapes)
    vision_output_size = vision_output_shapes['outputs'][1]
    self.policy_input_shapes, policy_output_shapes, self.policy_output_slices = policy_metadata
    policy_output_size = policy_output_shapes['outputs'][1]

    for name in self.vision_input_names:
      self.frames[name] = runtime.create_frame(context, ModelConstants.MODEL_RUN_FREQ // ModelConstants.MODEL_CONTEXT_FREQ)
    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.numpy_inputs = {key: np.zeros(self.policy_input_shapes[key], dtype=np.float32)
                         for key in self.policy_input_shapes}
    self.full_input_queues = InputQueues(ModelConstants.MODEL_CONTEXT_FREQ, ModelConstants.MODEL_RUN_FREQ,
                                         ModelConstants.N_FRAMES)
    for key in ('desire_pulse', 'features_buffer'):
      self.full_input_queues.update_dtypes_and_shapes({key: self.numpy_inputs[key].dtype},
                                                       {key: self.numpy_inputs[key].shape})
    self.full_input_queues.reset()
    self.vision_inputs = {}
    self.vision_output = np.zeros(vision_output_size, dtype=np.float32)
    self._staging_queues = InputQueues(ModelConstants.MODEL_CONTEXT_FREQ, ModelConstants.MODEL_RUN_FREQ,
                                       ModelConstants.N_FRAMES)
    for key in ('desire_pulse', 'features_buffer'):
      self._staging_queues.update_dtypes_and_shapes({key: self.numpy_inputs[key].dtype},
                                                     {key: self.numpy_inputs[key].shape})
    self._staging_queues.reset()
    self._staged_policy_inputs = {key: value.copy() for key, value in self.numpy_inputs.items()}
    if not self._dsp_required:
      for key, value in self._staged_policy_inputs.items():
        self.policy_inputs[key] = runtime.tensor_from_numpy(value, device='NPY')
    self.policy_output = np.zeros(policy_output_size, dtype=np.float32)
    # Metadata defines names/shapes; the existing runtime defines input precision.
    # Candidate declarations must never define their own acceptance contract.
    self._backend_io_contract = {
      'vision': ({name: (shape, ('uint8',)) for name, shape in self.vision_input_shapes.items()},
                 {name: (shape, ('float16', 'float32')) for name, shape in vision_output_shapes.items()}),
      'policy': ({name: (shape, ('float16', 'float32')) for name, shape in self.policy_input_shapes.items()},
                 {name: (shape, ('float16', 'float32')) for name, shape in policy_output_shapes.items()}),
    }
    self.parser = Parser()
    if not self._dsp_required:
      self.vision_run = runtime.load_runner(Path(vision_path))
      self.policy_run = runtime.load_runner(Path(policy_path))

  def slice_outputs(self, model_outputs: np.ndarray, output_slices: dict[str, slice]) -> dict[str, np.ndarray]:
    return {key: model_outputs[np.newaxis, value] for key, value in output_slices.items()}

  def install_candidate_backend(self, runner, qualification, profile, *, binding=()):
    """Explicit, once-only candidate seam; main never calls this by default."""
    from openpilot.selfdrive.experience.compute import select_backend
    from openpilot.selfdrive.modeld.model_artifacts import validate_profile
    if self._backend_attempted or self._closed or self._bundle is not None:
      raise RuntimeError('backend installation is once, before the first frame')
    self._backend_attempted = True
    try:
      descriptor = runner.validate_binding()
      runner.validate_model_contract(self._backend_io_contract)
      identity = tuple(row.sha256 for row in profile.artifacts) + tuple(runner.artifact_identity) + tuple(binding)
      valid = (runner.source_profile == profile
               and descriptor.spec == runner.spec and descriptor.spec.backend == 'DSP'
               and descriptor.spec.profile == profile
               and descriptor.spec.profile_directory is not None
               and Path(descriptor.spec.profile_directory).resolve() == self._model_directory.resolve()
               and select_backend('DSP', qualification, identity) == 'DSP'
               and self._model_paths == tuple(self._model_directory / row.filename for row in profile.artifacts)
               and validate_profile(self._model_directory, profile))
    except Exception as exc:
      try:
        runner.close()
      except Exception as cleanup:
        exc.add_note('rejected backend cleanup: ' + str(cleanup))
      raise
    if not valid:
      error = RuntimeError('DSP bundle lacks matching numerical/sequence/total-cost qualification')
      try:
        runner.close()
      except Exception as cleanup:
        error.add_note('rejected backend cleanup: ' + str(cleanup))
      raise error
    self._candidate_runner = runner

  @staticmethod
  def _validate_bundle(result, state):
    for name, value in {**result, **state['queues'], **state['policy_inputs'],
                        'desire': state['desire'], 'vision_raw': state['vision_raw'],
                        'policy_raw': state['policy_raw']}.items():
      if not isinstance(value, np.ndarray) or not np.isfinite(value).all():
        raise ValueError('nonfinite or invalid complete-bundle field: ' + name)

  def _snapshot_state(self):
    return {'queues': {key: value.copy() for key, value in self.full_input_queues.q.items()},
            'desire': self.prev_desire.copy()}

  @staticmethod
  def _clone_state(state):
    return {'queues': {key: value.copy() for key, value in state['queues'].items()},
            'desire': state['desire'].copy()}

  def _execute_bundle(self, frame, state, runner=None):
    vision_inputs, inputs = frame
    desire = inputs['desire_pulse'].copy()
    if desire.shape != self.prev_desire.shape or desire.dtype != self.prev_desire.dtype:
      raise ValueError('desire input shape/dtype mismatch')
    if not np.isfinite(desire).all():
      raise ValueError('nonfinite desire input')
    desire[0] = 0
    new_desire = np.where(desire - state['desire'] > .99, desire, 0)
    if runner is None:
      raw_vision = self._runtime.run_graph(self.vision_run, vision_inputs)
    else:
      raw_vision = runner.run_graph('vision', dict(vision_inputs))
    raw_vision = self._checked_output(raw_vision, self.vision_output.size, 'vision')
    vision = self.parser.parse_vision_outputs(self.slice_outputs(raw_vision.copy(), self.vision_output_slices))
    for name, value in vision.items():
      if not isinstance(value, np.ndarray) or not np.isfinite(value).all():
        raise ValueError('vision postprocess nonfinite: ' + name)
    queue = self._staging_queues
    for key, value in state['queues'].items():
      queue.q[key][:] = value
    queue.enqueue({'features_buffer': vision['hidden_state'], 'desire_pulse': new_desire})
    staged = self._staged_policy_inputs
    for key, value in queue.get('desire_pulse', 'features_buffer').items():
      staged[key][:] = value
    traffic = inputs['traffic_convention']
    if traffic.shape not in (staged['traffic_convention'].shape, staged['traffic_convention'].shape[1:]):
      raise ValueError('traffic convention shape mismatch')
    if traffic.dtype != staged['traffic_convention'].dtype or not np.isfinite(traffic).all():
      raise ValueError('traffic convention dtype/nonfinite mismatch')
    staged['traffic_convention'][:] = traffic
    if runner is None:
      raw_policy = self._runtime.run_graph(self.policy_run, self.policy_inputs)
    else:
      raw_policy = runner.run_graph('policy', {key: value.copy() for key, value in staged.items()})
    raw_policy = self._checked_output(raw_policy, self.policy_output.size, 'policy')
    policy = self.parser.parse_policy_outputs(self.slice_outputs(raw_policy.copy(), self.policy_output_slices))
    result = {**vision, **policy}
    if SEND_RAW_PRED:
      result['raw_pred'] = np.concatenate([raw_vision, raw_policy])
    new_state = {'queues': {key: value.copy() for key, value in queue.q.items()}, 'desire': desire,
                 'policy_inputs': {key: value.copy() for key, value in staged.items()},
                 'vision_raw': raw_vision, 'policy_raw': raw_policy}
    return result, new_state

  @staticmethod
  def _checked_output(value, size, name):
    if (not isinstance(value, np.ndarray) or value.shape != (size,) or value.dtype != np.dtype('float32')
        or value.nbytes != size * 4 or not value.flags.c_contiguous or not np.isfinite(value).all()):
      raise ValueError(name + ' output violates flat float32/size/finite contract')
    return value.copy()

  def _commit_bundle(self, state, result):
    for key, value in state['queues'].items():
      self.full_input_queues.q[key][:] = value
    for key, value in state['policy_inputs'].items():
      self.numpy_inputs[key][:] = value
    self.prev_desire[:] = state['desire']
    self.vision_output = state['vision_raw']
    self.policy_output = state['policy_raw']

  def _gpu_bundle(self, frame, state):
    return self._execute_bundle(frame, state)

  def _accelerated_bundle(self, frame, state):
    return self._execute_bundle(frame, state, self._candidate_runner)

  def _run_transaction(self, inputs):
    if self._closed:
      raise RuntimeError('model is closed')
    self._backend_attempted = True
    if self._bundle is None:
      candidate = self._accelerated_bundle if self._candidate_runner is not None else None
      self._bundle = TransactionalBundle(self._gpu_bundle, self._clone_state, self._validate_bundle, candidate,
                                         candidate_close=self._close_candidate,
                                         candidate_fallback=not self._dsp_required)
    return self._bundle.run((self.vision_inputs, inputs), self._snapshot_state(), self._commit_bundle)

  def _close_candidate(self):
    if self._candidate_runner is not None:
      runner, self._candidate_runner = self._candidate_runner, None
      runner.close()

  def close(self):
    if self._closed:
      return
    self._closed = True
    error = None
    try:
      if self._bundle is not None:
        self._bundle.close()
      self._close_candidate()
    except Exception as exc:
      error = exc
    self.vision_inputs = {}
    self.frames.clear()
    self.policy_inputs.clear()
    self.vision_run = self.policy_run = None
    try:
      self._runtime.close()
    except Exception as exc:
      if error is None:
        error = exc
    if error is not None:
      raise error

  def run(self, bufs, transforms, inputs: dict[str, np.ndarray], prepare_only: bool):
    if self._closed:
      raise RuntimeError('model is closed')
    self._backend_attempted = True
    self.vision_inputs = self._runtime.prepare_inputs(self.frames, bufs, transforms, self.vision_input_shapes)
    if prepare_only:
      return None
    return self._run_transaction(inputs)
