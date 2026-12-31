"""Bridge a complete static inference session to modeld's two-graph interface.

Conversions and GPU->host copies are explicit and timed. No backend is selected
here; caller must bind source profile + contexts + runtime to qualification.
"""
import time
from types import MappingProxyType
import numpy as np
from openpilot.selfdrive.experience.compute import BackendError
from openpilot.selfdrive.modeld.model_artifacts import ModelBundleSpec


class SessionBundleRunner:
  def __init__(self, session, spec, source_profile, graph_names, runtime_identity=()):
    descriptor = getattr(session, 'opened_descriptor', None)
    if descriptor is None:
      raise BackendError('session has no successful opened descriptor')
    session.require_healthy()
    opened_spec = descriptor.spec
    if spec != opened_spec:
      raise BackendError('bridge spec differs from the opened session descriptor')
    if (len(opened_spec.graphs) != 2 or set(graph_names) != {'vision', 'policy'}
        or len(set(graph_names.values())) != 2
        or set(graph_names.values()) != {graph.name for graph in opened_spec.graphs}):
      session.close()
      raise BackendError('complete vision/policy graph mapping required')
    if not isinstance(source_profile, ModelBundleSpec) or opened_spec.profile != source_profile:
      raise BackendError('session must bind the same immutable source bundle profile')
    runtime_identity = tuple(runtime_identity)
    opened_runtime_identity = tuple(descriptor.runtime_identity)
    if runtime_identity and runtime_identity != opened_runtime_identity:
      raise BackendError('runtime identity differs from the opened session descriptor')
    if opened_spec.backend == 'DSP' and not opened_runtime_identity:
      raise BackendError('DSP session runtime identity must match qualification binding')
    if any(type(digest) is not str or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest) for digest in opened_runtime_identity):
      raise BackendError('runtime identity must contain exact SHA256 digests')
    for graph in opened_spec.graphs:
      graph.verify_artifact()
    if opened_spec.profile is not None:
      from openpilot.selfdrive.modeld.model_artifacts import validate_profile
      if opened_spec.profile_directory is None or not validate_profile(opened_spec.profile_directory, opened_spec.profile):
        raise BackendError('opened model bundle profile failed bridge validation')
    self.session = session
    self._descriptor = descriptor
    self._graph_names = MappingProxyType(dict(graph_names))
    self.last_timings = {}
    self._closed = False

  @property
  def spec(self):
    return self._descriptor.spec

  @property
  def source_profile(self):
    return self._descriptor.spec.profile

  @property
  def graph_names(self):
    return self._graph_names

  @property
  def artifact_identity(self):
    return tuple(graph.sha256 for graph in self.spec.graphs) + self._descriptor.runtime_identity

  def require_binding(self):
    if self._closed or self.session.opened_descriptor is not self._descriptor:
      raise BackendError('bundle runner lost its opened session binding')
    self.session.require_healthy()
    return self._descriptor

  def validate_binding(self):
    descriptor = self.require_binding()
    for graph in descriptor.spec.graphs:
      graph.verify_artifact()
    if descriptor.spec.profile is not None:
      from openpilot.selfdrive.modeld.model_artifacts import validate_profile
      if descriptor.spec.profile_directory is None or not validate_profile(descriptor.spec.profile_directory, descriptor.spec.profile):
        raise BackendError('opened model bundle profile drifted before installation')
    return descriptor

  def validate_model_contract(self, contracts):
    """Check both roles against the baseline model before any session execution."""
    self.require_binding()
    for role in ('vision', 'policy'):
      graph = next(row for row in self.spec.graphs if row.name == self.graph_names[role])
      expected_inputs, expected_outputs = contracts[role]
      for tensors, expected in ((graph.inputs, expected_inputs), (graph.outputs, expected_outputs)):
        if len(tensors) != len(expected) or {row.name for row in tensors} != set(expected):
          raise BackendError(role + ' complete IO names differ from baseline metadata')
        for row in tensors:
          shape, allowed_types = expected[row.name]
          if row.shape != tuple(shape) or row.dtype not in allowed_types:
            raise BackendError(role + ' IO shape/type differs from baseline: ' + row.name)

  def run_graph(self, name, inputs):
    self.require_binding()
    start = time.perf_counter_ns()
    graph_name = self.graph_names[name]
    graph = next(row for row in self.spec.graphs if row.name == graph_name)
    if set(inputs) != {row.name for row in graph.inputs}:
      raise BackendError('modeld input names differ from full graph contract')
    feed = {}
    for row in graph.inputs:
      value = inputs[row.name]
      # A tinygrad tensor's numpy() performs a device->host copy. This is counted
      # in preprocess_ns and can make split DSP slower than the GPU path.
      if not isinstance(value, np.ndarray):
        value = value.numpy()
      if value.shape != row.shape or not np.isfinite(value).all():
        raise BackendError('modeld bridge shape/nonfinite mismatch: ' + row.name)
      target = np.dtype(row.dtype)
      if value.dtype != target:
        if not (value.dtype == np.float32 and target == np.dtype('float16')):
          raise BackendError('unapproved bridge precision conversion: ' + row.name)
        if np.any(np.abs(value) > np.finfo(np.float16).max):
          raise BackendError('float32->float16 overflow in modeld bridge')
      feed[row.name] = np.array(value, dtype=target, order='C', copy=True)
      row.validate(feed[row.name])
    preprocess_ns = time.perf_counter_ns() - start
    result = self.session.run(feed, stamp=None, graph=graph_name)
    post_start = time.perf_counter_ns()
    if len(graph.outputs) != 1 or graph.outputs[0].name != 'outputs':
      raise BackendError('modeld expects one explicitly named flat outputs tensor')
    output = result.outputs['outputs']
    if len(output.shape) != 2 or output.shape[0] != 1:
      raise BackendError('modeld output rank mismatch')
    converted = output.astype(np.float32, copy=True).reshape(-1)
    if not np.isfinite(converted).all():
      raise BackendError('modeld output conversion is nonfinite')
    self.last_timings[name] = {'preprocess_ns': preprocess_ns, 'session_ns': result.total_ns,
                               'execute_ns': result.execute_ns, 'native_execute_ns': result.native_execute_ns,
                               'input_copy_ns': result.input_copy_ns, 'output_copy_ns': result.output_copy_ns,
                               'postprocess_ns': time.perf_counter_ns() - post_start,
                               'total_ns': time.perf_counter_ns() - start}
    return converted

  def close(self):
    if not self._closed:
      self._closed = True
      self.session.close()
