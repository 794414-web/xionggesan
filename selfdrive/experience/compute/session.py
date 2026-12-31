"""One-open lifetime, strict IO, immutable results and permanent failure isolation."""
import threading
import time
from dataclasses import dataclass
from types import MappingProxyType

from .contracts import BackendError, BackendSpec, InferenceResult, validate_arrays


@dataclass(frozen=True)
class OpenedSessionDescriptor:
  """Immutable execution identity captured only after a session opens."""
  spec: BackendSpec
  runtime_identity: tuple[str, ...]


class InferenceSession:
  """A session is opened at most once. close never makes it eligible to reopen.

  CPU/GPU use explicit ORT providers. DSP requires a separately reviewed adapter
  factory; there is no implicit SDK loading, environment switch or device reset.
  Factories are a seam for real native drivers and deterministic fault testing;
  injected results alone are never numerical qualification evidence.
  """
  def __init__(self, driver_factory=None):
    self._factory = driver_factory
    self._driver = None
    self._spec = None
    self._attempted = False
    self._closed = False
    self._failure = None
    self._lock = threading.RLock()
    self.load_ns = 0
    self.failure_raw = {}
    self.runtime_identity = ()
    self._opened_descriptor = None
    self.context_count = 0
    self.run_count = 0

  @property
  def failure(self):
    return self._failure

  @property
  def opened_descriptor(self):
    return self._opened_descriptor

  @property
  def healthy(self):
    with self._lock:
      return (not self._closed and self._failure is None and self._driver is not None
              and self._opened_descriptor is not None)

  def require_healthy(self):
    with self._lock:
      try:
        self._healthy()
      except Exception as exc:
        if self._failure is None:
          self._failure = str(exc)
          self._close_driver()
        raise BackendError('session unavailable: ' + str(exc)) from exc
      return self

  def open(self, spec):
    with self._lock:
      if self._attempted or self._closed:
        raise BackendError('session already attempted or closed; no reinitialization')
      self._attempted = True
      self._spec = spec
      start = time.perf_counter_ns()
      try:
        if spec.profile is not None:
          from openpilot.selfdrive.modeld.model_artifacts import validate_profile
          if spec.profile_directory is None or not validate_profile(spec.profile_directory, spec.profile):
            raise BackendError('immutable model bundle profile rejected')
        for graph in spec.graphs:
          graph.verify_artifact()
        if self._factory is None:
          if spec.backend == 'DSP':
            raise BackendError('DSP unavailable without an explicit reviewed driver')
          from .ort_backend import OrtDriver
          self._driver = OrtDriver(spec)
        else:
          self._driver = self._factory(spec)
        if self._driver is None:
          raise BackendError('backend factory returned no session')
        self.runtime_identity = tuple(getattr(self._driver, 'runtime_identity', ()))
        self.context_count = len(spec.graphs)
        self._opened_descriptor = OpenedSessionDescriptor(spec, self.runtime_identity)
      except Exception as exc:
        self._failure = str(exc)
        self._close_driver()
        raise BackendError('session open failed without retry: ' + str(exc)) from exc
      finally:
        self.load_ns = time.perf_counter_ns() - start
      return self

  def _healthy(self):
    if self._closed or self._failure is not None or self._driver is None or self._opened_descriptor is None:
      raise BackendError('session unavailable: ' + str(self._failure or 'closed/not opened'))
    descriptor = self._opened_descriptor
    if tuple(getattr(self._driver, 'runtime_identity', ())) != descriptor.runtime_identity:
      raise BackendError('runtime identity drifted from the opened session descriptor')

  def run(self, inputs, stamp, graph=None):
    with self._lock:
      self.require_healthy()
      opened_spec = self._opened_descriptor.spec
      start = time.perf_counter_ns()
      try:
        name = graph or (opened_spec.graphs[0].name if len(opened_spec.graphs) == 1 else None)
        spec = next((row for row in opened_spec.graphs if row.name == name), None)
        if spec is None:
          raise BackendError('an exact graph name is required')
        validate_arrays(spec.inputs, inputs)
        # The backend owns private immutable-input snapshots; a failed candidate cannot
        # mutate the caller's frame used by fallback. Drivers may stage/pack internally.
        copy_start = time.perf_counter_ns()
        owned_inputs = {key: value.copy(order='C') for key, value in inputs.items()}
        for value in owned_inputs.values():
          value.flags.writeable = False
        input_copy_ns = time.perf_counter_ns() - copy_start
        execute_start = time.perf_counter_ns()
        output = self._driver.execute(name, owned_inputs)
        execute_ns = time.perf_counter_ns() - execute_start
        validate_arrays(spec.outputs, output)
        output_start = time.perf_counter_ns()
        owned_output = {key: value.copy(order='C') for key, value in output.items()}
        for value in owned_output.values():
          value.flags.writeable = False
        output_copy_ns = time.perf_counter_ns() - output_start
        self.run_count += 1
        return InferenceResult(MappingProxyType(owned_output), opened_spec.backend, name, stamp,
                               self.load_ns, input_copy_ns, execute_ns, output_copy_ns,
                               time.perf_counter_ns() - start, getattr(self._driver, 'last_native_ns', None))
      except Exception as exc:
        self._failure = str(exc)
        self._close_driver()
        raise BackendError('inference failed without retry: ' + str(exc)) from exc

  def _close_driver(self):
    driver, self._driver = self._driver, None
    self.context_count = 0
    if driver is not None:
      # Native rejection may still have written partial output. Retain exact bytes
      # before releasing contexts so fallback cannot erase the diagnostic evidence.
      self.failure_raw = dict(getattr(driver, 'failure_raw', {}))
      try:
        driver.close()
      except Exception as exc:
        self._failure = (self._failure + '; ' if self._failure else '') + 'cleanup: ' + str(exc)
        return exc
    return None

  def close(self):
    with self._lock:
      if self._closed:
        return
      self._closed = True
      error = self._close_driver()
      if error is not None:
        raise BackendError(self._failure) from error

  def __enter__(self):
    return self

  def __exit__(self, kind, value, traceback):
    try:
      self.close()
    except BackendError:
      if kind is None:
        raise
    return False
