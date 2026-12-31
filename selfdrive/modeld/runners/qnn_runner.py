"""Persistent, fail-latched native QNN driver. No SDK/device access at import.

Uses the reviewed q8b_qnn ABI (name retained for binary compatibility). This is
an isolated adapter, not permission to load previously failed policy contexts.
No reset, retry, shell, service, chmod, firmware or implicit environment changes.
"""
import ctypes as C
from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np

from openpilot.selfdrive.experience.compute.contracts import BackendError, file_sha256, validate_arrays

_CODES = {'uint8': 0x0108, 'float16': 0x0216, 'float32': 0x0232}
_creation_lock = threading.Lock()
_creation_used = False


class NativeSpec(C.Structure):
  _fields_ = [('name', C.c_char_p), ('dtype', C.c_uint32), ('rank', C.c_uint32), ('dims', C.c_uint32 * 8)]


class NativeBuffer(C.Structure):
  _fields_ = [('spec', NativeSpec), ('data', C.c_void_p), ('bytes', C.c_uint64)]


@dataclass(frozen=True)
class QnnOptions:
  library: Path
  library_sha256: str
  sdk_dir: Path
  sdk_hashes: tuple[tuple[str, str], ...]


class NativeRuntime:
  def __init__(self, options):
    global _creation_used
    self.handle = None
    self.lib = None
    with _creation_lock:
      if _creation_used:
        raise BackendError('QNN already attempted in this process; remain on GPU')
      _creation_used = True
    if C.sizeof(NativeSpec) != 48 or C.sizeof(NativeBuffer) != 64:
      raise BackendError('reviewed 64-bit QNN ABI layout mismatch')
    if file_sha256(options.library) != options.library_sha256:
      raise BackendError('native QNN library SHA mismatch')
    names = {name for name, _ in options.sdk_hashes}
    if not {'libQnnHtp.so', 'libQnnSystem.so', 'libQnnHtpV68Stub.so'} <= names:
      raise BackendError('complete v68 runtime library identities required')
    for name, digest in options.sdk_hashes:
      if Path(name).name != name or file_sha256(Path(options.sdk_dir) / name) != digest:
        raise BackendError('SDK library identity mismatch: ' + name)
    lib = self.lib = C.CDLL(str(Path(options.library).resolve()))
    errp = C.POINTER(C.c_char)
    lib.q8b_qnn_abi_version.argtypes = []
    lib.q8b_qnn_abi_version.restype = C.c_uint32
    if lib.q8b_qnn_abi_version() != 1:
      raise BackendError('QNN ABI version mismatch')
    lib.q8b_qnn_runtime_create.argtypes = [C.c_char_p, errp, C.c_uint32]
    lib.q8b_qnn_runtime_create.restype = C.c_void_p
    lib.q8b_qnn_graph_load.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.POINTER(NativeSpec), C.c_uint32,
                                      C.POINTER(NativeSpec), C.c_uint32, errp, C.c_uint32]
    lib.q8b_qnn_graph_load.restype = C.c_void_p
    lib.q8b_qnn_execute.argtypes = [C.c_void_p, C.POINTER(NativeBuffer), C.c_uint32, C.POINTER(NativeBuffer),
                                   C.c_uint32, C.POINTER(C.c_uint64), errp, C.c_uint32]
    lib.q8b_qnn_execute.restype = C.c_int
    for name in ('q8b_qnn_graph_free', 'q8b_qnn_runtime_free'):
      getattr(lib, name).argtypes = [C.c_void_p, errp, C.c_uint32]
      getattr(lib, name).restype = C.c_int
    error = C.create_string_buffer(2048)
    self.handle = lib.q8b_qnn_runtime_create(str(Path(options.sdk_dir).resolve()).encode(), error, len(error))
    if not self.handle:
      raise BackendError(error.value.decode(errors='replace'))

  @staticmethod
  def _spec(row):
    return NativeSpec(row.name.encode(), _CODES[row.dtype], len(row.shape), (C.c_uint32 * 8)(*row.shape))

  def load(self, graph):
    inputs = (NativeSpec * len(graph.inputs))(*(self._spec(row) for row in graph.inputs))
    outputs = (NativeSpec * len(graph.outputs))(*(self._spec(row) for row in graph.outputs))
    error = C.create_string_buffer(2048)
    handle = self.lib.q8b_qnn_graph_load(self.handle, str(graph.artifact.resolve()).encode(), graph.name.encode(),
                                         inputs, len(inputs), outputs, len(outputs), error, len(error))
    if not handle:
      raise BackendError(error.value.decode(errors='replace'))
    return handle

  def execute(self, handle, graph, inputs, outputs):
    def buffers(rows, values):
      return (NativeBuffer * len(rows))(*(NativeBuffer(self._spec(row), values[row.name].ctypes.data, values[row.name].nbytes)
                                           for row in rows))
    ins, outs = buffers(graph.inputs, inputs), buffers(graph.outputs, outputs)
    error, elapsed = C.create_string_buffer(2048), C.c_uint64()
    rc = self.lib.q8b_qnn_execute(handle, ins, len(ins), outs, len(outs), C.byref(elapsed), error, len(error))
    if rc:
      raise BackendError(error.value.decode(errors='replace'))
    return elapsed.value

  def free_graph(self, handle):
    error = C.create_string_buffer(2048)
    if self.lib.q8b_qnn_graph_free(handle, error, len(error)):
      raise BackendError(error.value.decode(errors='replace'))

  def close(self):
    if self.handle is not None:
      handle, self.handle = self.handle, None
      error = C.create_string_buffer(2048)
      if self.lib.q8b_qnn_runtime_free(handle, error, len(error)):
        raise BackendError(error.value.decode(errors='replace'))


class QnnDriver:
  """One runtime, many reusable contexts and guarded output buffers.

  runtime_factory permits ABI/lifetime fault tests; those tests are not evidence
  of actual DSP execution. Failure raw stays in failure_raw as exact bytes even
  if native execute rejects it. Caller may persist it in its own new evidence dir.
  """
  def __init__(self, spec, options=None, runtime_factory=None):
    self._runtime = None
    self._graphs = {}
    self._buffers = {}
    self._lock = threading.RLock()
    self._failure = None
    self.failure_raw = {}
    self.runtime_identity = ()
    self.last_native_ns = None
    if spec.backend != 'DSP':
      raise BackendError('QNN driver requires explicit DSP spec')
    try:
      self._runtime = runtime_factory() if runtime_factory is not None else NativeRuntime(options)
      self.runtime_identity = (tuple(getattr(self._runtime, 'runtime_identity', ())) if runtime_factory is not None else
                               (options.library_sha256,) + tuple(digest for _, digest in sorted(options.sdk_hashes)))
      for graph in spec.graphs:
        graph.verify_artifact()
        handle = self._runtime.load(graph)
        self._graphs[graph.name] = (graph, handle)
        rows = {}
        for row in graph.outputs:
          # Canary is outside the exact client length; no speculative ABI padding.
          storage = np.empty(row.nbytes + 128, dtype=np.uint8)
          view = storage[64:64 + row.nbytes].view(row.dtype).reshape(row.shape)
          rows[row.name] = (storage, view)
        self._buffers[graph.name] = rows
    except Exception as exc:
      self._failure = str(exc)
      self._close_after_failure()
      raise BackendError('QNN load failed without retry: ' + self._failure) from exc

  def execute(self, name, inputs):
    with self._lock:
      if self._failure is not None or self._runtime is None:
        raise BackendError('QNN unavailable without retry: ' + str(self._failure))
      try:
        graph, handle = self._graphs[name]
        validate_arrays(graph.inputs, inputs)
        output = {}
        for key, (storage, view) in self._buffers[name].items():
          storage[:64] = 0xa5
          storage[-64:] = 0x5a
          # Keep NaN sentinel for every floating output; never zero to hide failure.
          storage[64:-64] = 0xff
          output[key] = view
        start = time.perf_counter_ns()
        try:
          self.last_native_ns = self._runtime.execute(handle, graph, inputs, output)
        finally:
          self.last_host_ns = time.perf_counter_ns() - start
          self.failure_raw = {key: value.tobytes() for key, value in output.items()}
          for storage, _ in self._buffers[name].values():
            if not (np.all(storage[:64] == 0xa5) and np.all(storage[-64:] == 0x5a)):
              raise BackendError('QNN client-buffer boundary canary changed')
        validate_arrays(graph.outputs, output)
        self.failure_raw = {}
        return output
      except Exception as exc:
        self._failure = str(exc)
        self._close_after_failure()
        raise BackendError('QNN execution failed without retry: ' + self._failure) from exc

  def _close_after_failure(self):
    try:
      self.close()
    except BackendError:
      # close appends its cleanup details to _failure; preserve the execution
      # exception as the cause and keep the captured bytes on either path.
      pass

  def close(self):
    with self._lock:
      errors = []
      runtime, self._runtime = self._runtime, None
      if runtime is None:
        return
      for _, handle in reversed(tuple(self._graphs.values())):
        try:
          runtime.free_graph(handle)
        except Exception as exc:
          errors.append(str(exc))
      self._graphs.clear()
      self._buffers.clear()
      try:
        runtime.close()
      except Exception as exc:
        errors.append(str(exc))
      if errors:
        self._failure = (self._failure + '; ' if self._failure else '') + '; '.join(errors)
        raise BackendError('QNN cleanup: ' + self._failure)
