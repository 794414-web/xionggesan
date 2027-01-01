"""Qualified DSP backend executed in a dedicated standalone HTP worker process."""
import json, os, selectors, socket, struct, subprocess, sys, time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from openpilot.selfdrive.experience.compute import BackendError, BackendSpec, select_backend
from openpilot.selfdrive.modeld import dsp_candidate as dc
from openpilot.selfdrive.modeld.model_artifacts import validate_profile

VISION_BYTES = 12 * 128 * 256
POLICY_BYTES = 25 * 8 * 2 + 1 * 2 * 2 + 25 * 512 * 2
VISION_OUT = 1576 * 4
POLICY_OUT = 1000 * 4


def _startup_remaining(deadline):
  remaining = deadline - time.monotonic()
  if remaining <= 0:
    raise TimeoutError('HTP worker startup timed out')
  return remaining


def _wait_ready(proc, deadline):
  marker = b'Q8B_WORKER_READY'
  pending = b''
  fd = proc.stdout.fileno()
  os.set_blocking(fd, False)
  with selectors.DefaultSelector() as selector:
    selector.register(fd, selectors.EVENT_READ)
    while proc.poll() is None:
      if not selector.select(_startup_remaining(deadline)):
        continue
      try:
        chunk = os.read(fd, 4096)
      except BlockingIOError:
        continue
      if not chunk:
        break
      # Only the prefix matters; an unterminated log line must not grow the buffer.
      lines = chunk.split(b'\n')
      lines[0] = pending + lines[0]
      pending = lines.pop().lstrip()[:len(marker)]
      if any(line.lstrip().startswith(marker) for line in lines):
        return
  raise RuntimeError('HTP worker failed to initialize')


def _close_worker(proc, conn, sock_path, grace=1.0):
  if conn is not None:
    with suppress(OSError): conn.close()
  with suppress(OSError): proc.stdout.close()
  with suppress(OSError): proc.terminate()
  try:
    proc.wait(timeout=grace)
  except (subprocess.TimeoutExpired, OSError):
    with suppress(OSError): proc.kill()
    with suppress(subprocess.TimeoutExpired, OSError): proc.wait(timeout=1.0)
  with suppress(OSError): os.unlink(sock_path)


class WorkerRunner:
  def __init__(self, spec, source_profile, graph_names, artifact_identity, proc, conn, sock_path):
    self._spec = spec
    self._source_profile = source_profile
    self._graph_names = dict(graph_names)
    self._artifact_identity = tuple(artifact_identity)
    self._proc = proc
    self._conn = conn
    self._sock_path = sock_path
    self.last_timings = {}
    self._closed = False

  @property
  def spec(self): return self._spec
  @property
  def source_profile(self): return self._source_profile
  @property
  def graph_names(self): return self._graph_names
  @property
  def artifact_identity(self): return self._artifact_identity

  def require_binding(self):
    if self._closed or self._proc.poll() is not None:
      raise BackendError('HTP worker is not running')
    return SimpleNamespace(spec=self._spec)

  def validate_binding(self):
    self.require_binding()
    for graph in self._spec.graphs: graph.verify_artifact()
    if self._spec.profile is not None:
      if self._spec.profile_directory is None or not validate_profile(self._spec.profile_directory, self._spec.profile):
        raise BackendError('HTP worker source bundle drifted')
    return SimpleNamespace(spec=self._spec)

  def validate_model_contract(self, contracts):
    self.require_binding()
    for role in ('vision', 'policy'):
      graph = next(row for row in self._spec.graphs if row.name == self._graph_names[role])
      expected_inputs, expected_outputs = contracts[role]
      for tensors, expected in ((graph.inputs, expected_inputs), (graph.outputs, expected_outputs)):
        if len(tensors) != len(expected) or {row.name for row in tensors} != set(expected):
          raise BackendError(role + ' complete IO names differ from baseline metadata')
        for row in tensors:
          shape, allowed_types = expected[row.name]
          if row.shape != tuple(shape) or row.dtype not in allowed_types:
            raise BackendError(role + ' IO shape/type differs from baseline: ' + row.name)

  def _recvall(self, n):
    buf = bytearray()
    while len(buf) < n:
      chunk = self._conn.recv(n - len(buf))
      if not chunk: raise BackendError('HTP worker closed connection')
      buf.extend(chunk)
    return bytes(buf)

  def run_graph(self, name, inputs):
    self.require_binding()
    start = time.perf_counter_ns()
    graph_name = self._graph_names[name]
    graph = next(row for row in self._spec.graphs if row.name == graph_name)
    if set(inputs) != {row.name for row in graph.inputs}:
      raise BackendError('modeld input names differ from full graph contract')
    feed = {}
    for row in graph.inputs:
      value = inputs[row.name]
      if not isinstance(value, np.ndarray): value = value.numpy()
      if value.shape != row.shape or not np.isfinite(value).all():
        raise BackendError('modeld bridge shape/nonfinite mismatch: ' + row.name)
      target = np.dtype(row.dtype)
      if value.dtype != target:
        if not (value.dtype == np.float32 and target == np.dtype('float16')):
          raise BackendError('unapproved bridge precision conversion: ' + row.name)
        if np.any(np.abs(value) > np.finfo(np.float16).max):
          raise BackendError('float32->float16 overflow in modeld bridge')
      item = np.array(value, dtype=target, order='C', copy=True)
      row.validate(item)
      feed[row.name] = item
    if name == 'vision':
      payload = b'V' + feed['img'].tobytes() + feed['big_img'].tobytes()
      out_bytes = VISION_OUT
    else:
      payload = (b'P' + feed['desire_pulse'].tobytes() + feed['traffic_convention'].tobytes()
                 + feed['features_buffer'].tobytes())
      out_bytes = POLICY_OUT
    self._conn.sendall(payload)
    status = self._recvall(1)
    if status == b'E':
      raise BackendError('HTP worker failed: ' + self._recvall(4096).decode('utf8', 'replace'))
    if status != b'O':
      raise BackendError('HTP worker invalid response')
    raw = self._recvall(out_bytes + 8)
    result = np.frombuffer(raw[:out_bytes], dtype=np.float32).copy()
    native_ns = struct.unpack('>Q', raw[out_bytes:])[0]
    if not np.isfinite(result).all():
      raise BackendError('HTP worker returned nonfinite output')
    self.last_timings[name] = {'native_execute_ns': native_ns,
                               'total_ns': time.perf_counter_ns() - start}
    return result

  def close(self):
    if self._closed: return
    self._closed = True
    _close_worker(self._proc, self._conn, self._sock_path, grace=5.0)


def install_dsp_worker(model, model_directory: Path, profile):
  if os.getenv('Q8B_ENABLE_DSP') != '1': return None
  bundle = Path(os.getenv('Q8B_DSP_BUNDLE', str(Path(__file__).parent / 'dsp_bundle'))).resolve()
  contract = json.loads((bundle / 'split_contract.json').read_text(encoding='utf-8'))
  if contract.get('modeld_replacement_approved') is not True:
    raise RuntimeError('DSP bundle not approved for modeld')
  dc._verify_target(bundle, contract)
  graphs_data = contract['graphs']
  dc._verify_source(Path(model_directory), graphs_data)
  graphs = (dc._graph(bundle, graphs_data['vision']), dc._graph(bundle, graphs_data['policy']))
  native = bundle / 'libq8b_qnn_runner.so'
  runtime_hashes = tuple(sorted((name, dc._required_digest(contract['runtime_library_sha256'], name))
                                for name in ('libQnnHtp.so', 'libQnnHtpV68Stub.so', 'libQnnSystem.so')))
  native_sha = dc._required_digest({'native': contract['native_library_sha256']}, 'native')
  if not native.is_file() or dc._sha256(native) != native_sha:
    raise RuntimeError('DSP native runner identity mismatch')
  spec = BackendSpec('DSP', graphs, profile=profile, profile_directory=Path(model_directory))
  runtime_identity = (native_sha,) + tuple(digest for _, digest in runtime_hashes)
  identity = tuple(row.sha256 for row in profile.artifacts) + tuple(g.sha256 for g in graphs) + runtime_identity + (
    dc._required_digest(contract, 'skel_sha256'), dc._sha256(bundle / 'split_contract.json'))
  qualification = dc._load_qualification(bundle / 'qualification.json', identity)
  if not qualification.accepted(identity):
    raise RuntimeError('DSP candidate does not pass total-cost gates')
  sock_path = f'/tmp/q8b_htp_worker_{os.getpid()}.sock'
  if os.path.exists(sock_path): os.unlink(sock_path)
  env = dict(os.environ)
  env['Q8B_DSP_BUNDLE'] = str(bundle)
  env['Q8B_WORKER_SOCK'] = sock_path
  env['Q8B_ROOT'] = str(Path(__file__).resolve().parents[2])
  srv = runner = None
  deadline = time.monotonic() + 15.0
  proc = subprocess.Popen([sys.executable, '-uB', str(Path(__file__).parent / 'htp_worker.py')],
                          env=env, stdout=subprocess.PIPE, stderr=sys.stderr)
  try:
    _wait_ready(proc, deadline)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.settimeout(_startup_remaining(deadline))
    srv.connect(sock_path)
    _startup_remaining(deadline)
    srv.settimeout(10.0)
    runner = WorkerRunner(spec, profile, {'vision': graphs_data['vision']['graph_name'],
                                          'policy': graphs_data['policy']['graph_name']},
                          tuple(g.sha256 for g in graphs) + runtime_identity, proc, srv, sock_path)
    model.install_candidate_backend(runner, qualification, profile, binding=identity[-2:])
    return runner
  except BaseException:
    if runner is None:
      _close_worker(proc, srv, sock_path)
    else:
      runner.close()
    raise
