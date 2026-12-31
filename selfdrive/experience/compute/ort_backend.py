"""ORT backend with exact provider and static IO checks; CPU fallback is never hidden."""
from .contracts import BackendError

ORT_TYPES = {'uint8': 'tensor(uint8)', 'float16': 'tensor(float16)', 'float32': 'tensor(float)'}


class OrtDriver:
  def __init__(self, spec):
    import onnxruntime as ort
    self._sessions = {}
    provider = 'CPUExecutionProvider' if spec.backend == 'CPU' else 'CUDAExecutionProvider'
    if provider not in ort.get_available_providers():
      raise BackendError(provider + ' is unavailable; no implicit provider fallback')
    try:
      for graph in spec.graphs:
        options = ort.SessionOptions()
        options.intra_op_num_threads = spec.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # Do not silently partition a requested GPU session onto CPU kernels.
        if spec.backend == 'GPU':
          options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
        session = ort.InferenceSession(str(graph.artifact), options, providers=[provider])
        if session.get_providers() != [provider]:
          raise BackendError('ORT provider identity does not match requested backend')
        self._check(graph.inputs, session.get_inputs())
        self._check(graph.outputs, session.get_outputs())
        self._sessions[graph.name] = (session, tuple(row.name for row in graph.outputs))
    except Exception:
      self.close()
      raise

  @staticmethod
  def _check(specs, actual):
    rows = {row.name: row for row in actual}
    if set(rows) != {row.name for row in specs}:
      raise BackendError('artifact IO names differ from profile')
    for spec in specs:
      row = rows[spec.name]
      if tuple(row.shape) != spec.shape or row.type != ORT_TYPES[spec.dtype]:
        raise BackendError('artifact IO shape/dtype differs from profile: ' + spec.name)

  def execute(self, graph, inputs):
    session, names = self._sessions[graph]
    return dict(zip(names, session.run(list(names), inputs)))

  def close(self):
    self._sessions.clear()
