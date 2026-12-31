"""Complete-frame transactions. A failing accelerator never commits half a history."""
from dataclasses import dataclass
import math
import threading
import time

from .contracts import BackendError


@dataclass(frozen=True)
class BackendQualification:
  backend: str
  artifact_identity: tuple[str, ...]
  input_identity: str
  numeric_passed: bool = False
  finite_passed: bool = False
  sequence_passed: bool = False
  same_host: bool = False
  total_cost_includes_io: bool = False
  baseline_median_ns: float | None = None
  candidate_median_ns: float | None = None
  baseline_p95_ns: float | None = None
  candidate_p95_ns: float | None = None

  def accepted(self, artifacts):
    costs = (self.baseline_median_ns, self.candidate_median_ns, self.baseline_p95_ns, self.candidate_p95_ns)
    return (self.backend in ('CPU', 'DSP') and self.artifact_identity == tuple(artifacts)
            and bool(self.input_identity) and self.numeric_passed and self.finite_passed and self.sequence_passed
            and self.same_host and self.total_cost_includes_io
            and all(value is not None and math.isfinite(value) and value > 0 for value in costs)
            and self.candidate_median_ns <= .95 * self.baseline_median_ns
            and self.candidate_p95_ns <= self.baseline_p95_ns)


def select_backend(requested='GPU', qualification=None, artifacts=()):
  """No config string alone can enable unqualified DSP. GPU is the production default."""
  if requested not in ('GPU', 'CPU', 'DSP'):
    raise BackendError('unknown backend ' + str(requested))
  if requested == 'GPU':
    return 'GPU'
  if qualification is not None and qualification.backend == requested and qualification.accepted(artifacts):
    return requested
  return 'GPU'


class TransactionalBundle:
  """Execute on private staged state; validate before exactly one commit.

  Executors receive (frame, state_copy) and return (result, new_state). They must
  keep model-native scratch private to their own session. clone_state prevents
  failed accelerator writes from contaminating same-frame baseline replay.
  The final commit callback owns the application state. A commit exception is
  fatal and never replayed, because an external commit may already have effects.
  """
  def __init__(self, baseline, clone_state, validate, candidate=None, candidate_backend='DSP', candidate_close=None,
               candidate_fallback=True):
    self.baseline = baseline
    self._candidate_close = candidate_close
    self.candidate = candidate
    self.candidate_backend = candidate_backend
    self.candidate_fallback = candidate_fallback
    self.clone_state = clone_state
    self.validate = validate
    self.failure = None
    self.cleanup_error = None
    self._closed = False
    self._lock = threading.RLock()
    self.last_backend = None
    self.last_total_ns = 0
    self.last_fallback_ns = 0
    self.commit_count = 0

  def _discard_candidate(self):
    candidate, self.candidate = self.candidate, None
    close, self._candidate_close = self._candidate_close or getattr(candidate, 'close', None), None
    if close is not None:
      try:
        close()
      except Exception as exc:
        self.cleanup_error = str(exc)

  def run(self, frame, state, commit):
    with self._lock:
      if self._closed:
        raise BackendError('bundle is closed')
      start = time.perf_counter_ns()
      self.last_fallback_ns = 0
      if self.candidate is not None and self.failure is None:
        try:
          result, new_state = self.candidate(frame, self.clone_state(state))
          self.validate(result, new_state)
          backend = self.candidate_backend
        except Exception as exc:
          self.failure = str(exc)
          self._discard_candidate()
          self.last_fallback_ns = time.perf_counter_ns() - start
          if not self.candidate_fallback:
            raise BackendError('accelerated bundle failed; required backend refuses GPU fallback: ' + str(exc)) from exc
          result, new_state = self._baseline(frame, state)
          backend = 'GPU'
      else:
        if not self.candidate_fallback:
          raise BackendError('required accelerator unavailable: ' + (self.failure or 'not installed'))
        result, new_state = self._baseline(frame, state)
        backend = 'GPU'
      # Nothing visible changes until all graphs and derived state have validated.
      commit(new_state, result)
      self.commit_count += 1
      self.last_backend = backend
      self.last_total_ns = time.perf_counter_ns() - start
      return result

  def _baseline(self, frame, state):
    try:
      result, new_state = self.baseline(frame, self.clone_state(state))
      self.validate(result, new_state)
      return result, new_state
    except Exception as exc:
      raise BackendError('complete GPU bundle failed; no model result or state committed: ' + str(exc)) from exc

  def close(self):
    with self._lock:
      if self._closed:
        return
      self._closed = True
      self._discard_candidate()
      close = getattr(self.baseline, 'close', None)
      if close is not None:
        close()
