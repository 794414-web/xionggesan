"""A finite-memory, brake-first acceleration-command candidate.

The trailing integral operates on the command's zero-order-held history. Only
increases are shaped. A decrease, stopping/override, clock failure or a gap resets
history and returns the bounded baseline. This is command shaping, not estimation
of vehicle acceleration and not evidence of physical passenger comfort.
"""
from collections import deque
from dataclasses import dataclass
from typing import Optional

from .signals import finite_number, quality


@dataclass(frozen=True)
class CommandResult:
  value: Optional[float]
  baseline: Optional[float]
  applied: bool
  reason: str
  delay_bound_s: float = 0.0


class AccelerationCommandSmoother:
  """Opt-in rising-command FIR with a hard deviation and finite delay budget.

  Defaults: 30 ms trailing window, <=100 mm/s² extra deceleration, <=20 ms
  accepted update gap. A constant upward step fully settles by window+one
  accepted update gap (<=50 ms). Decreases have zero algorithmic delay. Bounds
  are re-applied on every call, including a tighter bound during smoothing.
  """
  def __init__(self, enabled=False, window_s=0.03, max_deficit_mps2=0.1,
               max_gap_s=0.02, max_age_s=0.1):
    if type(enabled) is not bool:
      raise ValueError('enabled must be an explicit boolean')
    for value in (window_s, max_deficit_mps2, max_gap_s, max_age_s):
      if not finite_number(value) or value <= 0:
        raise ValueError('budgets must be finite and positive')
    if window_s > 0.05 or max_gap_s > 0.1 or max_deficit_mps2 > 0.2 or max_age_s > 0.2:
      raise ValueError('candidate budget exceeds the bounded experiment')
    self.enabled = enabled
    self.window_ns = round(window_s * 1e9)
    self.max_gap_ns = round(max_gap_s * 1e9)
    if self.window_ns < 1 or self.max_gap_ns < 1:
      raise ValueError('time budgets must cover at least one nanosecond')
    self.window_s = self.window_ns * 1e-9
    self.max_gap_s = self.max_gap_ns * 1e-9
    self.max_deficit_mps2 = float(max_deficit_mps2)
    self.max_age_s = float(max_age_s)
    self.reset()

  def reset(self):
    self._segments = deque()
    self._identity = None
    self._last_now = None
    self._last_source = None
    self._last_sequence = None
    self._last_input = None

  def _seed(self, sample, target, now_ns, reason):
    self.reset()
    stamp = sample.stamp
    self._identity = (stamp.source_id, stamp.source_kind, stamp.clock_domain, stamp.epoch_id)
    self._last_now, self._last_source = now_ns, stamp.source_time_ns
    self._last_sequence, self._last_input = stamp.sequence, target
    self._segments.append((now_ns - self.window_ns, now_ns, target))
    return CommandResult(target, target, False, reason)

  def update(self, sample, *, now_ns, clock_domain, epoch_id, lower, upper, bypass=False):
    """Return baseline on unusable history; None only if value/bounds unknown.

    Each sample must name an acceleration *command*. A speed-KF or inertial
    sample is rejected even if its number/unit happens to look plausible.
    Repeated source timestamps/sequences never advance the filter.
    """
    if not all(finite_number(x) for x in (sample.value, lower, upper)) or lower > upper:
      self.reset()
      return CommandResult(None, None, False, 'unknown_value_or_bounds')
    target = min(float(upper), max(float(lower), float(sample.value)))
    if sample.signal != 'acceleration_command' or sample.unit != 'm/s^2':
      self.reset()
      return CommandResult(None, target, False, 'not_an_acceleration_command')
    if not self.enabled or bypass:
      self.reset()
      return CommandResult(target, target, False, 'disabled' if not self.enabled else 'bypass')
    check = quality(sample, now_ns, clock_domain, epoch_id, self.max_age_s)
    if not check.usable:
      self.reset()
      return CommandResult(target, target, False, check.reason)
    stamp = sample.stamp
    identity = (stamp.source_id, stamp.source_kind, stamp.clock_domain, stamp.epoch_id)
    if self._identity != identity:
      return self._seed(sample, target, now_ns, 'source_reset')
    if now_ns <= self._last_now or stamp.source_time_ns <= self._last_source:
      self.reset()
      return CommandResult(target, target, False, 'repeat_or_regressed_time')
    if stamp.sequence is not None and (type(stamp.sequence) is not int or
        (self._last_sequence is not None and stamp.sequence <= self._last_sequence)):
      self.reset()
      return CommandResult(target, target, False, 'repeat_or_regressed_sequence')
    if now_ns - self._last_now > self.max_gap_ns:
      return self._seed(sample, target, now_ns, 'gap_reset')
    if target < self._last_input:
      return self._seed(sample, target, now_ns, 'decrease_passthrough')
    # Never let pathological source rate cause unbounded memory or CPU work.
    if len(self._segments) >= 512:
      return self._seed(sample, target, now_ns, 'sample_rate_reset')
    self._segments.append((self._last_now, now_ns, self._last_input))
    cutoff = now_ns - self.window_ns
    while self._segments and self._segments[0][1] <= cutoff:
      self._segments.popleft()
    first_start, first_end, first_value = self._segments[0]
    self._segments[0] = (max(first_start, cutoff), first_end, first_value)
    mean = sum((end - start) * value for start, end, value in self._segments) / self.window_ns
    value = min(target, max(float(lower), target - self.max_deficit_mps2, mean))
    self._last_now, self._last_source = now_ns, stamp.source_time_ns
    self._last_sequence, self._last_input = stamp.sequence, target
    applied = value < target - 1e-12
    return CommandResult(value, target, applied, 'shaped' if applied else 'unchanged',
                         self.window_s + self.max_gap_s if applied else 0.0)
