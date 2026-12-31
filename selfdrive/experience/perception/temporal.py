"""Causal signal tracking and temporal confirmation without clocks, IO or runners.

Callers supply the current time in the producer domain. Receipt/publish time is
never substituted. A changed source/epoch starts with empty evidence. Rejected
samples clear evidence but retain the high watermark, preventing replay renewal.
"""
import math

from openpilot.selfdrive.experience.contracts import Observation, SourceStamp, age_seconds
from .signals import LightDecision, choose_group, box_iou


class TemporalLightDecision:
  def __init__(self, width=1928, height=1208, window=.8, min_votes=2, min_green_span=.08):
    if (not math.isfinite(window) or window <= 0 or type(min_votes) is not int or min_votes < 2 or
        not math.isfinite(min_green_span) or min_green_span < 0 or width <= 0 or height <= 0):
      raise ValueError('invalid_temporal_configuration')
    self.width, self.height = width, height
    self.window, self.min_votes, self.min_green_span = window, min_votes, min_green_span
    self.hist = []
    self.state = 0
    self.last_decision = LightDecision('unknown', 0., (), 'starting')
    self._identity = None
    self._last_sequence = None
    self._last_source_ns = None
    self._track_box = None

  def clear(self, reason='cleared'):
    self.hist.clear()
    self.state = 0
    self._track_box = None
    self.last_decision = LightDecision('unknown', 0., (), reason)

  def _reject(self, stamp, reason):
    self.clear(reason)
    return Observation(self.last_decision, False, reason, stamp)

  def update(self, detections, stamp, *, now_ns=None, clock_domain=None, epoch_id=None):
    if not isinstance(stamp, SourceStamp):
      return self._reject(stamp, 'source_stamp_invalid')
    try:
      detections = tuple(detections)
    except (TypeError, ValueError):
      return self._reject(stamp, 'detections_invalid')
    for d in detections:
      try:
        box = tuple(d.box)
        confidence = d.confidence
        detection_stamp = d.stamp
        color, direction = d.color, d.direction
      except (AttributeError, TypeError, ValueError):
        return self._reject(stamp, 'detection_invalid')
      if detection_stamp != stamp:
        return self._reject(stamp, 'detection_stamp_mismatch')
      if color not in ('unknown', 'red', 'red_yellow', 'yellow', 'green') or direction not in ('unspecified', 'left', 'right'):
        return self._reject(stamp, 'detection_semantics_invalid')
      if len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in (*box, confidence)):
        return self._reject(stamp, 'detection_nonfinite')
      if not 0 <= confidence <= 1 or box[2] <= box[0] or box[3] <= box[1]:
        return self._reject(stamp, 'detection_box_or_probability_invalid')
    return self.advance(choose_group(detections, self.width, self.height), stamp,
                        now_ns=now_ns, clock_domain=clock_domain, epoch_id=epoch_id)

  def advance(self, decision, stamp, *, now_ns=None, clock_domain=None, epoch_id=None):
    if not isinstance(stamp, SourceStamp):
      return self._reject(stamp, 'source_stamp_invalid')
    if not isinstance(decision, LightDecision):
      return self._reject(stamp, 'decision_invalid')
    age = age_seconds(stamp, now_ns, clock_domain, epoch_id)
    if age is None or age >= .5:
      return self._reject(stamp, 'source_clock_or_age_invalid')
    if stamp.source_kind not in ('camera_live', 'historical_replay', 'synthetic'):
      return self._reject(stamp, 'source_kind_invalid')
    if not stamp.source_id or not stamp.epoch_id or type(stamp.sequence) is not int or stamp.sequence < 0:
      return self._reject(stamp, 'source_identity_invalid')
    identity = (stamp.source_id, stamp.source_kind, stamp.clock_domain, stamp.epoch_id)
    if identity != self._identity:
      self.clear('source_session_changed')
      self._last_sequence = self._last_source_ns = None
      self._identity = identity
    if self._last_sequence is not None and (stamp.sequence <= self._last_sequence or
                                           stamp.source_time_ns <= self._last_source_ns):
      return self._reject(stamp, 'source_duplicate_or_regressed')
    self._last_sequence, self._last_source_ns = stamp.sequence, stamp.source_time_ns
    return self.observe(stamp.source_time_ns * 1e-9, decision, stamp)

  def observe(self, source_seconds, decision, stamp):
    """Consume a single validated, increasing sample. Also used by legacy facade."""
    if not isinstance(decision, LightDecision):
      return self._reject(stamp, 'decision_invalid')
    if (decision.color not in ('unknown', 'red', 'red_yellow', 'yellow', 'green') or
        type(source_seconds) not in (int, float) or not math.isfinite(source_seconds) or source_seconds < 0 or
        type(decision.confidence) not in (int, float) or not math.isfinite(decision.confidence) or not 0 <= decision.confidence <= 1):
      return self._reject(stamp, 'decision_invalid')
    if decision.color == 'unknown' or not decision.box or decision.confidence == 0:
      return self._reject(stamp, decision.reason)
    if (len(decision.box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in decision.box) or
        decision.box[2] <= decision.box[0] or decision.box[3] <= decision.box[1]):
      return self._reject(stamp, 'decision_box_invalid')
    if decision.color == 'yellow':
      # A yellow frame retracts an established green immediately; it is not an
      # absent vote and does not keep the previous green alive.
      self.clear('yellow_observed')
      self.state, self.last_decision = 3, decision
      return Observation(decision, True, 'yellow_observed', stamp)
    state = decision.state
    box = decision.box
    if self._track_box is not None and not self._same_track(self._track_box, box):
      self.clear('signal_track_changed')
    self._track_box = box
    # Only a contiguous same-color run on one spatial track can confirm green.
    # Old green votes never outvote a current red or a different signal group.
    self.hist = [h for h in self.hist if h[0] >= source_seconds - self.window and h[1] == state]
    self.hist.append((source_seconds, state, decision.confidence))
    span = source_seconds - self.hist[0][0]
    needed_span = self.min_green_span if state == 2 else 0.
    if len(self.hist) >= self.min_votes and span >= needed_span:
      self.state = state
      self.last_decision = decision
      return Observation(decision, True, 'confirmed_' + decision.color, stamp)
    self.state = 0
    self.last_decision = LightDecision('unknown', 0., box, 'confirming_' + decision.color,
                                      decision.group_size, decision.class_id, decision.direction)
    return Observation(self.last_decision, False, self.last_decision.reason, stamp)

  @staticmethod
  def _same_track(a, b):
    if box_iou(a, b) >= .15:
      return True
    aw, ah = a[2] - a[0], a[3] - a[1]
    bw, bh = b[2] - b[0], b[3] - b[1]
    size_ratio = max(aw * ah, bw * bh) / max(1e-9, min(aw * ah, bw * bh))
    return (abs(a[0] + a[2] - b[0] - b[2]) / 2 <= max(aw, bw) and
            abs(a[1] + a[3] - b[1] - b[3]) / 2 <= max(ah, bh) and size_ratio <= 4.)
