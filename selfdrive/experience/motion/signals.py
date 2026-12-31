"""Per-signal units, validity, provenance and comparable-clock quality.

A logger row is not a producer timestamp. Historical adapters leave original
producer stamps missing and expose logger-grid views explicitly for replay only.
"""
from dataclasses import dataclass
import math
from typing import Optional

from ..contracts import SourceStamp, age_seconds


SIGNAL_UNITS = {
  'acceleration_command': 'm/s^2',
  'acceleration_can_command': 'm/s^2',
  'acceleration_speed_kf': 'm/s^2',
  'acceleration_inertial_long': 'm/s^2',
  'acceleration_inertial_lat': 'm/s^2',
  'yaw_rate': 'rad/s',
  'vehicle_speed': 'm/s',
  'steering_angle': 'deg',
  'model_lane_probability': 'probability',
}


@dataclass(frozen=True)
class MotionSample:
  value: Optional[float]
  signal: str
  unit: str
  stamp: SourceStamp
  valid: Optional[bool] = None
  reason: str = 'validity_unknown'
  timing_basis: str = 'producer'


@dataclass(frozen=True)
class MotionQuality:
  usable: bool
  reason: str
  age_s: Optional[float]


def finite_number(value):
  if type(value) not in (int, float):
    return False
  try:
    return math.isfinite(value)
  except OverflowError:
    return False


def quality(sample, now_ns, clock_domain, epoch_id, max_age_s):
  """Unknown is distinct from a valid zero; never infer validity from a value."""
  if sample.signal not in SIGNAL_UNITS or sample.unit != SIGNAL_UNITS[sample.signal]:
    return MotionQuality(False, 'unit_or_signal_mismatch', None)
  if not finite_number(sample.value):
    return MotionQuality(False, 'missing_or_nonfinite', None)
  if sample.valid is not True:
    return MotionQuality(False, sample.reason if sample.reason != 'ok' else 'validity_unknown', None)
  if not isinstance(sample.stamp.source_id, str) or not sample.stamp.source_id or not isinstance(sample.stamp.epoch_id, str) or not sample.stamp.epoch_id:
    return MotionQuality(False, 'source_identity_missing', None)
  if sample.stamp.sequence is not None and (type(sample.stamp.sequence) is not int or sample.stamp.sequence < 0):
    return MotionQuality(False, 'invalid_sequence', None)
  if sample.stamp.clock_domain != clock_domain or sample.stamp.epoch_id != epoch_id:
    return MotionQuality(False, 'clock_or_epoch_mismatch', None)
  age = age_seconds(sample.stamp, now_ns, clock_domain, epoch_id)
  if age is None:
    return MotionQuality(False, 'missing_or_future_source_time', None)
  if not finite_number(max_age_s) or max_age_s <= 0:
    return MotionQuality(False, 'invalid_age_budget', age)
  if age > max_age_s:
    return MotionQuality(False, 'stale', age)
  return MotionQuality(True, 'ok', age)
