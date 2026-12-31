"""Explicit provenance and clock records, shared by observation consumers.

The records do not authenticate a producer or convert clock domains. A caller must
supply a same-domain/epoch clock. Receipt time never replaces producer time.
"""
from dataclasses import dataclass
import math
from typing import Any, Optional

SOURCE_KINDS = frozenset(('camera_live', 'vehicle_can', 'app_native', 'historical_replay', 'synthetic', 'unknown'))
CLOCK_DOMAINS = frozenset(('boottime', 'monotonic', 'wall', 'replay'))


@dataclass(frozen=True)
class SourceStamp:
  source_id: str
  source_kind: str
  clock_domain: str
  source_time_ns: Optional[int]
  received_mono_ns: Optional[int] = None
  sequence: Optional[int] = None
  epoch_id: str = ''

  def __post_init__(self):
    if self.source_kind not in SOURCE_KINDS or self.clock_domain not in CLOCK_DOMAINS:
      raise ValueError('unknown source kind or clock domain')


@dataclass(frozen=True)
class Observation:
  value: Any
  valid: bool
  reason: str
  stamp: SourceStamp


def age_seconds(stamp, now_ns, clock_domain, epoch_id):
  """Return age or None for missing/future/incompatible clock data."""
  if stamp.clock_domain != clock_domain or stamp.epoch_id != epoch_id:
    return None
  source = stamp.source_time_ns
  if type(source) is not int or type(now_ns) is not int or source < 0 or now_ns < source:
    return None
  return (now_ns - source) * 1e-9


def producer_age_seconds(source_time, now):
  """Same-domain seconds primitive; existing consumer supplies its own boundary."""
  if type(source_time) not in (int, float) or type(now) not in (int, float):
    return None
  if not math.isfinite(source_time) or not math.isfinite(now) or source_time <= 0:
    return None
  age = now - source_time
  return age if age >= 0 and math.isfinite(age) else None
