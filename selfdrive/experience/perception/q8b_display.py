"""Diagnostic projections, never a source of valid OP inputs. No I/O or state.

The caller supplies a pseudonymous SourceStamp, not a display string or wall
clock estimate. Restrict comparisons to one monotonic domain and boot. Do not
promote a receipt, a display record, or an assistant packet to an OEM event.
"""
from dataclasses import dataclass
import math
import re

from openpilot.selfdrive.experience.contracts import Observation, SourceStamp

_WIDTHS = {'lanes': 14, 'sobjs': 5, 'dobjs': 12, 'SRLineObj': 3}
_DECIMAL = re.compile(r'[+-]?[0-9]+(?:\.[0-9]+)?')


@dataclass(frozen=True)
class DisplayFields:
  kind: str
  shape: str
  rows: tuple[tuple[str, ...], ...]
  zero_slots: int
  # (slot, |P(F11) - F12|, |P(F13) - F14|), in unknown raw units.
  curve_errors: tuple[tuple[int, float, float], ...]


@dataclass(frozen=True)
class TurnFields:
  distance_raw: int
  turn_raw: int
  limit_raw: int | None


def _clock_issue(stamp: SourceStamp, now_ns, ttl_ns, domain, epoch):
  if (domain != 'monotonic' or stamp.clock_domain != domain or type(epoch) is not str
      or not epoch or stamp.epoch_id != epoch):
    return 'clock_mismatch'
  source, received = stamp.source_time_ns, stamp.received_mono_ns
  if (not all(type(v) is int and v > 0 for v in (source, received, now_ns, ttl_ns))
      or not source <= received <= now_ns):
    return 'unknown_time'
  if now_ns - source >= ttl_ns:
    return 'stale'
  return None


def _row_values(row, width):
  # Numeric strings preserve the precision of the extracted display records.
  if type(row) is not list or len(row) != width:
    return None
  if not all(type(x) is str and len(x) <= 32 and _DECIMAL.fullmatch(x) for x in row):
    return None
  values = tuple(map(float, row))
  return values if all(map(math.isfinite, values)) else None


def display(packet, stamp: SourceStamp, *, now_ns, ttl_ns, domain, epoch) -> Observation:
  """Validate one extracted display list. Empty text, zero slots and truncation differ."""
  issue = _clock_issue(stamp, now_ns, ttl_ns, domain, epoch)
  if issue:
    return Observation(None, False, issue, stamp)
  if type(packet) is not dict or type(packet.get('kind')) is not str or packet['kind'] not in _WIDTHS:
    return Observation(None, False, 'unknown_kind', stamp)
  if packet.get('closed') is not True or packet.get('unparsed_tail', '') != '':
    return Observation(None, False, 'truncated', stamp)
  kind, rows = packet['kind'], packet.get('records')
  if type(rows) is not list or len(rows) > 256 or (kind == 'lanes' and len(rows) != 8):
    return Observation(None, False, 'invalid_slot_count', stamp)
  zeros = 0
  curves = []
  for index, row in enumerate(rows):
    values = _row_values(row, _WIDTHS[kind])
    if values is None:
      return Observation(None, False, 'invalid_fields', stamp)
    if not any(values):
      zeros += 1
    elif kind == 'lanes':
      a, b, c, d = values[4:8]
      x, y, u, v = values[10:14]
      first = abs(((d*x + c)*x + b)*x + a - y)
      second = abs(((d*u + c)*u + b)*u + a - v)
      curves.append((index, first, second))
  shape = 'empty_list' if not rows else 'all_zero_slots' if zeros == len(rows) else 'nonzero_slots'
  view = DisplayFields(kind, shape, tuple(map(tuple, rows)), zeros, tuple(curves))
  return Observation(view, False, 'unverified_display_schema', stamp)


def navigation(packet, stamp: SourceStamp, *, now_ns, ttl_ns, domain, epoch, event='update') -> Observation:
  """Project three raw TBT integers, not a decoder, routing instruction or position.

  Explicit lifecycle markers are supplied by the caller, never inferred from zeros.
  A missing limit is observable even when the legacy business branch won't update.
  """
  issue = _clock_issue(stamp, now_ns, ttl_ns, domain, epoch)
  if issue:
    return Observation(None, False, issue, stamp)
  if event in ('end', 'reroute'):
    return Observation(None, False, event, stamp)
  keys = ('nTBTDist', 'nTBTTurnType', 'nRoadLimitSpeed')
  if event != 'update' or type(packet) is not dict or not all(k in packet for k in keys[:2]):
    return Observation(None, False, 'missing_turn', stamp)
  if any(type(packet[k]) is not int or not -1 <= packet[k] <= 10_000_000 for k in keys if k in packet):
    return Observation(None, False, 'invalid_turn', stamp)
  view = TurnFields(*(packet.get(k) for k in keys))
  return Observation(view, False, 'missing_limit' if view.limit_raw is None else 'diagnostic_only', stamp)
