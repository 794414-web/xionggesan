"""Read-only ARS513 slot evidence. No parser, persistent tracks, IPC or control outputs.

The caller supplies ONE decoded cycle and the actual upstream verdict (wire order,
lengths, parser state, timestamps, task and cycle checks); archive `good` is not it.
The bounds describe conditional duplicates only, never acceptance by RadarInterface.
"""
from dataclasses import dataclass
from itertools import combinations
import math


@dataclass(frozen=True)
class Slot:
  index: int
  track_id: int
  state: int
  x: float  # raw DistX, metres, before the -0.2 m installation offset
  y: float
  dyn: int | None = None
  life: int | None = None
  ground_vx: float | None = None  # VabsX in m/s
  ground_vy: float | None = None


Pair = tuple[int, int, int]  # ID, slot A, slot B


@dataclass(frozen=True)
class Cycle:
  slots: tuple[Slot, ...]
  upstream_ok: bool | None
  header_count: int | None
  populated: int
  count_mismatch: bool | None
  survival: tuple[bool | None, ...]  # in supplied slot order; None needs DynProp
  relative_vx: tuple[float | None, ...]  # only for definitely retained candidates
  raw: tuple[Pair, ...]
  lower: tuple[Pair, ...]
  upper: tuple[Pair, ...]

  @property
  def filtered_conflict(self) -> bool | None:
    if self.upstream_ok is not True or (not self.lower and self.upper):
      return None
    return bool(self.lower)


def _finite(value):
  return type(value) in (int, float) and math.isfinite(value)


def _code(value, limit):
  return type(value) is int and 0 <= value < limit


def _survives(slot):
  # neta/radar_interface.py:_update_ars513, ARS513 only. The final x test
  # implies DistX > -100. The in-range branch does not require DynProp.
  if not slot.state or slot.x <= .2:
    return False
  if slot.x < 250 and abs(slot.y) < 5:
    return True
  return None if slot.dyn is None else slot.dyn not in (1, 5)


def inspect_cycle(slots, *, upstream_ok: bool | None, header_count: int | None,
                  delayed_ego_vx: float | None = None) -> Cycle:
  """Supply the matching update_carrot v_ego_hist[0] in m/s, never header velocity.

  A failed/unknown upstream check keeps partial evidence but suppresses any
  cycle-level verdict. Mismatched counts and duplicate IDs are independent.
  """
  if upstream_ok is not None and type(upstream_ok) is not bool:
    raise ValueError('upstream_ok must be bool or None')
  if header_count is not None and not _code(header_count, 64):
    raise ValueError('invalid 6-bit object count')
  if delayed_ego_vx is not None and not _finite(delayed_ego_vx):
    raise ValueError('invalid ego speed')
  slots = tuple(slots)
  seen = set()
  for s in slots:
    if (not _code(s.index, 40) or s.index in seen or not _code(s.track_id, 256) or not _code(s.state, 4)
        or not _finite(s.x) or not _finite(s.y) or (s.dyn is not None and not _code(s.dyn, 8))
        or (s.life is not None and (type(s.life) is not int or s.life < 0))
        or any(v is not None and not _finite(v) for v in (s.ground_vx, s.ground_vy))):
      raise ValueError('invalid or repeated ARS513 slot')
    seen.add(s.index)

  populated = sum(s.state != 0 for s in slots)
  mismatch = populated != header_count if upstream_ok is True and header_count is not None else None
  survival = tuple(_survives(s) for s in slots)
  relative = tuple(s.ground_vx - delayed_ego_vx if keep is True and delayed_ego_vx is not None
                   and s.ground_vx is not None else None for s, keep in zip(slots, survival))
  by_id = {}
  for s in slots:
    if s.state:
      by_id.setdefault(s.track_id, []).append(s.index)
  raw = tuple((key, a, b) for key in sorted(by_id) for a, b in combinations(sorted(by_id[key]), 2))
  kept = {s.index: keep for s, keep in zip(slots, survival)}
  lower = tuple(p for p in raw if kept[p[1]] is True and kept[p[2]] is True)
  upper = tuple(p for p in raw if kept[p[1]] is not False and kept[p[2]] is not False)
  return Cycle(slots, upstream_ok, header_count, populated, mismatch, survival, relative, raw, lower, upper)


def unique_slot_changes(before: Cycle, after: Cycle, *, comparable: bool) -> tuple[Pair, ...] | None:
  """Caller must establish same batch and adjacent valid boundary. Not a track join."""
  if comparable is not True or any(c.upstream_ok is not True or c.count_mismatch is not False for c in (before, after)):
    return None

  def unique(cycle):
    ambiguous = {p[0] for p in cycle.raw}
    return {s.track_id: s.index for s in cycle.slots if s.state and s.track_id not in ambiguous}

  a, b = unique(before), unique(after)
  return tuple((k, a[k], b[k]) for k in sorted(a.keys() & b.keys()) if a[k] != b[k])
