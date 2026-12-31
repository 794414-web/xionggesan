"""Color/direction adaptation and deterministic spatial signal grouping; no IO/backend.

These are camera observations. Image centrality cannot establish lane ownership.
Unknown boxes never create color evidence or outvote a colored signal.
"""
import math
from typing import NamedTuple

from openpilot.selfdrive.experience.contracts import SourceStamp
from .profiles import TrafficLightProfile, ProfileError, _registered

STATE_CODES = {'unknown': 0, 'red': 1, 'red_yellow': 1, 'green': 2, 'yellow': 3}


class Detection(NamedTuple):
  color: str
  direction: str
  confidence: float
  box: tuple
  stamp: SourceStamp
  class_id: int = -1
  name: str = ''


class LightDecision(NamedTuple):
  color: str
  confidence: float
  box: tuple
  reason: str
  group_size: int = 0
  class_id: int = -1
  direction: str = 'unspecified'

  @property
  def state(self):
    return STATE_CODES[self.color]


def adapt_detections(rows, profile: TrafficLightProfile, stamp: SourceStamp):
  _registered(profile)
  result = []
  for row in rows:
    if len(row) != 6 or type(row[0]) is not int or not 0 <= row[0] < len(profile.names):
      raise ProfileError('detection_class_invalid')
    cls, conf, *box = row
    if not all(type(n) in (int, float) and math.isfinite(n) for n in (conf, *box)):
      raise ProfileError('detection_nonfinite')
    if not 0 <= conf <= 1 or box[2] <= box[0] or box[3] <= box[1]:
      raise ProfileError('detection_box_or_probability_invalid')
    color, direction = profile.semantics[cls]
    result.append(Detection(color, direction, float(conf), tuple(box), stamp, cls, profile.names[cls]))
  return tuple(result)


def box_iou(a, b):
  area = lambda x: max(0., x[2] - x[0]) * max(0., x[3] - x[1])
  inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
  return inter / max(1e-9, area(a) + area(b) - inter)


def geometry_ok(d, width, height):
  if width <= 0 or height <= 0:
    return False
  x1, y1, x2, y2 = d.box
  bw, bh = x2 - x1, y2 - y1
  area = bw * bh
  # Preserve the observer's measured geometry working point; report its misses.
  return (12 * 12 <= area <= .10 * width * height and max(bw, bh) <= .5 * width
          and (y1 + y2) / 2 <= .72 * height and max(bw / bh, bh / bw) <= 4.)


def score(d, width):
  x1, y1, x2, y2 = d.box
  center = max(.25, 1. - abs((x1 + x2) / 2 - width / 2) / (width / 2))
  return d.confidence * math.sqrt((x2 - x1) * (y2 - y1)) * center * (1 if d.direction == 'unspecified' else .45)


def _near(a, b, width):
  ax, ay, aw, ah = (a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2, a.box[2] - a.box[0], a.box[3] - a.box[1]
  bx, by, bw, bh = (b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2, b.box[2] - b.box[0], b.box[3] - b.box[1]
  return abs(ax - bx) <= max(.06 * width, 1.25 * max(aw, bw)) and abs(ay - by) <= 2.4 * (ah + bh) / 2


def group_lights(detections, width, height):
  """Connected components, independent of input order, using colored boxes only."""
  items = sorted((d for d in detections if d.color != 'unknown' and geometry_ok(d, width, height)),
                 key=lambda d: (d.box, d.class_id, -d.confidence))
  parent = list(range(len(items)))
  def root(i):
    while parent[i] != i:
      parent[i] = parent[parent[i]]
      i = parent[i]
    return i
  for i, a in enumerate(items):
    for j in range(i):
      if _near(a, items[j], width):
        parent[root(i)] = root(j)
  groups = {}
  for i, d in enumerate(items):
    groups.setdefault(root(i), []).append(d)
  return tuple(tuple(g) for g in groups.values())


def choose_group(detections, width, height):
  groups = group_lights(detections, width, height)
  if not groups:
    reason = 'unknown_color_only' if detections else 'no_detections'
    return LightDecision('unknown', 0., (), reason)
  selected = max(groups, key=lambda g: max(score(d, width) for d in g))
  # Directional signals do not establish the unspecified/straight phase.
  plain = [d for d in selected if d.direction == 'unspecified']
  if not plain:
    return LightDecision('unknown', 0., (), 'direction_only_phase', len(selected))
  reds = [d for d in plain if d.color in ('red', 'red_yellow')]
  yellows = [d for d in plain if d.color == 'yellow']
  greens = [d for d in plain if d.color == 'green']
  # A current red/yellow observation cannot be averaged into a green observation.
  # Same-color duplicates only select their max; counts do not add confidence.
  pool = reds or yellows or greens
  d = max(pool, key=lambda v: score(v, width))
  reason = 'red_present' if reds else ('yellow_present' if yellows else 'green_observed')
  if d.color == 'green':
    # Keep the existing global red veto, and refuse ambiguous unknown-color arrows
    # overlapping a green box. Neither path invents an arrow's color.
    red_veto = [x for g in groups for x in g if x.direction == 'unspecified' and
                x.color in ('red', 'red_yellow') and score(x, width) >= .5 * score(d, width)]
    if red_veto:
      d = max(red_veto, key=lambda x: score(x, width))
      reason = 'global_red_veto'
    elif any(x.color == 'unknown' and x.direction != 'unspecified' and box_iou(x.box, d.box) >= .3
             for x in detections):
      return LightDecision('unknown', 0., d.box, 'direction_color_ambiguous', len(selected), d.class_id)
  return LightDecision(d.color, d.confidence, d.box, reason, len(selected), d.class_id, d.direction)
