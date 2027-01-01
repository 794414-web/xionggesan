"""Offline only: score finite sets of recorded modelV2 events, never publish a plan.

Forecasts are for the 20 km/h point-mass experiment. No hardware, Params,
messaging sockets, radar, vehicle state or mutable planner instance is used.
"""
import math
import time
from bisect import bisect_left
from typing import NamedTuple

import capnp
from cereal import log

RADAR_SOURCE_MAX_AGE_NS = 500_000_000


class Observation(NamedTuple):
  gap: float
  relative: float
  speed: float


class _LiveLead:
  def __init__(self, status=False, d_rel=1000.0, v_rel=0.0, v_lead=0.0,
               a_lead=0.0, model_prob=0.0, d_path=0.0):
    self.status = status
    self.dRel = d_rel
    self.vRel = v_rel
    self.vLead = v_lead
    self.aLead = a_lead
    self.aLeadK = a_lead
    self.aLeadTau = 1.5
    self.jLead = 0.0
    self.modelProb = model_prob
    self.radar = False
    self.dPath = d_path


class _LiveRadarState:
  def __init__(self, lead=None):
    self.leadOne = lead if lead is not None else _LiveLead()
    self.leadTwo = _LiveLead()
    self.errors = []


def live_radar_state(model_msg, ego_speed):
  """Adapt the current modelV2 lead slot to the existing radar lead contract."""
  try:
    candidates = [lead for lead in model_msg.leadsV3 if lead.probTime == 0.0]
    if not candidates:
      return _LiveRadarState()
    lead = max(candidates, key=lambda item: float(item.prob))
    values = (lead.prob, lead.t[0], lead.x[0], lead.y[0], lead.v[0], lead.a[0])
    if not all(math.isfinite(float(value)) for value in values):
      return _LiveRadarState()
    prob, t, x, y, v_lead, a_lead = values
    gap = x - 1.52
    if t != 0.0 or not 0.0 < gap <= 60.0 or not 0.0 <= v_lead <= 50.0:
      return _LiveRadarState()
    if not math.isfinite(float(ego_speed)) or not 0.0 <= ego_speed <= 50.0:
      return _LiveRadarState()
    return _LiveRadarState(_LiveLead(True, gap, v_lead - ego_speed, v_lead,
                                     a_lead, prob, y))
  except (AttributeError, IndexError, TypeError, ValueError):
    return _LiveRadarState()


def _mono_time(value):
  try:
    value = int(value)
  except (TypeError, ValueError, OverflowError):
    return None
  return value if value > 0 else None


def _submaster_source(sm, service, now_ns):
  try:
    alive = bool(sm.alive[service])
    valid = bool(sm.valid[service])
    stamp = _mono_time(sm.logMonoTime[service])
  except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
    return False, None
  fresh = stamp is not None and alive and valid and 0 <= now_ns - stamp < RADAR_SOURCE_MAX_AGE_NS
  return fresh, stamp


def effective_radar_state(native_radar_state, model_msg, ego_speed, *, sm=None):
  """Use fresh valid native radar first, otherwise a fresh valid modelV2 lead."""
  radar_fresh = model_fresh = True
  if sm is not None:
    now_ns = time.monotonic_ns()
    radar_fresh, _ = _submaster_source(sm, 'radarState', now_ns)
    model_fresh, _ = _submaster_source(sm, 'modelV2', now_ns)
    if radar_fresh:
      # mdMonoTime is the model source timestamp copied by radard.  A missing
      # or invalid source stamp must not let a newly repeated radar event renew
      # an old target.
      radar_source_ns = _mono_time(getattr(native_radar_state, 'mdMonoTime', None))
      radar_fresh = (radar_source_ns is not None and
                     0 <= now_ns - radar_source_ns < RADAR_SOURCE_MAX_AGE_NS)

  try:
    if radar_fresh and native_radar_state.leadOne.status:
      return native_radar_state
  except (AttributeError, TypeError, ValueError):
    pass
  if not model_fresh:
    return _LiveRadarState()
  return live_radar_state(model_msg, ego_speed)


def _extract(event):
  if not event.valid:
    return 'invalid', None
  m = event.modelV2
  if not m.timestampEof or not 0 <= event.logMonoTime - m.timestampEof < 200_000_000 or m.frameAge > 2:
    return 'stale', None
  current = [lead for lead in m.leadsV3 if lead.probTime == 0.0]
  if len(current) != 1:
    return 'no_current_slot', None
  lead = current[0]
  if not 0 <= lead.prob <= 1:
    return 'bad_value', None
  if lead.prob < 0.8:  # experimental rejection threshold, not a calibrated confidence bound
    return 'low_probability', None
  arrays = (lead.t, lead.x, lead.y, lead.v, m.velocity.x, lead.xStd, lead.yStd, lead.vStd)
  if not all(len(a) for a in arrays):
    return 'missing', None
  if not all(math.isfinite(a[0]) for a in arrays):
    return 'bad_value', None
  t, x, y, v, ego, sx, sy, sv = (a[0] for a in arrays)
  gap = x - 1.52  # match the existing device-origin convention; not a new calibration
  if t != 0.0 or not (0 < gap <= 60 and 0 <= v <= 30 and 0 <= ego <= 15):
    return 'bad_value', None
  if not (0 < sx <= min(2., gap * .2) and 0 < sy <= .5 and 0 < sv <= 1.):
    return 'uncertain', None
  if len(m.position.x) != 33 or len(m.position.y) != 33:
    return 'bad_path', None
  xs, ys = list(m.position.x), list(m.position.y)
  if (not all(map(math.isfinite, xs + ys)) or not xs[0] <= gap <= xs[-1]
      or any(a >= b for a, b in zip(xs, xs[1:]))):
    return 'bad_path', None
  i = max(1, bisect_left(xs, gap))
  center = ys[i-1] + (ys[i] - ys[i-1]) * (gap - xs[i-1]) / (xs[i] - xs[i-1])
  if abs(y - center) + 2 * sy > 1.1:
    return 'off_path', None
  return None, Observation(gap, v - ego, ego)


def _decode(raw):
  if type(raw) is not bytes or not 0 < len(raw) <= 1_048_576 or len(raw) % 8:
    return 'malformed', None, None
  try:
    with log.Event.from_bytes(raw, traversal_limit_in_words=262144) as event:
      if event.which() != 'modelV2':
        return 'wrong_topic', None, None
      stamp = (event.modelV2.frameId, event.modelV2.timestampEof, event.logMonoTime)
      reason, obs = _extract(event)
      return reason, stamp, obs
  except (capnp.KjException, ValueError, IndexError):
    return 'malformed', None, None


def _forecast(obs):
  """Return the next point in a 50 ms virtual trajectory, not pedal commands."""
  gap, relative, speed = obs
  if speed == 0.:
    return 0., 0.
  dt = .05
  error = gap - (5. + 1.7 * speed)
  change = max(-2., min(1., .36 * error + .85 * relative))
  limit = 20. / 3.6
  if speed > limit:
    change = min(change, -min(1., (speed - limit) / dt))
  else:
    change = min(change, (limit - speed) / dt)
  predicted = max(0., speed + dt * change)
  if gap < 5.35 and predicted < .18 and relative <= .05:
    predicted = max(0., speed - 2 * dt)
  return predicted, (predicted - speed) / dt


def replay(clip):
  """Return one diagnostic record per archived event. Null is not zero acceleration."""
  if type(clip) not in (list, tuple) or len(clip) > 12000:
    raise ValueError('bounded clips only')
  output = []
  last = prior = None
  count = 0
  ended = stopped = False
  for raw in clip:
    reason, stamp, obs = _decode(raw)
    row = dict(frame=stamp[0] if stamp else None, status=None, gap_m=None, relative_mps=None,
               ego_kph=None, next_kph=None, sim_a_mps2=None)
    output.append(row)
    if ended:
      row['status'] = 'ended'
      continue
    if not reason and last:
      elapsed = (stamp[1] - last[1]) * 1e-9
      if (stamp[0] != last[0] + 1 or not .025 <= elapsed <= .075 or not 0 < stamp[2] - last[2] <= 100_000_000):
        reason = 'sequence'
      elif (abs(obs.gap - prior.gap - prior.relative * elapsed) > 1. or
            abs(obs.relative - prior.relative) > 2. or abs(obs.speed - prior.speed) > 1.):
        reason = 'jump'
    if reason:
      row['status'] = reason
      ended = count >= 4
      last = prior = None
      count = 0
      continue
    last, prior = stamp, obs
    count += 1
    row.update(gap_m=round(obs.gap, 4), relative_mps=round(obs.relative, 4), ego_kph=round(obs.speed * 3.6, 4))
    if count < 4 or stopped:
      row['status'] = 'stop_latched' if stopped else 'confirming'
      continue
    speed, accel = _forecast(obs)
    stopped = speed == 0.
    state = 'stopped' if stopped else 'gain' if accel > .001 else 'ease' if accel < -.001 else 'hold'
    row.update(status=state, next_kph=round(speed * 3.6, 5), sim_a_mps2=round(accel, 5))
  return output
