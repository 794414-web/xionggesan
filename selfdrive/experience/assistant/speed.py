"""Outbound assistant telemetry only. Never substitute an unavailable speed with zero."""
from dataclasses import dataclass

from openpilot.selfdrive.experience.assistant.protocol import finite

# Match SubMaster's ten periods at carState's 100 Hz, but bound the source
# age at serialization too: a stalled polling loop can leave alive=True.
MAX_AGE_NS = 100_000_000


def _kph(value):
  if not finite(value) or value < 0:
    return None
  kph = value * 3.6
  return kph if finite(kph) else None


@dataclass(frozen=True)
class AssistantSpeed:
  """One subscriber's immutable sample; both timestamps use local monotonic ns."""
  source_ns: int = 0
  cluster_kph: int | None = None
  ego_kph: float | None = None
  reason: str | None = None

  @classmethod
  def capture(cls, sm, now_ns):
    if not sm.alive.get('carState'):
      return cls(reason='not_alive')
    cs = sm['carState']
    if not hasattr(cs, 'canTimeout') or not hasattr(cs, 'canValid'):
      return cls(reason='can_unknown')
    if cs.canTimeout:
      return cls(reason='can_timeout')
    if not cs.canValid:
      return cls(reason='can_invalid')
    if not sm.valid.get('carState'):
      return cls(reason='invalid')
    source_ns = sm.logMonoTime.get('carState')
    if type(source_ns) is not int or source_ns <= 0:
      return cls(reason='no_timestamp')
    if source_ns > now_ns:
      return cls(reason='future')
    cluster = _kph(getattr(cs, 'vEgoCluster', None))
    if cluster is None:
      return cls(reason='invalid_cluster')
    ego = _kph(getattr(cs, 'vEgo', None))
    return cls(source_ns, int(cluster + 0.5), round(ego, 1) if ego is not None else None)

  def fields(self, onroad, now_ns, *, navigation=False):
    reason = self.reason if onroad else 'offroad'
    if not reason:
      if self.cluster_kph is None:
        reason = 'unseen'
      elif now_ns < self.source_ns:
        reason = 'future'
      elif now_ns - self.source_ns >= MAX_AGE_NS:
        reason = 'stale'
    if reason:
      return {'v_ego_valid': False, 'v_ego_reason': reason}

    fields = {'v_ego_valid': True, 'v_ego_kph': self.cluster_kph}
    if navigation and self.ego_kph is not None:
      fields['vego'] = self.ego_kph
    return fields
