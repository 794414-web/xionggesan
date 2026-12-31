"""Single-stream, read-only lane evidence. Not a lane-change input or a wire extension.

Keep a separate instance per producer and boot. Only a caller with independent
per-side evidence may annotate a producer time. A legacy datagram alone proves
receipt, not freshness. 'valid' only means a comparable diagnostic sample.
"""
from dataclasses import dataclass

from openpilot.selfdrive.experience.assistant.protocol import decode_object, integer, PacketRejected
from openpilot.selfdrive.experience.contracts import Observation, SourceStamp

SIDES = ('left', 'right')
KEYS = {'resp', 'port', 'index', 'left_lane', 'right_lane'}


@dataclass(frozen=True)
class LaneValue:
  raw: int
  origin: str


class LaneObserver:
  def __init__(self, source, epoch, *, ttl_ns, source_kind='unknown'):
    if not all(type(k) is str and k.strip() for k in (source, epoch)) or type(ttl_ns) is not int or ttl_ns <= 0:
      raise ValueError('explicit stream, epoch and positive diagnostic TTL required')
    self.empty = SourceStamp(source, source_kind, 'monotonic', None, epoch_id=epoch)
    self.ttl_ns = ttl_ns
    self._last_seq = self._last_rx = None
    self._latest = {}
    self._raw_times = {}

  def receive(self, raw, received_ns, *, epoch, domain='monotonic', evidence=None):
    """Evidence maps present sides to (RAW/CACHED/EXPIRED, source_ns or None).

    Packet index orders datagrams. Per-side raw acquisition times independently
    prevent a newer envelope from refreshing duplicated source data. Reject
    malformed packets atomically. No output is sent or injected into a service.
    """
    if epoch != self.empty.epoch_id or domain != self.empty.clock_domain:
      return 'clock_mismatch'
    if type(received_ns) is not int or received_ns < 0 or (self._last_rx is not None and received_ns < self._last_rx):
      return 'invalid_receipt'
    try:
      packet = decode_object(raw)
    except PacketRejected as error:
      return error.reason
    if packet.get('resp') == 'heartbeat':
      return 'heartbeat'
    if packet.get('resp') != 'lane' or packet.keys() - KEYS or not integer(packet.get('port'), 1, 65535):
      return 'not_lane_evidence'
    sides = [side for side in SIDES if side+'_lane' in packet]
    if evidence is None:
      evidence = {}
    if not sides or not isinstance(evidence, dict) or evidence.keys() - set(sides):
      return 'missing_side_or_evidence_mismatch'
    seq = packet.get('index')
    if 'index' in packet and not integer(seq):
      return 'invalid_sequence'
    if self._last_seq is not None:
      if seq is None:
        return 'missing_sequence'
      if seq <= self._last_seq:
        return 'duplicate_sequence' if seq == self._last_seq else 'regressed_sequence'
    next_values = {}
    for side in sides:
      code = packet[side+'_lane']
      if not integer(code, -1, 255):
        return 'invalid_code'
      meta = evidence.get(side, ('UNKNOWN', None))
      if not isinstance(meta, tuple) or len(meta) != 2:
        return 'invalid_metadata'
      origin, t = meta
      if origin not in ('RAW', 'CACHED', 'EXPIRED', 'UNKNOWN'):
        return 'invalid_origin'
      if t is not None:
        if type(t) is not int or not 0 < t <= received_ns:
          return 'invalid_source_time'
        if origin == 'RAW' and t <= self._raw_times.get(side, -1):
          return 'repeated_or_regressed_source'
      stamp = SourceStamp(self.empty.source_id, self.empty.source_kind, domain, t, received_ns, seq, epoch)
      next_values[side] = (LaneValue(code, origin), stamp)
    self._latest.update(next_values)
    for side, (value, stamp) in next_values.items():
      if value.origin == 'RAW' and stamp.source_time_ns is not None:
        self._raw_times[side] = stamp.source_time_ns
    self._last_seq, self._last_rx = seq, received_ns
    return 'accepted'

  def _side(self, side, now_ns):
    if side not in self._latest:
      return Observation(None, False, 'unseen', self.empty)
    value, stamp = self._latest[side]
    t = stamp.source_time_ns
    if type(now_ns) is not int or now_ns < stamp.received_mono_ns:
      reason = 'clock_regressed'
    elif value.raw not in (0, 1):
      reason = 'unknown_code'
    elif value.origin in ('CACHED', 'EXPIRED'):
      reason = value.origin.lower()
    elif t is None:
      reason = 'producer_time_missing'
    elif value.origin != 'RAW' or stamp.source_kind == 'unknown':
      reason = 'origin_unknown'
    elif now_ns - t >= self.ttl_ns:
      reason = 'stale'
    else:
      reason = 'fresh'
    return Observation(value, reason == 'fresh', reason, stamp)

  def snapshot(self, now_ns):
    return {side: self._side(side, now_ns) for side in SIDES}
