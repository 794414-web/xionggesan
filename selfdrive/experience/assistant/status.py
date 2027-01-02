"""Thread-safe assistant layer state. Source age and receipt age stay independent."""
import copy
from collections import Counter
from dataclasses import asdict, replace
import threading
import time
import uuid

from openpilot.selfdrive.experience.contracts import SourceStamp, age_seconds
from openpilot.selfdrive.experience.assistant.protocol import ROLE_PORTS, SHARED_4211_BUCKETS, PacketRejected, decode_observation
from openpilot.selfdrive.experience.navigation.tbt import input_buckets

LAYER_TTL_NS = {'discovery': 5_000_000_000, 'configuration': 30_000_000_000,
                'heartbeat': 2_000_000_000, 'status': 2_000_000_000,
                'navigation': 3_000_000_000, 'lane': 3_000_000_000}


class AssistantStatus:
  """Small bounded diagnostic state; it never owns driving or navigation inputs.

  Unknown source time stays None even for a recently received legacy heartbeat.
  Explicit indexed/timed observations reject duplicates, regressions and incompatible
  epochs without moving freshness watermarks. Raw legacy repetitions have no source
  timestamp to renew; their receipt counts describe transport activity only.
  """
  def __init__(self, clock_ns=time.monotonic_ns, epoch_id=None, source_kind='unknown',
               clock_domain='monotonic', max_sources=32):
    self.clock_ns = clock_ns
    self.epoch_id = epoch_id or uuid.uuid4().hex
    self.source_kind = source_kind
    self.clock_domain = clock_domain
    # Validate the common vocabulary before accepting any state.
    SourceStamp('assistant', source_kind, clock_domain, None, epoch_id=self.epoch_id)
    if type(max_sources) is not int or not 1 <= max_sources <= 256:
      raise ValueError('max_sources must be1..256')
    self.max_sources = max_sources
    self._lock = threading.RLock()
    self._layers = {role: self._empty() for role in ROLE_PORTS}
    self._navigation_counts = Counter()
    self._shared_4211_counts = dict.fromkeys(SHARED_4211_BUCKETS, 0)
    self._watermarks = {}
    self._running = True

  @staticmethod
  def _empty():
    return {'received': 0, 'accepted': 0, 'sent': 0, 'dropped': Counter(),
            'last_received_ns': None, 'last_sent_ns': None, 'stamp': None,
            'summary': None, 'last_kind': None, 'last_error': None}

  def count_navigation_input(self, payload):
    # Separate from acceptance: a clear or a partial packet cannot advance a watermark here.
    with self._lock:
      if self._running:
        self._navigation_counts.update(input_buckets(payload))

  def reject(self, role, reason):
    with self._lock:
      if role in self._layers:
        layer = self._layers[role]
        layer['dropped'][reason] += 1
        layer['last_error'] = reason

  def observe(self, role, raw, peer='unknown', stamp=None):
    with self._lock:
      if role not in self._layers:
        raise ValueError('unknown assistant role')
      layer = self._layers[role]
      if not self._running:
        layer['received'] += 1
        self.reject(role, 'session_stopped')
        return None
      try:
        packet, bucket = decode_observation(role, raw)
      except PacketRejected as exc:
        layer['received'] += 1
        self.reject(role, exc.reason)
        return None
      if bucket is not None:
        # No heartbeat receipt, rejection, peer, clock, watermark or reply.
        self._shared_4211_counts[bucket] = min(self._shared_4211_counts[bucket] + 1, 2**63-1)
        return None
      layer['received'] += 1
      now = self.clock_ns()
      source_id = str(peer)[:96]
      if stamp is None:
        stamp = SourceStamp(source_id, self.source_kind, self.clock_domain, None,
                            now, packet.sequence, self.epoch_id)
      elif not isinstance(stamp, SourceStamp):
        self.reject(role, 'invalid_source_stamp')
        return None
      elif not isinstance(stamp.source_id, str):
        self.reject(role, 'invalid_source_identity')
        return None
      else:
        stamp = replace(stamp, source_id=stamp.source_id[:96])
      if packet.source_kind_override is not None:
        stamp = replace(stamp, source_kind=packet.source_kind_override)
      # Receiver records its own receipt time, never fabricates producer time.
      stamp = replace(stamp, received_mono_ns=now)
      if stamp.clock_domain != self.clock_domain or stamp.epoch_id != self.epoch_id:
        self.reject(role, 'source_clock_or_epoch_mismatch')
        return None
      if stamp.source_time_ns is not None and age_seconds(stamp, now, self.clock_domain, self.epoch_id) is None:
        self.reject(role, 'invalid_or_future_source_time')
        return None
      if stamp.source_time_ns is not None and now - stamp.source_time_ns >= LAYER_TTL_NS[role]:
        self.reject(role, 'source_stale')
        return None
      sequence = packet.sequence if stamp.sequence is None else stamp.sequence
      if sequence is not None and (type(sequence) is not int or sequence < 0):
        self.reject(role, 'invalid_sequence')
        return None
      key = (role, stamp.source_id, stamp.epoch_id)
      previous = self._watermarks.get(key)
      if previous is None and len(self._watermarks) >= self.max_sources:
        self.reject(role, 'source_capacity')
        return None
      if previous is not None:
        previous_sequence, previous_time = previous
        if sequence is not None and previous_sequence is not None and sequence <= previous_sequence:
          self.reject(role, 'duplicate_sequence' if sequence == previous_sequence else 'regressed_sequence')
          return None
        if stamp.source_time_ns is not None and previous_time is not None and stamp.source_time_ns <= previous_time:
          self.reject(role, 'duplicate_source_time' if stamp.source_time_ns == previous_time else 'regressed_source_time')
          return None
      self._watermarks[key] = (sequence if sequence is not None else (None if previous is None else previous[0]),
                               stamp.source_time_ns if stamp.source_time_ns is not None else (None if previous is None else previous[1]))
      layer.update(accepted=layer['accepted']+1, last_received_ns=now, stamp=replace(stamp, sequence=sequence),
                   summary=copy.deepcopy(packet.summary), last_kind=packet.kind, last_error=None)
      return packet

  def record_sent(self, role):
    """A successful send is not an acknowledgement or evidence of live reception."""
    with self._lock:
      if not self._running:
        return
      layer = self._layers[role]
      layer['sent'] += 1
      layer['last_sent_ns'] = self.clock_ns()

  def configuration_result(self, count, stamp):
    """Record an explicit read result supplied by its caller, never poll Params."""
    if type(count) is not int or count < 0 or count > 10000 or not isinstance(stamp, SourceStamp):
      raise ValueError('explicit configuration count and SourceStamp required')
    if stamp.clock_domain != self.clock_domain or stamp.epoch_id != self.epoch_id:
      raise ValueError('configuration stamp must use this session clock domain and epoch')
    with self._lock:
      if not self._running:
        return
      now = self.clock_ns()
      if stamp.source_time_ns is not None and age_seconds(stamp, now, self.clock_domain, self.epoch_id) is None:
        raise ValueError('configuration source time cannot be future or invalid')
      layer = self._layers['configuration']
      layer.update(received=layer['received']+1, accepted=layer['accepted']+1, last_received_ns=now,
        stamp=replace(stamp, received_mono_ns=now), summary={'item_count':count}, last_kind='configuration_read')

  def stop(self):
    with self._lock:
      self._running = False

  def snapshot(self):
    """Pure observation: polling does not update any timestamp/counter/watermark."""
    with self._lock:
      now = self.clock_ns()
      layers = {}
      for role, stored in self._layers.items():
        received = stored['last_received_ns']
        receipt_age = None if received is None or now < received else (now-received)*1e-9
        receipt_fresh = received is not None and receipt_age is not None and now-received < LAYER_TTL_NS[role]
        stamp = stored['stamp']
        source_age = None if stamp is None else age_seconds(stamp, now, self.clock_domain, self.epoch_id)
        clock_matches = (stamp is not None and stamp.clock_domain == self.clock_domain
                         and stamp.epoch_id == self.epoch_id)
        source_fresh = clock_matches and source_age is not None and source_age*1e9 < LAYER_TTL_NS[role]
        source_valid = bool(source_fresh)  # Producer clock contract; transport is reported separately.
        transport = ('stopped' if not self._running else 'fresh' if receipt_fresh else
                     'stale' if received is not None else 'sent_unconfirmed' if stored['sent'] else 'unseen')
        reason = ('session_stopped' if not self._running else 'source_stale' if source_age is not None and not source_fresh else
                  'transport_stale' if received is not None and not receipt_fresh else
                  'source_clock_or_epoch_mismatch' if stamp is not None and not clock_matches else
                  'producer_time_missing' if stamp is not None and source_age is None else
                  'navigation_producer_missing' if role == 'navigation' and received is None else
                  'no_packet_observed' if received is None else 'fresh')
        layers[role] = {'protocol_port':ROLE_PORTS[role], 'transport':transport, 'source_valid':source_valid,
          'reason':reason, 'received':stored['received'], 'accepted':stored['accepted'], 'sent':stored['sent'],
          'dropped':dict(stored['dropped']), 'last_error':stored['last_error'], 'receipt_age_s':receipt_age,
          'source_age_s':source_age, 'last_received_mono_ns':received,
          'last_sent_mono_ns':stored['last_sent_ns'], 'stamp':None if stamp is None else asdict(stamp),
          'kind':stored['last_kind'], 'summary':dict(stored['summary']) if self._running and receipt_fresh and stored['summary'] is not None else None,
          'identity_authenticated':False}
      layers["navigation"]["input_counts"] = dict(self._navigation_counts)
      layers["heartbeat"]["input_counts"] = dict(self._shared_4211_counts)
      return {'version':1, 'epoch_id':self.epoch_id, 'clock_domain':self.clock_domain,
              'observed_mono_ns':now, 'running':self._running, 'layers':layers}
