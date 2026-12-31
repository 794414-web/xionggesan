"""Small stdlib-only helpers for NETA observation; no messaging or device imports."""
import json
import math
from pathlib import Path

if __package__:
  from .can_inventory_live import classify_src
else:
  from can_inventory_live import classify_src

# Q8B C++ MessageBuilder uses CLOCK_BOOTTIME; Python and SubMaster.recv_time
# use monotonic. These clocks may no longer agree after suspend.
BOOT_TOPICS = {'can', 'sendcan', 'pandaStates'}


def get(obj, name, default=None):
  try:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name)
  except Exception:  # capnp readers can raise on fields absent in an older schema
    return default


def number(value):
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    return None
  try:
    return float(value) if math.isfinite(value) else None
  except (ValueError, OverflowError):
    return None


def integer(value):
  n = number(value)
  return int(value) if n is not None and n.is_integer() else None


def boolean(value):
  return value if isinstance(value, bool) else None


def rounded(value, places=3):
  n = number(value)
  return round(n, places) if n is not None else None


def age(now, then):
  n, t = number(now), number(then)
  return n - t if n is not None and t is not None and n >= t else None


def event_age(service, ns, now, boot):
  # Older callers with one synthetic clock can omit boot.
  clock = boot if boot is not None and service in BOOT_TOPICS else now
  return age(clock, ns * 1e-9) if ns is not None else None


def fresh(meta, limit=0.2):
  return (meta.get('seen') is True and meta.get('valid') is True and meta.get('alive') is True
          and all(number(meta.get(k)) is not None and 0 <= meta[k] <= limit
                  for k in ('source_age_s', 'receive_age_s')))


def json_line(row):
  """Fail on non-finite values rather than silently emit non-standard JSON."""
  return json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'


def open_new(path):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  return path.open('x', encoding='utf-8', newline='\n')


class ServiceCache:
  """Cache payloads only on actual SubMaster updates, not zero-filled readers.

  receive_monotonic_s is SubMaster's receive time (or local ingestion time if the
  API lacks it). logMonoTime is the event's source clock in ns, not UTC.
  """
  def __init__(self, services):
    self.services = tuple(services)
    self.data = {}
    self.times = {}
    self.updated = set()

  def ingest(self, sm, now):
    for service in self.services:
      if get(get(sm, 'updated', {}), service) is not True:
        continue
      self.data[service] = sm[service]
      mono = integer(get(get(sm, 'logMonoTime', {}), service))
      recv = number(get(get(sm, 'recv_time', {}), service))
      self.times[service] = {
        'logMonoTime': mono if mono is not None and mono > 0 else None,
        'receive_monotonic_s': recv if recv is not None and recv > 0 else now,
        'receive_time_source': 'SubMaster.recv_time' if recv is not None and recv > 0 else 'recorder.monotonic',
      }
      self.updated.add(service)

  def metadata(self, sm, now, *, boot=None):
    result = {}
    for service in self.services:
      seen = service in self.times
      times = self.times.get(service, {})
      mono = times.get('logMonoTime')
      result[service] = {
        **times, 'seen': seen, 'updated': service in self.updated,
        'valid': boolean(get(get(sm, 'valid', {}), service)) if seen else None,
        'alive': boolean(get(get(sm, 'alive', {}), service)) if seen else None,
        'receive_age_s': age(now, times.get('receive_monotonic_s')),
        'source_age_s': event_age(service, mono, now, boot),
      }
    return result


CAN_IDS = (0x08E, 0x193, 0x0B1, 0x0B2, 0x15B)
CAN_LENGTHS = {0x08E: 16, 0x193: 64, 0x0B1: 8, 0x0B2: 8, 0x15B: 8}
ACCEL_K = 0.0106875


def decode_frame(address, dat):
  """Decoded observer fields follow the current CP byte codec, not a safety verdict."""
  if len(dat) != CAN_LENGTHS.get(address):
    return {'status': 'invalid_length'}
  if address == 0x08E:
    enc = (dat[13] << 3) | (dat[14] >> 5)
    mode, bit = dat[12] & 7, bool(dat[14] & 0x10)
    # Only 0/0 and 1/1 are defined by this controller. This describes the
    # bytes, not authorization, recency or ECU acceptance.
    requested = bit if mode == int(bit) else None
    # The angle field may be inherited from the template when lateral is off.
    # NETA control_type_08e: 3 also occurs for longitudinal-only requests.
    field = (((dat[3] & 0x3F) << 8 | dat[4]) - 7200) / 10
    lateral, kind = bool(dat[0] & 1), (dat[1] >> 3) & 15
    consistent = requested is not None and kind == (3 if requested else 2 if lateral else 0)
    return {
      'status': 'decoded', 'angle_field_deg': field,
      'angle_cmd_deg': field if consistent and lateral and abs(field) <= 720 else None,
      'accel_cmd_mps2': round((enc - 1023) * ACCEL_K, 6), 'accel_enc': enc,
      'lat_req': lateral, 'lateral_type_raw': kind, 'lat_requested': lateral if consistent else None,
      'long_type_raw': mode, 'long_requested': requested, 'dec_to_stop': bool(dat[12] & 8),
      'drive_off': bool(dat[12] & 0x10), 'accel_req': bit,
      'counter': dat[6] & 0xF, 'checksum_raw': dat[7],
      'aeb_partial': bool(dat[9] & 8), 'aeb_full': bool(dat[9] & 4),
      'aeb_prefill': bool(dat[9] & 0x40), 'aeb_decel_raw': dat[10],
      'b0': dat[0], 'b1': dat[1], 'b9': dat[9], 'b12': dat[12], 'b14': dat[14],
    }
  if address == 0x193:
    return {'status': 'decoded', 'acc_state_raw': dat[3] & 7, 'set_speed_kph_raw': dat[4],
            'target_valid': bool(dat[6] & 1), 'b3': dat[3], 'b4': dat[4], 'b6': dat[6], 'b20': dat[20]}
  if address == 0x0B1:
    return {'status': 'decoded', 'angle_deg': round(((dat[2] << 8) | dat[3]) * 0.0345 - 780, 3),
            'angle_valid_bit': dat[1] & 1, 'calibrated_bit': (dat[1] >> 2) & 1,
            'torque': round(dat[0] * 0.1627 - 20.5002, 4)}
  if address == 0x0B2:
    return {'status': 'decoded', 'bytes': list(dat), 'available': bool(dat[0] & 1), 'active': bool(dat[0] & 2),
            'adas_abort': dat[1] >> 4, 'pa_abort': dat[4] >> 4, 'counter': dat[6] & 15}
  return {'status': 'raw', 'bytes': list(dat)}


def frame_key(service, bus, address):
  return '%s:%d:%03X' % (service, bus, address)


class CanCache:
  """Selected frames received by this subscriber; no send or device operations.

  A frame's logMonoTime is the containing event's timestamp. busTime_raw is
  retained if exposed by the schema, without guessing its tick units. This is
  not a lossless bus logger: SubMaster conflation may skip whole events.
  """
  def __init__(self):
    self.last = {}
    self.pending = []
    self.malformed = 0

  def ingest(self, sm, services, now):
    metadata = services.metadata(sm, now)
    for service in ('sendcan', 'can'):
      if get(get(sm, 'updated', {}), service) is not True:
        continue
      meta = metadata[service]
      for index, c in enumerate(services.data.get(service, ())):
        address, src = integer(get(c, 'address')), integer(get(c, 'src'))
        if address not in CAN_IDS:
          continue
        if src is None or not 0 <= src <= 255:
          self.malformed += 1
          continue
        try:
          dat = bytes(get(c, 'dat'))
        except (TypeError, ValueError, OverflowError):
          self.malformed += 1
          continue
        bus, kind = (src, 'PUBLISHED') if service == 'sendcan' else classify_src(src)
        frame = {
          'service': service, 'address': address, 'bus': bus, 'src': src, 'kind': kind,
          'is_echo': kind == 'RETURNED', 'event_index': index, 'raw': dat.hex(), 'length': len(dat),
          'length_valid': len(dat) == CAN_LENGTHS[address],
          'logMonoTime': meta.get('logMonoTime'),
          'receive_monotonic_s': meta.get('receive_monotonic_s'),
          'busTime_raw': integer(get(c, 'busTime')),
          'timestamp_source': 'event.logMonoTime (batch, not hardware timestamp)',
          'valid': meta['valid'], 'alive_at_receive': meta['alive'],
          'decoded': decode_frame(address, dat),
        }
        self.pending.append(frame)
        if kind in ('RX', 'PUBLISHED'):
          self.last[frame_key(service, frame['bus'], address)] = frame

  @staticmethod
  def timed(frame, now, *, boot=None):
    if frame is None:
      return None
    mono = frame['logMonoTime']
    return {**frame, 'receive_age_s': age(now, frame['receive_monotonic_s']),
            'source_age_s': event_age(frame['service'], mono, now, boot)}

  def latest(self, service, bus, address, now, *, boot=None):
    return self.timed(self.last.get(frame_key(service, bus, address)), now, boot=boot)

  def snapshot(self, now, *, boot=None):
    return {key: self.timed(frame, now, boot=boot) for key, frame in self.last.items()}

  def drain(self, now, *, boot=None):
    frames = [self.timed(frame, now, boot=boot) for frame in self.pending]
    self.pending.clear()
    return frames


def frame_fresh(frame, limit=0.2):
  return (frame is not None and frame.get('length_valid') is True and frame.get('valid') is True
          and frame.get('alive_at_receive') is True
          and all(number(frame.get(k)) is not None and 0 <= frame[k] <= limit
                  for k in ('source_age_s', 'receive_age_s')))
