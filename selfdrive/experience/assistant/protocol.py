"""Bounded, read-only decoding of the existing OP assistant UDP vocabulary.

Decoding does not authenticate a producer, send commands or infer source time.
The exact legacy heartbeat is deliberately supported without inventing a sequence.
"""
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import math

MAX_DATAGRAM_BYTES = 16384
ROLE_PORTS = {'discovery': 4210, 'heartbeat': 4211, 'lane': 4213,
              'navigation': 7706, 'status': 7705, 'configuration': 8889}
# JSON numbers arrive as Python ints/floats.  The public protocol accepts values
# representable as finite IEEE-754 binary64 without narrowing normal application
# fields or allowing a conversion OverflowError to escape the rejection boundary.
BINARY64_MAX = 1.7976931348623157e308
BINARY64_MAX_INT = int(BINARY64_MAX)
CONTROL_FIELDS = frozenset(('cmd', 'ctrl', 'carrotCmd', 'carrotArg', 'blinker', 'echo_cmd',
                            'shell', 'command', 'TURN', 'OVERTAKE', 'LANECHANGE'))


class PacketRejected(ValueError):
  def __init__(self, reason):
    self.reason = reason
    super().__init__(reason)


def _unique_object(pairs):
  result = {}
  for key, value in pairs:
    if key in result:
      raise PacketRejected('duplicate_json_key')
    result[key] = value
  return result


def decode_object(raw):
  if not isinstance(raw, bytes) or not raw or len(raw) > MAX_DATAGRAM_BYTES:
    raise PacketRejected('empty_or_oversized_datagram')
  def nonfinite(_):
    raise PacketRejected('nonfinite_json')
  try:
    result = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object, parse_constant=nonfinite)
  except PacketRejected:
    raise
  except (ValueError, UnicodeError, RecursionError):
    raise PacketRejected('malformed_json') from None
  if not isinstance(result, dict):
    raise PacketRejected('json_object_required')
  return result


def integer(value, minimum=0, maximum=2**31-1):
  return type(value) is int and minimum <= value <= maximum


def finite(value):
  # bool is an int subclass but is not a numeric protocol measurement.
  if type(value) is int:
    return -BINARY64_MAX_INT <= value <= BINARY64_MAX_INT
  if type(value) is float:
    return math.isfinite(value)
  return False


def _port(value):
  return integer(value, 1, 65535)


def _ip(value):
  try:
    return isinstance(value, str) and ipaddress.ip_address(value).version == 4
  except ValueError:
    return False


def _only(payload, required, optional=()):
  if not set(required) <= payload.keys() or payload.keys() - set(required) - set(optional):
    raise PacketRejected('unexpected_packet_fields')


def _legacy_heartbeat(payload, lane=False):
  _only(payload, ('resp', 'device', 'ip', 'port'), ('index',))
  devices = ('app',) if lane else ('overtake', 'navi')
  if (payload['resp'] != 'heartbeat' or payload['device'] not in devices
      or not _ip(payload['ip']) or not _port(payload['port'])):
    raise PacketRejected('invalid_heartbeat')
  return {'device': payload['device'], 'source_time_available': False}


def _lane(payload):
  if payload.get('resp') == 'heartbeat':
    return 'lane_heartbeat', _legacy_heartbeat(payload, lane=True)
  _only(payload, ('resp', 'port', 'left_lane', 'right_lane'), ('index', 'source'))
  if (payload['resp'] != 'lane' or not _port(payload['port'])
      or not all(integer(payload[k], 0, 255) for k in ('left_lane', 'right_lane'))):
    raise PacketRejected('invalid_lane')
  return 'lane', {'left_lane': payload['left_lane'], 'right_lane': payload['right_lane'],
                  'content_origin': 'unverified', 'source_time_available': False}


def _discovery(payload):
  _only(payload, ('cmd', 'index', 'ip', 'port'),
        ('device', 'device_id', 'version', 'board', 'registered', 'detect_side'))
  if payload['cmd'] != 'getinfo' or not integer(payload['index']) or not _ip(payload['ip']) or not _port(payload['port']):
    raise PacketRejected('invalid_discovery')
  return {'request_index': payload['index'], 'response': payload.get('device') == 'op'}


# Status observations retain only these small non-sensitive fields, even when the
# original OP message contains additional scalar telemetry. No raw packet is logged.
def _status(payload):
  if (payload.get('device') != 'op' or type(payload.get('IsOnroad')) is not bool
      or ('engaged' in payload and type(payload['engaged']) is not bool)):
    raise PacketRejected('invalid_status')
  for key, value in payload.items():
    if key in CONTROL_FIELDS or isinstance(value, (dict, list)):
      raise PacketRejected('status_is_not_command_or_container')
    if isinstance(value, str) and len(value) > 512:
      raise PacketRejected('oversized_status_field')
    if type(value) in (int, float) and not finite(value):
      raise PacketRejected('nonfinite_status')
  return {key: payload[key] for key in ('IsOnroad', 'engaged') if key in payload}


@dataclass(frozen=True)
class DecodedPacket:
  role: str
  kind: str
  summary: dict
  sequence: int | None
  source_kind_override: str | None
  sha256: str


def decode_packet(role, raw):
  if role not in ROLE_PORTS or role == 'configuration':
    raise PacketRejected('unsupported_datagram_role')
  payload = decode_object(raw)
  # Simulation is an explicit content claim, never a claim to native/vehicle truth.
  source = str(payload.get('source', '')).lower()
  synthetic = any(word in source for word in ('模拟', 'synthetic', 'mock', 'simulation'))
  if payload.get('resp') == 'sr_data':
    raise PacketRejected('synthetic_sr_not_supported' if synthetic else 'sr_not_supported')
  if payload.keys() & (CONTROL_FIELDS - ({'cmd'} if role == 'discovery' else set())):
    raise PacketRejected('control_packet_not_supported')
  sequence = payload.get('index', payload.get('carrotIndex'))
  if sequence is not None and not integer(sequence):
    raise PacketRejected('invalid_sequence')
  kind = role
  if role == 'heartbeat':
    summary = _legacy_heartbeat(payload)
  elif role == 'lane':
    kind, summary = _lane(payload)
  elif role == 'discovery':
    summary = _discovery(payload)
  elif role == 'status':
    summary = _status(payload)
  else:
    from openpilot.selfdrive.experience.navigation.tbt import parse_tbt
    summary = parse_tbt(payload).as_dict()
  override = 'synthetic' if synthetic else 'historical_replay' if source in ('historical_replay','replay') else None
  return DecodedPacket(role, kind, summary, sequence, override, hashlib.sha256(raw).hexdigest())


def status_reply_bytes(value):
  """Only serialize the existing minimal read-only OP status, never arbitrary data."""
  if not isinstance(value, dict):
    raise PacketRejected('status_object_required')
  _only(value, ('device', 'IsOnroad', 'engaged'), ('ip', 'port'))
  _status(value)
  if 'ip' in value and not _ip(value['ip']):
    raise PacketRejected('invalid_status_address')
  if 'port' in value and not _port(value['port']):
    raise PacketRejected('invalid_status_port')
  return json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')
