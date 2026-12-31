"""Assistant TBT data parser. No control commands, clock setting or route fetches."""
from dataclasses import asdict, dataclass

from openpilot.selfdrive.experience.assistant.protocol import PacketRejected, finite

INT_FIELDS = frozenset(('nRoadLimitSpeed', 'nTBTDist', 'nTBTTurnType', 'nTBTNextRoadWidth',
  'nTBTDistNext', 'nTBTTurnTypeNext', 'nGoPosDist', 'nGoPosTime', 'roadcate',
  'nSdiType', 'nSdiSpeedLimit', 'nSdiSection', 'nSdiDist', 'nSdiBlockType',
  'nSdiBlockSpeed', 'nSdiBlockDist', 'nSdiPlusType', 'nSdiPlusSpeedLimit',
  'nSdiPlusDist', 'nSdiPlusBlockType', 'nSdiPlusBlockSpeed', 'nSdiPlusBlockDist'))
NUMBER_FIELDS = frozenset(('vpPosPointLat', 'vpPosPointLon', 'nPosAngle', 'nPosSpeed',
                           'goalPosX', 'goalPosY'))
TEXT_FIELDS = frozenset(('szTBTMainText', 'szNearDirName', 'szFarDirName', 'szTBTMainTextNext',
                         'szPosRoadName', 'szGoalName', 'source'))


TURN_KEYS = frozenset(("nTBTTurnType", "nTBTDist"))
POSITION_KEYS = frozenset(("vpPosPointLat", "vpPosPointLon"))
NAV_INPUT_KEYS = TURN_KEYS | POSITION_KEYS | {"nRoadLimitSpeed", "nTBTTurnTypeNext", "nTBTDistNext"}
INPUT_BUCKETS = frozenset(("turn_missing", "turn_partial", "turn_clear", "turn_zero", "turn_positive",
                           "turn_invalid", "position_missing", "position_partial", "position_clear",
                           "position_invalid", "position_pair", "road_present", "road_missing"))


def position_state(lat, lon):
  if not (finite(lat) and finite(lon) and -90 < lat < 90 and -180 <= lon <= 180):
    return "position_invalid"
  # The legacy link uses zero for missing coordinates. Do not extrapolate from either sentinel.
  return "position_clear" if lat == 0 or lon == 0 else "position_pair"


def input_buckets(payload):
  """Field presence before schema/sequence checks. No paths, coordinates or free text."""
  if not TURN_KEYS.intersection(payload):
    turn = "turn_missing"
  elif not TURN_KEYS <= payload.keys():
    turn = "turn_partial"
  else:
    code, distance = payload["nTBTTurnType"], payload["nTBTDist"]
    if type(code) is not int or type(distance) is not int or not (-1 <= code <= 10_000_000 and 0 <= distance <= 10_000_000):
      turn = "turn_invalid"
    elif code == -1:
      turn = "turn_clear"
    else:
      turn = "turn_zero" if distance == 0 else "turn_positive"
  if not POSITION_KEYS.intersection(payload):
    position = "position_missing"
  elif not POSITION_KEYS <= payload.keys():
    position = "position_partial"
  else:
    position = position_state(payload["vpPosPointLat"], payload["vpPosPointLon"])
  return turn, position, "road_present" if "nRoadLimitSpeed" in payload else "road_missing"



@dataclass(frozen=True)
class NavigationObservation:
  distance_to_turn_m: int | None
  turn_type: int | None
  road_limit_raw: int | None
  latitude: float | None
  longitude: float | None
  datum: str = 'unknown'
  source_time_available: bool = False

  def as_dict(self):
    return asdict(self)


def parse_tbt(payload):
  """Parse the finite legacy TBT vocabulary, preserving units and unknown datum.

  nRoadLimitSpeed remains raw: CarrotServ's legacy encoding includes special
  values. A diagnostic parser must not silently reinterpret or publish them.
  """
  allowed = INT_FIELDS | NUMBER_FIELDS | TEXT_FIELDS | {'carrotIndex', 'index'}
  if payload.keys() - allowed:
    raise PacketRejected('unsupported_navigation_fields')
  if not {'nTBTDist', 'nTBTTurnType'} <= payload.keys():
    raise PacketRejected('navigation_producer_missing')
  for key in INT_FIELDS & payload.keys():
    value = payload[key]
    if type(value) is not int or not -1 <= value <= 10_000_000:
      raise PacketRejected('invalid_navigation_integer')
  for key in NUMBER_FIELDS & payload.keys():
    value = payload[key]
    if not finite(value):
      raise PacketRejected('invalid_navigation_number')
  for key in TEXT_FIELDS & payload.keys():
    if not isinstance(payload[key], str) or len(payload[key]) > 512:
      raise PacketRejected('invalid_navigation_text')
  if ('vpPosPointLat' in payload) != ('vpPosPointLon' in payload):
    raise PacketRejected('incomplete_navigation_position')
  lat, lon = payload.get('vpPosPointLat'), payload.get('vpPosPointLon')
  if lat is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
    raise PacketRejected('navigation_position_out_of_range')
  return NavigationObservation(payload['nTBTDist'], payload['nTBTTurnType'],
                               payload.get('nRoadLimitSpeed'), lat, lon)
