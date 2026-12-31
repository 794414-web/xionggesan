"""NETA authorization shared by 0x08E and 0x193 (no hardware or IPC imports).

These are fail-closed software checks, not a replacement for panda safety.
Timestamps must be accepted CANParser source monotonic nanoseconds, never a
cache-read time or a file modification time. Unavailable evidence denies control.
"""
from dataclasses import dataclass
import math

RX_MAX_AGE_NS = 200_000_000
TEMPLATE_MAX_AGE_NS = 300_000_000
REQUIRED_PT = (0x0B1, 0x0B2, 0x0C5, 0x0E3, 0x0E5, 0x12B, 0x12D)

# Driver set speed, not a floor on measured speed or a planner stop target.
MIN_CRUISE_KPH = 30
MAX_CRUISE_KPH = 136


def fresh(stamp, now, max_age=RX_MAX_AGE_NS):
  return (isinstance(stamp, int) and not isinstance(stamp, bool)
          and isinstance(now, int) and stamp > 0 and 0 <= now - stamp <= max_age)


def finite(value):
  try:
    return math.isfinite(float(value))
  except (TypeError, ValueError, OverflowError):
    return False


# Mirror the conservative part of safety_neta.h's AngleSteeringLimits table.
# The panda limiter runs per 100 Hz control frame, adds one raw 0.1-degree count,
# and uses min(recent vehicle speed) - 1 m/s. Use current speed + 2 m/s and
# omit panda's positive count allowance so the Python request cannot lead it.
STEER_RATE_SPEED_MPS = (0.0, 5.0, 15.0)
STEER_RATE_UP_DEG_PER_FRAME = (5.0, 0.8, 0.15)
STEER_RATE_DOWN_DEG_PER_FRAME = (5.0, 3.5, 0.4)
STEER_RATE_SPEED_GUARD_MPS = 2.0


def _interpolate_rate(speed_mps, rates):
  speed = max(0.0, float(speed_mps))
  if speed <= STEER_RATE_SPEED_MPS[0]:
    return rates[0]
  for idx in range(1, len(STEER_RATE_SPEED_MPS)):
    upper = STEER_RATE_SPEED_MPS[idx]
    if speed <= upper:
      lower = STEER_RATE_SPEED_MPS[idx - 1]
      fraction = (speed - lower) / (upper - lower)
      return rates[idx - 1] + fraction * (rates[idx] - rates[idx - 1])
  return rates[-1]


def steer_rate_step_counts(speed_mps, direction):
  """Conservative max 0.1-degree counts per 100 Hz frame; invalid speed denies."""
  if not finite(speed_mps) or float(speed_mps) < 0.0 or direction not in ('up', 'down'):
    return 0
  guarded_speed = float(speed_mps) + STEER_RATE_SPEED_GUARD_MPS
  rates = STEER_RATE_UP_DEG_PER_FRAME if direction == 'up' else STEER_RATE_DOWN_DEG_PER_FRAME
  return max(0, int(math.floor(_interpolate_rate(guarded_speed, rates) * 10.0 + 1e-9)))


def limit_steer_angle_to_safety(target_deg, measured_deg, previous_deg, speed_mps):
  """Quantize and constrain one 08E angle to both feedback and prior command.

  Returns an on-wire 0.1-degree float, or None if inputs are invalid / the two
  safety intervals do not overlap. None instructs the controller to release for
  one cycle so panda can rebase its rate window to the measured angle.
  """
  if not all(finite(v) for v in (target_deg, measured_deg, speed_mps)):
    return None
  if float(speed_mps) < 0.0:
    return None
  if previous_deg is None:
    previous_deg = measured_deg
  if not finite(previous_deg):
    return None

  # The CAN encoding uses 0.1-degree counts. Round in that exact unit before
  # comparing; code and panda must reason about the bytes actually transmitted.
  target = int(round(float(target_deg) * 10.0))
  measured = int(round(float(measured_deg) * 10.0))
  previous = int(round(float(previous_deg) * 10.0))
  up = steer_rate_step_counts(speed_mps, 'up')
  down = steer_rate_step_counts(speed_mps, 'down')
  # The up table applies when moving away from zero; the down table applies
  # toward zero. At zero use the smaller up step on either side. A fixed
  # positive/negative step would be too permissive for negative steering.
  def bounds(anchor):
    low = anchor - (down if anchor > 0 else up)
    high = anchor + (up if anchor >= 0 else down)
    return low, high

  measured_low, measured_high = bounds(measured)
  previous_low, previous_high = bounds(previous)
  low = max(measured_low, previous_low, -3550)
  high = min(measured_high, previous_high, 3550)
  if low > high:
    return None
  return min(high, max(low, target)) / 10.0


def command_is_fresh(sm, now_ns):
  """Require a valid, alive and recent producer event, not just cached values."""
  return (bool(getattr(sm, 'valid', {}).get('carControl', False))
          and bool(getattr(sm, 'alive', {}).get('carControl', False))
          and fresh(getattr(sm, 'logMonoTime', {}).get('carControl'), now_ns))


def parser_metadata(pt_cp, cam_cp):
  """Copy per-message timestamps plus raw OEM templates from the CAM parser.

  Only accepted_raw_frames is usable: raw_frames is filled before validation
  in this fork. Source timestamps are never refreshed by reading the cache.
  """
  times = {}
  for cp, bus in ((pt_cp, 0), (cam_cp, 2)):
    for address, fields in getattr(cp, 'ts_nanos', {}).items():
      expected = 16 if address in (0x08E, 0x12D) else 64 if address == 0x193 else 8
      accepted = getattr(cp, 'accepted_raw_frames', {}).get(address, b'')
      if isinstance(address, int) and fields and len(accepted) == expected:
        times[(bus, address)] = min(fields.values())
  frames = {}
  for address in (0x08E, 0x193):
    raw = getattr(cam_cp, 'accepted_raw_frames', {}).get(address)
    expected = 16 if address == 0x08E else 64
    if raw is not None and len(raw) == expected:
      fields = getattr(cam_cp, 'vl', {}).get(address, {})
      if all('STOCK_B%d' % i in fields for i in range(expected)):
        parsed = bytes(int(fields['STOCK_B%d' % i]) & 0xFF for i in range(expected))
        if bytes(raw) != parsed:
          continue
      frames[address] = bytes(raw)
  return times, frames


@dataclass(frozen=True)
class Authorization:
  lateral: bool = False
  longitudinal: bool = False
  reason: str = 'not_initialized'


class ControlGuard:
  """A failed input/override requires an inactive cycle then a new enable edge."""
  def __init__(self):
    self._prev = [False, False]
    self._off_seen = [False, False]
    self._armed = [False, False]

  def disarm_all(self):
    """Mirror Panda's shared 0x193 neutral-cancel by requiring fresh off edges."""
    self._armed = [False, False]
    self._off_seen = [False, False]

  def update(self, CC, CS, CP, CAN, now_ns):
    out = CS.out
    cruise = getattr(out, 'cruiseState', None)
    times = getattr(CS, '_neta_rx_times', {})
    frames = getattr(CS, '_neta_cam_frames', {})
    requested = [bool(getattr(CC, 'enabled', False) and getattr(CC, 'latActive', False)),
                 bool(getattr(CC, 'enabled', False) and getattr(CC, 'longActive', False))]
    reason = ''
    if (getattr(CAN, 'ECAN', -1), getattr(CAN, 'CAM', -1)) != (0, 2):
      reason = 'unsupported_bus_mapping'
    elif not bool(getattr(CS, '_neta_command_valid', False)):
      reason = 'command_stale_or_invalid'
    elif not getattr(out, 'canValid', False) or getattr(out, 'canTimeout', True):
      reason = 'can_invalid'
    elif not all(fresh(times.get((0, addr)), now_ns) for addr in REQUIRED_PT):
      reason = 'rx_stale'
    elif not all(fresh(times.get((2, addr)), now_ns, TEMPLATE_MAX_AGE_NS)
                 and len(frames.get(addr, b'')) == size for addr, size in ((0x08E, 16), (0x193, 64))):
      reason = 'template_stale'
    elif str(getattr(out, 'gearShifter', 'unknown')) != 'drive':
      reason = 'not_drive'
    elif (getattr(out, 'brakePressed', True) or getattr(out, 'gasPressed', True)
          or getattr(out, 'parkingBrake', True) or getattr(cruise, 'idbEPBActive', True)):
      reason = 'driver_override'
    elif not all(finite(getattr(out, field, None))
                 for field in ('vEgo', 'steeringAngleDeg', 'steeringAngleOffsetDeg')):
      reason = 'nonfinite_state'
    elif not all(finite(getattr(getattr(CC, 'actuators', None), field, None))
                 for field in ('accel', 'steeringAngleDeg')):
      reason = 'nonfinite_command'
    eligible = [not reason and abs(float(out.steeringAngleDeg)) <= 355
                and bool(getattr(cruise, 'epsAvailable', False))
                and not bool(getattr(out, 'steerFaultTemporary', True) or getattr(out, 'steerFaultPermanent', True)
                             or getattr(out, 'steeringPressed', True)),
                not reason and bool(getattr(CP, 'openpilotLongitudinalControl', False))
                and bool(getattr(CS, 'acc_enabled', False))]
    for axis in range(2):
      if not requested[axis]:
        self._off_seen[axis] = True
        self._armed[axis] = False
      elif not eligible[axis]:
        self._armed[axis] = False
        self._off_seen[axis] = False
      elif not self._prev[axis] and self._off_seen[axis]:
        self._armed[axis] = True
        self._off_seen[axis] = False
      self._prev[axis] = requested[axis]
    return Authorization(self._armed[0] and bool(eligible[0]),
                         self._armed[1] and bool(eligible[1]),
                         reason or ('authorized' if any(self._armed) else 'await_enable_edge'))


def clear_aeb_08e(data):
  """Clear all known authored AEB/EPB request fields, preserving unrelated bits."""
  if len(data) != 16:
    raise ValueError('0x08E must be 16 bytes')
  f = bytearray(data)
  f[5] &= ~0xC0  # ACC EPB request
  f[9] &= 0x01   # AEB hold/full/partial/DBS/prefill/jerk request
  f[10] = 127    # AEB target 0 m/s2
  f[12] &= ~0x60 # AEB jerk level
  return bytes(f)


def control_type_08e(lat_req, long_req):
  """Return the OEM lateral-type nibble required by the request combination."""
  return 3 if long_req else (2 if lat_req else 0)


def set_control_type_08e(data, lat_req, long_req):
  """Encode the lateral-type nibble from the two actual request bits.

  Type 2 means lateral-only; type 3 means a longitudinal request.
  The panda TX hook independently checks this relation on every 0x08E frame.
  """
  if len(data) != 16:
    raise ValueError('0x08E must be 16 bytes')
  f = bytearray(data)
  f[1] = (f[1] & ~0x78) | (control_type_08e(lat_req, long_req) << 3)
  return bytes(f)


def clear_longitudinal_08e(data):
  """Neutralize longitudinal fields while preserving a valid lateral-only type."""
  f = bytearray(clear_aeb_08e(data))
  f[12] &= ~0x1F  # type, DecToStop, DriveOff
  f[13] = 1023 >> 3
  f[14] = (f[14] & 0x0F) | ((1023 & 7) << 5)
  f = bytearray(set_control_type_08e(f, bool(f[0] & 0x01), False))
  return bytes(f)


def configured_cruise_kph(kph):
  # Map old 20..29 settings to 30, not the higher fallback (60).
  # Unset/invalid inputs must not become set speeds.
  if 20 <= kph <= MAX_CRUISE_KPH:
    return max(MIN_CRUISE_KPH, kph)
  return None


def valid_193_target_kph(target):
  return not isinstance(target, bool) and finite(target) and MIN_CRUISE_KPH <= float(target) <= MAX_CRUISE_KPH


def requires_full_rearm_after_193_cancel(send_193, was_active, long_authorized):
  return bool(send_193 and was_active and not long_authorized)


def build_193_bytes(stock, active, set_speed_kph=0, handshake=False):
  """Only change ACC state, speed and target-valid bit; preserve all other bits.

  b6.bit6 is part of AEB_SystemStatus in the DBC, NOT a proven enable bit.
  A handshake is neutral (state 6, no speed/validity), never active output.
  """
  if len(stock) != 64:
    raise ValueError('0x193 must be 64 bytes')
  if active and not valid_193_target_kph(set_speed_kph):
    active = False
  f = bytearray(stock)
  f[3] = (f[3] & 0xF8) | (6 if active and handshake else 2 if active else 0)
  f[4] = int(set_speed_kph) if active and not handshake else 0
  f[6] = (f[6] & 0xFE) | int(active and not handshake)
  return bytes(f)
