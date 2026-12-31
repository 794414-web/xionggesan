"""Read-only ACU/pose comparisons. No axis selection, calibration or control output."""
from dataclasses import dataclass, field
import math

from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.motion.vehicle_observations import yaw_rate_diagnostic


@dataclass(frozen=True)
class YawPair:
  reason: str
  frame: str
  delta_ns: int | None = None  # pose source time minus ACU source time
  acu_rad_s: float | None = None
  axis_minus_yaw_rad_s: tuple[float, float, float] | None = None
  fusion_eligible: bool = field(default=False, init=False)


def inspect_yaw_pair(*, acu: SourceStamp, pose: SourceStamp, now_ns: int, epoch: str,
                     max_age_ns: int, max_skew_ns: int, yaw: object, unit: str,
                     frame: str, xyz_rad_s: object, pose_valid: bool, bit: int | None,
                     polarity_known: bool, calibrated: bool | None) -> YawPair:
  """Compare each axis separately, without claiming that any axis represents yaw.

  Caller supplies original BOOTTIME acquisition stamps, not arrival/publication
  times, plus explicit inclusive diagnostic limits. `polarity_known` requires
  independent confirmation that bit 1 is valid. `pose_valid` covers the full
  axis measurement, not just the outer message. No extrapolation or hold-last.
  """
  if frame not in ('device', 'calibrated'):
    return YawPair('frame_unknown', 'unknown')
  if not isinstance(epoch, str) or not epoch.strip() or type(now_ns) is not int or now_ns <= 0:
    return YawPair('clock_unknown', frame)
  if any(type(limit) is not int or limit < 0 for limit in (max_age_ns, max_skew_ns)):
    return YawPair('limits_invalid', frame)

  for stamp in (acu, pose):
    if not isinstance(stamp, SourceStamp) or stamp.clock_domain != 'boottime' or stamp.epoch_id != epoch:
      return YawPair('clock_mismatch', frame)
    t = stamp.source_time_ns
    if type(t) is not int or not 0 < t <= now_ns:
      return YawPair('source_time_invalid', frame)
    if now_ns - t > max_age_ns:
      return YawPair('stale', frame)

  delta = pose.source_time_ns - acu.source_time_ns
  if abs(delta) > max_skew_ns:
    return YawPair('skew', frame, delta)
  if pose_valid is not True:
    return YawPair('pose_invalid', frame, delta)
  if not isinstance(xyz_rad_s, (tuple, list)) or len(xyz_rad_s) != 3:
    return YawPair('axes_missing', frame, delta)
  if any(type(v) not in (float, int) for v in xyz_rad_s):
    return YawPair('axes_invalid', frame, delta)

  view = yaw_rate_diagnostic(yaw, raw_unit=unit, dbc_valid_bit=bit,
                             validity_polarity_known=polarity_known is True, calibration_valid=calibrated)
  # A comparison is not evidence of mounting or physical axis alignment.
  rad = view.radians_per_second
  if rad is None or view.validity != 'valid':
    return YawPair(view.reason, frame, delta)
  if view.calibration_valid is not True:
    return YawPair('calibration_unconfirmed', frame, delta)
  try:
    x, y, z = xyz_rad_s
    differences = (x - rad, y - rad, z - rad)
  except OverflowError:
    return YawPair('axes_invalid', frame, delta)
  if not all(map(math.isfinite, differences)):
    return YawPair('axes_invalid', frame, delta)
  return YawPair('diagnostic_only', frame, delta, rad, differences)
