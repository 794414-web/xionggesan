"""Diagnostic views for vehicle inertial signals; never a control input.

The DBC-declared yaw unit is preserved alongside a separately converted view.
Validity-bit polarity, physical axis, calibration, and capture age are independent
facts. This module deliberately does not make a CAN signal fusion-eligible.
"""
from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass(frozen=True)
class YawRateDiagnostic:
  raw_value: float | None
  raw_unit: str | None
  radians_per_second: float | None
  dbc_valid_bit: int | None
  validity: str
  axis: str | None
  axis_status: str
  calibration_valid: bool | None
  source_time_ns: int | None
  source_age_s: float | None
  fusion_eligible: bool
  reason: str

  def as_dict(self) -> dict[str, Any]:
    return asdict(self)


def _finite_real(value: object) -> float | None:
  if type(value) not in (int, float):
    return None
  try:
    result = float(value)
  except (TypeError, ValueError, OverflowError):
    return None
  return result if math.isfinite(result) else None


def yaw_rate_diagnostic(raw_value: object, *, raw_unit: str | None = 'deg/s',
                        dbc_valid_bit: object = None,
                        validity_polarity_known: bool = False,
                        axis: str | None = None, axis_known: bool = False,
                        calibration_valid: bool | None = None,
                        source_time_ns: object = None,
                        now_boottime_ns: object = None,
                        source_epoch_id: str | None = None,
                        current_epoch_id: str | None = None) -> YawRateDiagnostic:
  """Return a labelled diagnostic conversion without asserting sensor truth.

  A rad/s value is produced only when the caller explicitly identifies the raw
  unit as the DBC-declared deg/s. Timestamp age is computed only for a supplied,
  positive, ordered BOOTTIME pair within the same explicit epoch. The return is
  always diagnostic-only regardless of apparently valid metadata.
  """
  raw = _finite_real(raw_value)
  unit = raw_unit if raw_unit in ('deg/s', 'rad/s') else None
  rad = None
  if raw is not None and unit == 'deg/s':
    rad = math.radians(raw)
  elif raw is not None and unit == 'rad/s':
    rad = raw

  bit = dbc_valid_bit if type(dbc_valid_bit) is int and dbc_valid_bit in (0, 1) else None
  if not validity_polarity_known or bit is None:
    validity = 'unknown'
  else:
    validity = 'valid' if bit == 1 else 'invalid'

  known_axis = axis if axis_known and isinstance(axis, str) and axis else None
  axis_status = 'known' if known_axis is not None else 'unknown'
  calibration = calibration_valid if type(calibration_valid) is bool else None

  source = source_time_ns if type(source_time_ns) is int and source_time_ns > 0 else None
  now = now_boottime_ns if type(now_boottime_ns) is int and now_boottime_ns > 0 else None
  if (source is not None and now is not None and now >= source
      and isinstance(source_epoch_id, str) and source_epoch_id
      and source_epoch_id == current_epoch_id):
    source_age = (now - source) * 1e-9
  else:
    source_age = None

  if raw is None:
    reason = 'raw_value_missing_or_nonfinite'
  elif unit is None:
    reason = 'raw_unit_unknown'
  elif validity != 'valid':
    reason = 'validity_unknown' if validity == 'unknown' else 'sensor_invalid'
  elif known_axis is None:
    reason = 'axis_unknown'
  elif calibration is not True:
    reason = 'calibration_unknown' if calibration is None else 'sensor_uncalibrated'
  elif source_age is None:
    reason = 'source_age_unknown'
  else:
    reason = 'diagnostic_only'

  return YawRateDiagnostic(raw, unit, rad, bit, validity, known_axis,
                           axis_status, calibration, source, source_age,
                           False, reason)
