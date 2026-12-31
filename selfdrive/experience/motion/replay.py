"""Read-only, explicit legacy replay views; never manufacture vehicle feedback."""
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

from ..contracts import SourceStamp
from .signals import MotionSample, SIGNAL_UNITS, finite_number


@dataclass(frozen=True)
class MotionFrame:
  source_id: str
  line: int
  logger_time_ns: Optional[int]
  signals: Dict[str, MotionSample]
  pid_active: bool
  brake: Optional[bool]
  gas: Optional[bool]
  source_version: str = 'historical_build_unidentified'
  can_bus: Optional[int] = None


@dataclass
class ReplayReport:
  source_id: str
  sha256: str
  decoded_rows: int = 0
  signal_rows: int = 0
  event_rows: int = 0
  invalid_json_lines: list = field(default_factory=list)
  missing_logger_time: int = 0
  nonincreasing_logger_time: int = 0
  coverage: dict = field(default_factory=dict)


def decode_legacy_row(row, source_id, line):
  """No original producer times, ACU data, bus or exact build in these v1 rows.

  ``t`` is the recorder's relative sample time. We retain it independently of
  every original signal stamp. Same-row values are cached, not proven aligned.
  A new v2 recorder's explicit fields must use a different adapter.
  """
  t = row.get('t')
  logger_ns = round(t * 1e9) if finite_number(t) and t >= 0 else None
  stamp = SourceStamp(source_id, 'historical_replay', 'replay', None, epoch_id=source_id)
  nested = isinstance(row.get('cs'), dict)
  cs = row['cs'] if nested else {}
  if nested:
    values = {'vehicle_speed': cs.get('vEgo'), 'acceleration_speed_kf': cs.get('aEgo'),
              'steering_angle': cs.get('angle')}
    record_valid = cs.get('valid') is True and cs.get('tmo') is False
  else:
    values = {'vehicle_speed': row.get('v'), 'steering_angle': row.get('sa'),
              'acceleration_command': row.get('acc'), 'acceleration_can_command': row.get('acm')}
    probs = row.get('lp')
    if isinstance(probs, list) and len(probs) > 1:
      values['model_lane_probability'] = probs[1]
    record_valid = None
  samples = {}
  for signal, unit in SIGNAL_UNITS.items():
    value = values.get(signal)
    valid = record_valid if nested and signal in values else None
    samples[signal] = MotionSample(value if finite_number(value) else None, signal, unit,
                                   stamp, valid, 'producer_time_and_age_unrecorded', 'original_source_unknown')
  return MotionFrame(source_id, line, logger_ns, samples,
                     not nested and row.get('en') is True and row.get('lon') is True and row.get('lcs') == 1,
                     row.get('brk') if type(row.get('brk')) is bool else None,
                     row.get('gas') if type(row.get('gas')) is bool else None)


def iter_legacy_frames(path, expected_sha256, report=None):
  """Validate immutable bytes, then stream signal rows. Record exclusions."""
  path = Path(path)
  with path.open('rb') as stream:
    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
  if actual != expected_sha256:
    raise ValueError('replay SHA mismatch: ' + path.name)
  report = report if report is not None else ReplayReport(path.name, actual)
  previous = None
  with path.open(encoding='utf-8') as stream:
    for line, text in enumerate(stream, 1):
      try:
        row = json.loads(text)
      except ValueError:
        report.invalid_json_lines.append(line)
        continue
      if not isinstance(row, dict):
        report.invalid_json_lines.append(line)
        continue
      report.decoded_rows += 1
      if not isinstance(row.get('cs'), dict) and 'acc' not in row:
        report.event_rows += 1
        continue
      frame = decode_legacy_row(row, path.name, line)
      report.signal_rows += 1
      if frame.logger_time_ns is None:
        report.missing_logger_time += 1
      else:
        if previous is not None and frame.logger_time_ns <= previous:
          report.nonincreasing_logger_time += 1
        previous = frame.logger_time_ns
      for signal, sample in frame.signals.items():
        count = report.coverage.setdefault(signal, {'present': 0, 'explicit_record_valid': 0,
                                                    'producer_time_known': 0, 'age_known': 0})
        count['present'] += sample.value is not None
        count['explicit_record_valid'] += sample.valid is True
      yield frame


def logger_command_view(frame):
  """Derived command on the logger grid, *only* for historical shape replay.

  This time belongs to this derived view, never to the original actuator/CAN
  producer. It cannot certify input freshness or be compared across log files.
  """
  original = frame.signals['acceleration_command']
  stamp = SourceStamp('logger_grid/' + frame.source_id + '/acc', 'historical_replay',
                      'replay', frame.logger_time_ns, sequence=frame.line, epoch_id=frame.source_id)
  return MotionSample(original.value, 'acceleration_command', 'm/s^2', stamp,
                      frame.logger_time_ns is not None and original.value is not None,
                      'logger_grid_view', 'logger_sample_only')
