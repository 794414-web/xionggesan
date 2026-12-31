"""Pure JSON observation policy shared by the producer and the fusion reader.

BOOTTIME and producer fields constrain freshness, not identity authentication.
The caller supplies the clock and retains the returned watermark even on failure.
"""
from collections.abc import Mapping
import hashlib
import json
import math
from typing import NamedTuple


MAX_AGE_NS = 500_000_000
MAX_RETIRED_EPOCHS = 16


class VisionWatermark(NamedTuple):
  source_id: str
  epoch_id: str
  sequence: int
  source_time_ns: int
  payload_digest: str
  diagnostic_state: int
  fusion_state: int
  confidence: float
  confirmed: bool
  retired_epochs: tuple[tuple[str, str], ...] = ()


class VisionEvaluation(NamedTuple):
  diagnostic_state: int
  fusion_state: int
  confidence: float
  reason: str
  source_kind: str
  source_age_s: float | None
  watermark: VisionWatermark | None
  new_observation: bool


def _confidence(value: object) -> float | None:
  if type(value) not in (int, float):
    return None
  try:
    return float(value) if math.isfinite(value) and 0 <= value <= 1 else None
  except OverflowError:
    return None


def evaluate_vision_state(payload: Mapping[str, object], *, now_boottime_ns: int | None,
                          previous: VisionWatermark | None) -> VisionEvaluation:
  """Evaluate one read without IO, clock lookup, mutation, or receipt-time renewal.

  ``{}`` represents missing/unreadable input. Failures retain the last accepted
  source tuple but revoke its confirmation, so a duplicate cannot revive it.
  Once the retirement table fills, this process fails closed until restart.
  """
  kind = payload.get('source_kind', 'unknown') if isinstance(payload, Mapping) else 'unknown'
  kind = kind if type(kind) is str else 'unknown'

  def withdraw(reason, diagnostic=0, confidence=0., age=None):
    watermark = previous._replace(fusion_state=0, confirmed=False) if previous is not None else None
    return VisionEvaluation(diagnostic, 0, confidence, reason, kind, age, watermark, False)

  if not isinstance(payload, Mapping) or not payload:
    return withdraw('observation_missing')
  state, conf = payload.get('state'), _confidence(payload.get('conf'))
  if type(state) is not int or state not in (0, 1, 2, 3) or conf is None:
    return withdraw('state_or_confidence_invalid')
  provenance = ('observation_version', 'source_id', 'source_kind', 'source_clock',
                'source_time_ns', 'sequence', 'epoch_id', 'frame_clock')
  if not any(key in payload for key in provenance):
    ts = payload.get('ts')
    if type(ts) not in (int, float):
      return withdraw('legacy_timestamp_invalid')
    try:
      if not math.isfinite(ts) or ts <= 0:
        return withdraw('legacy_timestamp_invalid')
    except OverflowError:
      return withdraw('legacy_timestamp_invalid')
    return withdraw('legacy_provenance_unknown', state, conf)
  if kind in ('historical_replay', 'synthetic'):
    return withdraw('diagnostic_source_only', state, conf)
  if kind != 'camera_live':
    return withdraw('source_kind_invalid', state, conf)
  if type(payload.get('observation_version')) is not int or payload['observation_version'] != 1:
    return withdraw('observation_version_invalid', state, conf)
  if state == 3:
    # Yellow remains visible in producer diagnostics, but the frozen fusion
    # contract has only unknown/red/green and never promotes it to a live vote.
    return withdraw('diagnostic_state_not_fusable', state, conf)
  source_id, epoch_id = payload.get('source_id'), payload.get('epoch_id')
  if any(type(value) is not str or not value.strip() for value in (source_id, epoch_id)):
    return withdraw('source_identity_missing', state, conf)
  if payload.get('source_clock') != 'boottime' or payload.get('frame_clock') != 'CLOCK_BOOTTIME':
    return withdraw('source_clock_invalid', state, conf)
  source_ns, sequence = payload.get('source_time_ns'), payload.get('sequence')
  if type(source_ns) is not int or source_ns <= 0 or type(sequence) is not int or sequence < 0:
    return withdraw('source_tuple_invalid', state, conf)
  if type(now_boottime_ns) is not int or now_boottime_ns <= 0:
    return withdraw('boottime_unavailable', state, conf)
  age_ns = now_boottime_ns - source_ns
  # Convert only after integer freshness checks, avoiding float boundary rounding.
  if age_ns < 0:
    return withdraw('source_future', state, conf)
  if age_ns >= MAX_AGE_NS:
    return withdraw('source_stale', state, conf)
  age_s = age_ns * 1e-9
  frame_id = payload.get('frame_id')
  if frame_id is not None and (type(frame_id) is not int or frame_id < 0):
    return withdraw('frame_id_invalid', state, conf, age_s)
  frame_ts = payload.get('frame_ts')
  if frame_ts is not None:
    if type(frame_ts) not in (int, float):
      return withdraw('frame_timestamp_invalid', state, conf, age_s)
    try:
      if not math.isfinite(frame_ts) or frame_ts <= 0:
        return withdraw('frame_timestamp_invalid', state, conf, age_s)
      frame_ts = float(frame_ts)
    except OverflowError:
      return withdraw('frame_timestamp_invalid', state, conf, age_s)
  # Publish wall time, receipt time, and unrelated diagnostics cannot mint a vote.
  normalized = (1, source_id, kind, 'boottime', source_ns, sequence, epoch_id,
                'CLOCK_BOOTTIME', frame_id, frame_ts, state, conf)
  digest = hashlib.sha256(json.dumps(normalized, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
  retired = previous.retired_epochs if previous is not None else ()
  if len(retired) >= MAX_RETIRED_EPOCHS:
    return withdraw('retired_epoch_limit_reached', state, conf, age_s)
  identity = (source_id, epoch_id)
  if identity in retired:
    return withdraw('retired_epoch', state, conf, age_s)
  switched = previous is None or identity != (previous.source_id, previous.epoch_id)
  if switched:
    if previous is not None:
      retired = retired + ((previous.source_id, previous.epoch_id),)
    watermark = VisionWatermark(source_id, epoch_id, sequence, source_ns, digest,
                                state, 0, conf, False, retired)
    return VisionEvaluation(state, 0, conf, 'source_epoch_pending', kind, age_s, watermark, True)
  if sequence < previous.sequence or source_ns < previous.source_time_ns:
    return withdraw('source_regressed', state, conf, age_s)
  if sequence == previous.sequence:
    if source_ns != previous.source_time_ns or digest != previous.payload_digest:
      return withdraw('same_sequence_changed', state, conf, age_s)
    fusion = previous.fusion_state if previous.confirmed else 0
    return VisionEvaluation(state, fusion, conf, 'duplicate_observation', kind, age_s, previous, False)
  if source_ns <= previous.source_time_ns:
    return withdraw('source_time_not_increasing', state, conf, age_s)
  watermark = VisionWatermark(source_id, epoch_id, sequence, source_ns, digest,
                              state, state, conf, True, retired)
  return VisionEvaluation(state, state, conf, 'live_observation', kind, age_s, watermark, True)
