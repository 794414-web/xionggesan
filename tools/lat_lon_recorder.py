#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only NETA lateral/longitudinal observation snapshots (schema_version=2).

acc == a_cmd_upper_mps2: upstream carControl.actuators.accel, NOT vehicle feedback.
acm == a_cmd_can_mps2: sendcan bus0 0x08E decoded command, NOT vehicle feedback.
a_cmd_can_requested: fresh bus0 mode/bit 1/1=True, 0/0=False, otherwise unknown.
The raw bit and mode are retained even when stale. Only kind=RX is a bus input.
a_ego: actual published carState.aEgo (an estimated state, not an independent IMU).
services/can_last retain source and receive ages; stale values are not zero-filled.
cmd_field_deg is the last observed bus0 angle field, possibly idle or cached.
cmd and lateral use only new, unambiguous observations, not the cached fields.
The three timestamps denote separate events; no ECU response is implied.
can_frames includes every selected frame in events this subscriber received since
its last row, with bus and event timestamp. SubMaster can conflate events; this is
not a lossless CAN logger. Observed bus2 template age is not controller-internal
provenance, especially if that controller loaded a template from a file.

Run from the CP root: python tools/lat_lon_recorder.py --secs 60 --hz 100.
--out creates a NEW file (x mode); existing logs are never overwritten.
"""
import argparse
import math
import os
from pathlib import Path
import sys
import time

if __package__:
  from .neta_log import (CanCache, ServiceCache, boolean, frame_fresh, fresh, get,
                         integer, json_line, number, open_new, rounded)
else:
  from neta_log import (CanCache, ServiceCache, boolean, frame_fresh, fresh, get,
                        integer, json_line, number, open_new, rounded)

SERVICES = ('carState', 'carControl', 'controlsState', 'selfdriveState',
            'liveParameters', 'modelV2', 'onroadEvents', 'sendcan', 'can', 'pandaStates')


def enum_int(value, default=None):
  return integer(get(value, 'raw', value)) if value is not None else default


def finite_list(values, limit):
  try:
    return [rounded(value) for value in list(values)[:limit]]
  except (TypeError, ValueError):
    return []


def lateral_sample(frames, meta, limit):
  """Latest received event per service in this row only. Never skip a bad or empty batch to fill a hole."""
  def unique(service, address, kind):
    event = meta[service]
    if not event['updated'] or not fresh(event, limit):
      return {}, None
    batch = [f for f in frames if f['service'] == service and f['logMonoTime'] == event['logMonoTime']
             and f['receive_monotonic_s'] == event['receive_monotonic_s']
             and f['bus'] == 0 and f['kind'] == kind and f['address'] == address]
    if len(batch) != 1 or not frame_fresh(batch[0], limit):
      return {}, None
    return batch[0]['decoded'], event['logMonoTime']

  tx, sent = unique('sendcan', 0x08E, 'PUBLISHED')
  angle, measured = unique('can', 0x0B1, 'RX')
  eps, reported = unique('can', 0x0B2, 'RX')
  value = angle.get('angle_deg')
  usable = (angle.get('angle_valid_bit') == 1 and angle.get('calibrated_bit') == 1
            and value is not None and -780 <= value <= 780.021)
  return {
    'send_ns': sent, 'counter': tx.get('counter'), 'request_bit': tx.get('lat_req'),
    'requested': tx.get('lat_requested'), 'target_deg': tx.get('angle_cmd_deg'),
    'angle_ns': measured, 'angle_deg': value if usable else None,
    'eps_ns': reported, 'available': eps.get('available'), 'active': eps.get('active'),
    'adas_abort': eps.get('adas_abort'), 'pa_abort': eps.get('pa_abort'),
  }


class Recorder:
  """Runtime-independent observation builder, testable with plain Python objects."""
  def __init__(self, start, hz=100.0, max_age=0.2):
    if number(hz) is None or hz <= 0 or hz > 1000:
      raise ValueError('hz must be finite, >0 and <=1000')
    if number(max_age) is None or max_age <= 0:
      raise ValueError('max_age must be finite and >0')
    self.start, self.hz, self.max_age = start, hz, max_age
    self.services = ServiceCache(SERVICES)
    self.can = CanCache()
    self.event_previous = None
    self.samples = 0
    self.first_sample = None

  def ingest(self, sm, now):
    self.services.ingest(sm, now)
    self.can.ingest(sm, self.services, now)

  def snapshot(self, sm, now, *, boot=None):
    meta = self.services.metadata(sm, now, boot=boot)
    data = self.services.data
    cs, cc = data.get('carState'), data.get('carControl')
    ctrl, ss = data.get('controlsState'), data.get('selfdriveState')
    lp, md = data.get('liveParameters'), data.get('modelV2')
    act, cruise = get(cc, 'actuators'), get(cs, 'cruiseState')
    tx08 = self.can.latest('sendcan', 0, 0x08E, now, boot=boot)
    tx193 = self.can.latest('sendcan', 0, 0x193, now, boot=boot)
    stock08 = self.can.latest('can', 2, 0x08E, now, boot=boot)
    stock193 = self.can.latest('can', 2, 0x193, now, boot=boot)
    eps = self.can.latest('can', 0, 0x0B1, now, boot=boot)
    eps2 = self.can.latest('can', 0, 0x0B2, now, boot=boot)
    key = self.can.latest('can', 0, 0x15B, now, boot=boot)
    dec08 = tx08['decoded'] if tx08 else {}
    deceps = eps['decoded'] if eps else {}
    upper = rounded(get(act, 'accel'), 6)
    feedback = rounded(get(cs, 'aEgo'), 6)
    can_cmd = dec08.get('accel_cmd_mps2')
    can_valid = (can_cmd is not None and frame_fresh(tx08, self.max_age)
                 and fresh(meta['sendcan'], self.max_age))
    self.samples += 1
    if self.first_sample is None:
      self.first_sample = now
    elapsed = now - self.first_sample
    frames = self.can.drain(now, boot=boot)
    lateral = lateral_sample(frames, meta, min(self.max_age, 0.04))  # Observation window, not a control threshold.
    row = {
      'schema_version': 2, 'sample_index': self.samples, 't': round(now - self.start, 6),
      'monotonic_s': now, 'boottime_s': boot, 'configured_hz': self.hz,
      'effective_hz': (self.samples - 1) / elapsed if elapsed > 0 else None,
      'services': meta,
      'v': rounded(get(cs, 'vEgo')), 'sa': rounded(get(cs, 'steeringAngleDeg'), 2),
      'srt': rounded(get(cs, 'steeringRateDeg'), 2), 'st': rounded(get(cs, 'steeringTorque')),
      'sp': boolean(get(cs, 'steeringPressed')), 'gear': enum_int(get(cs, 'gearShifter')),
      'lat': boolean(get(cc, 'latActive')), 'lon': boolean(get(cc, 'longActive')),
      'en': boolean(get(cc, 'enabled')), 'acs': rounded(get(act, 'steeringAngleDeg'), 2),
      'acc': upper, 'a_cmd_upper_mps2': upper, 'a_cmd_upper_source': 'carControl.actuators.accel',
      'a_cmd_upper_valid': upper is not None and fresh(meta['carControl'], self.max_age),
      'a_cmd_upper_age_s': meta['carControl']['source_age_s'],
      'a_ego': feedback, 'a_ego_source': 'carState.aEgo',
      'a_ego_valid': feedback is not None and fresh(meta['carState'], self.max_age),
      'a_ego_age_s': meta['carState']['source_age_s'],
      'lcs': enum_int(get(act, 'longControlState')), 'clat': boolean(get(ctrl, 'latActive')),
      'curv': rounded(get(ctrl, 'curvature'), 6), 'dcurv': rounded(get(ctrl, 'desiredCurvature'), 6),
      'cav': boolean(get(cruise, 'available')), 'cen': boolean(get(cruise, 'enabled')),
      'csp': rounded(get(cruise, 'speed'), 2), 'gps': integer(get(cruise, 'gearPos')),
      'epb': boolean(get(cruise, 'idbEPBActive')), 'gas': boolean(get(cs, 'gasPressed')),
      'brk': boolean(get(cs, 'brakePressed')), 'stt': enum_int(get(ss, 'state')),
      'a1': get(ss, 'alertText1'), 'a2': get(ss, 'alertText2'),
      'ao': rounded(get(lp, 'angleOffsetDeg')), 'sr': rounded(get(lp, 'steerRatio')),
      'sk': rounded(get(lp, 'stiffnessFactor'), 4),
      'lp': finite_list(get(md, 'laneLineProbs'), 4),
      'cmd_field_deg': dec08.get('angle_field_deg'), 'cmd': lateral['target_deg'], 'lateral': lateral,
      'acm': can_cmd, 'aen': dec08.get('accel_enc'),
      'a_cmd_can_mps2': can_cmd, 'a_cmd_can_source': 'sendcan.bus0.0x08E',
      'a_cmd_can_valid': can_valid,
      'a_cmd_can_age_s': tx08['source_age_s'] if tx08 else None,
      'a_cmd_can_mode_raw': dec08.get('long_type_raw'), 'a_cmd_can_bit': dec08.get('accel_req'),
      'a_cmd_can_requested': dec08.get('long_requested') if can_valid else None,
      'b1a': deceps.get('angle_deg'), 'b1t': deceps.get('torque'),
      'b2': list(bytes.fromhex(eps2['raw'])[:8]) if eps2 else None,
      'key': list(bytes.fromhex(key['raw'])[:3]) if key else None,
      'e8e': tx08['raw'] if tx08 else None, 'e8ecar': stock08['raw'] if stock08 else None,
      'e193': tx193['raw'] if tx193 else None, 'e193car': stock193['raw'] if stock193 else None,
      'e0b1': eps['raw'] if eps else None, 'e0b2': eps2['raw'] if eps2 else None,
      'can_frames': frames, 'can_last': self.can.snapshot(now, boot=boot),
      'observed_template_08e_age_s': stock08['source_age_s'] if stock08 else None,
      'observed_template_193_age_s': stock193['source_age_s'] if stock193 else None,
      'template_age_source': 'last observed RX can.bus2 event; not controller template identity',
      'can_malformed_count': self.can.malformed,
    }
    # These are Panda-wide snapshots, never per-frame TX acknowledgement or
    # proof that an ECU executed the command. Missing data stays unknown.
    pandas = data.get('pandaStates')
    row['panda_states'] = None if pandas is None else [
      {
        'index': index,
        'controls_allowed': boolean(get(panda, 'controlsAllowed')),
        'safety_model': enum_int(get(panda, 'safetyModel')),
        'safety_param': integer(get(panda, 'safetyParam')),
        'alternative_experience': integer(get(panda, 'alternativeExperience')),
        'safety_tx_blocked': integer(get(panda, 'safetyTxBlocked')),
        'safety_rx_invalid': integer(get(panda, 'safetyRxInvalid')),
        'safety_rx_checks_invalid': boolean(get(panda, 'safetyRxChecksInvalid')),
      }
      for index, panda in enumerate(pandas)
    ]
    row['panda_states_fresh'] = fresh(meta['pandaStates'], self.max_age)
    lane_lines = get(md, 'laneLines', ())
    row['lo'] = finite_list(get(lane_lines[1], 'y'), 5) if lane_lines is not None and len(lane_lines) > 1 else []
    if 'onroadEvents' in data:
      ev_s = ','.join(sorted(str(get(e, 'name')) for e in data['onroadEvents'] if get(e, 'name') is not None))
      if ev_s != self.event_previous:
        row['ev'] = ev_s
        self.event_previous = ev_s
    self.services.updated.clear()
    return row


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--out', default='')
  ap.add_argument('--secs', type=float, default=0.0)
  ap.add_argument('--hz', type=float, default=100.0)
  ap.add_argument('--max-age', type=float, default=0.2, help='freshness threshold in seconds')
  args = ap.parse_args(argv)
  if not math.isfinite(args.secs) or args.secs < 0:
    ap.error('secs must be finite and >=0')
  try:
    recorder = Recorder(time.monotonic(), args.hz, args.max_age)
  except ValueError as exc:
    ap.error(str(exc))
  out = args.out or os.path.join('drive_logs', 'run_%s_%s.jsonl' % (
    time.strftime('%Y%m%d_%H%M%S'), time.time_ns() % 1_000_000_000))
  # Fail on an existing destination before creating sockets. No runtime imports
  # are needed merely to import this module or to request --help.
  with open_new(out) as log:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'opendbc_repo'))
    from cereal import messaging
    sm = messaging.SubMaster(list(SERVICES))
    recorder.start = time.monotonic()
    period = 1.0 / args.hz
    next_sample = recorder.start
    print('写入新文件', os.path.abspath(out), flush=True)
    try:
      while True:
        now = time.monotonic()
        # Positive finite hz also controls polling, rather than a fixed 5ms
        # timeout silently limiting high-rate requests or spinning at low rates.
        timeout_ms = max(0, min(50, int((next_sample - now) * 1000)))
        sm.update(timeout_ms)
        now = time.monotonic()
        recorder.ingest(sm, now)
        if now >= next_sample:
          row = recorder.snapshot(sm, now, boot=time.clock_gettime(time.CLOCK_BOOTTIME))
          log.write(json_line(row))
          if recorder.samples % max(1, round(args.hz)) == 0:
            log.flush()
            print('t=%.1fs hz=%s v=%s a_ego=%s upper=%s can=%s' % (
              row['t'], rounded(row['effective_hz'], 1), row['v'], row['a_ego'],
              row['a_cmd_upper_mps2'], row['a_cmd_can_mps2']), flush=True)
          # Skip missed slots; never fabricate catch-up samples.
          next_sample += (math.floor((now - next_sample) / period) + 1) * period
        if args.secs and now - recorder.start >= args.secs:
          break
        # update(0) can return immediately even when no socket is ready.
        remaining = next_sample - time.monotonic()
        if remaining > 0:
          time.sleep(min(remaining, 0.001))
    except KeyboardInterrupt:
      pass
    print('结束：%d 行 -> %s' % (recorder.samples, os.path.abspath(out)))


if __name__ == '__main__':
  main()
