#!/usr/bin/env python3
"""哪吒 L EPS 观测。CSV 为独立主题的最近样本，空值表示未知，不能判定接管。

.venv/bin/python tools/eps_watch.py --secs 30 --hz 10 --csv /tmp/eps.csv --trace /tmp/eps.jsonl
--trace 逐批保留目标帧、原始时间和状态，显示限频不限制记录。按主题时间对齐，
不要按写入顺序配对；订阅仍可能丢批。mot_tq 仅为 DBC 换算值，另列原始有效位。
e08_ang_field_deg 是帧内字段；e08_ang_des 只显示请求位、类型一致且在 DBC 范围内的发布目标。
--longitudinal 仅扩充限时 --trace，不增加订阅。保留八类反馈原文、请求和车况；
解码只作 DBC 对照，不代表校验通过、ECU 采纳或独立实测。
"""
import argparse
import csv
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __package__:
    from .can_inventory_live import classify_src
    from .neta_log import BOOT_TOPICS, decode_frame
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from can_inventory_live import classify_src
    from neta_log import BOOT_TOPICS, decode_frame


TOPICS = ('can', 'sendcan', 'carState', 'carControl', 'selfdriveState', 'pandaStates')
LONG_RX_DLC = {0x0AA: 16, 0x0C5: 8, 0x0C7: 32, 0x0C9: 16, 0x0E3: 8, 0x0E5: 8, 0x108: 8, 0x129: 8}
DISPLAY_AGE_NS = 40_000_000  # UI only, not a control or ECU threshold
COLUMNS = ('t v_kph ang_deg torsion_nm b02 b02_av b02_act mot_tq e08_b0 e08_req e08_type e08_ang_des '
           'latActive longActive bus2_req adas_abort pa_abort mot_valid_bit acc lcc steerFaultTemporary '
           'steerFaultPermanent sd_state can_ns sendcan_ns carState_ns carControl_ns selfdriveState_ns '
           'e08_ang_field_deg pressed brake').split()


def decode_angle_08e(d):
    if len(d) != 16:
        raise ValueError('0x08E: expected 16 bytes')
    return (((d[3] & 0x3F) << 8) | d[4]) * 0.1 - 720.0


def decode_motcntrl_0b2(d):
    if len(d) != 8:
        raise ValueError('0x0B2: expected 8 bytes')
    # Motorola 10|11@0+: byte 1 bits 2..0, then byte 2 bits 7..0.
    return (((d[1] & 7) << 8 | d[2]) - 800) / 100.0


def bus_health(b):
    return dict(off=b.busOff, offCount=b.busOffCnt, errors=b.totalErrorCnt, txLost=b.totalTxLostCnt,
                rxLost=b.totalRxLostCnt, txErrors=b.transmitErrorCnt, rxErrors=b.receiveErrorCnt)


def decode_feedback(addr, d, bus, kind, valid):
    """neta_s_canfd.dbc, bus 0 only. 'decoded' describes layout, not freshness.

    Preserve the flags/codes: validity polarities without value tables are
    working interpretations only. Do not infer ACC acceptance from them.
    """
    if not valid:
        return {'status': 'invalid_event'}
    if kind != 'RX':
        return {'status': 'not_rx'}
    if bus != 0:
        return {'status': 'other_bus'}
    if len(d) != LONG_RX_DLC[addr]:
        return {'status': 'invalid_length'}

    def word(i):
        return (d[i] << 8) | d[i + 1]

    out = {'status': 'decoded'}
    if addr != 0x0C9:
        out['counter_raw'] = d[6] & 15
    if addr == 0x108:  # VCU14
        out['ready_bit'] = (d[0] >> 2) & 1
    elif addr == 0x129:  # IDB5 reference, not measured acceleration
        ref = word(4) >> 5
        out.update(limit_raw=d[3] & 3, enable_raw=(d[5] >> 2) & 3, state_raw=(d[5] >> 4) & 1,
                   reference_raw=ref, reference_mps2_dbc=(ref - 1023) / 100, aeb_active_bit=(d[6] >> 4) & 1)
    elif addr == 0x0C9:  # IDB10 requests, not delivered torque
        for name, bit, offset in (('drive', 0, 12), ('regen', 1, 14)):
            req, raw = (d[5] >> bit) & 1, word(offset)
            out[name + '_req_bit'] = req
            out[name + '_raw'] = raw
            out[name + '_request_nm'] = (raw - 32000) / 2 if req and raw <= 64000 else None
    elif addr == 0x0AA:  # MCU1 CurrentTorque is 15 bits, not ControllerTorque
        raw, ok = word(9) & 0x7FFF, d[11] >> 7
        out.update(motor_current_raw=raw, motor_valid_bit=ok, fault_raw=d[8],
                   motor_current_nm=(raw - 8000) / 20 if ok and raw <= 16000 else None)
    elif addr == 0x0C5:  # IDB3; pressure uses an INVALID flag
        raw, invalid = word(4), d[6] >> 7
        speed, ok = word(0) & 0x3FFF, (d[0] >> 6) & 1
        out.update(pressure_raw=raw, pressure_invalid_bit=invalid,
                   pressure_bar=(raw - 3000) / 100 if not invalid and raw <= 31000 else None,
                   speed_raw=speed, speed_valid_bit=ok, speed_kph=speed / 32 if ok and speed <= 16382 else None)
    elif addr == 0x0C7:  # IDB4: both rear valid bits are in byte 9
        for name, offset, valid_byte, bit in (('fl', 0, 1, 1), ('fr', 2, 3, 1), ('rl', 8, 9, 1), ('rr', 10, 9, 0)):
            raw, ok = word(offset) >> 2, (d[valid_byte] >> bit) & 1
            out[name + '_raw'] = raw
            out[name + '_valid_bit'] = ok
            out[name + '_kph'] = raw / 32 if ok and raw <= 16382 else None
    elif addr == 0x0E3:  # VCU5, retain pedal magnitude separately from gasPressed
        ok = d[1] >> 7
        out.update(gear_raw=d[0] & 7, gear_valid_bit=(d[0] >> 3) & 1, powertrain_fault_raw=d[0] >> 6,
                   pedal_raw=d[4], pedal_valid_bit=ok, pedal_pct=d[4] if ok and d[4] <= 100 else None,
                   overtake_bit=d[6] >> 7)
    elif addr == 0x0E5:  # IDB1; Q and V are not given enumerations
        out.update(brake_bit=d[0] & 1, brake_v_bit=(d[0] >> 1) & 1, displacement_raw=word(1),
                   displacement_q_bit=(d[3] >> 5) & 1, failed_raw=d[5] >> 5)
    return out


def observe(event, mono, boot, *, longitudinal=False):
    topic = event.which()
    value = getattr(event, topic)
    clock = boot if topic in BOOT_TOPICS else mono
    age = clock - event.logMonoTime
    row = dict(topic=topic, ns=event.logMonoTime, valid=event.valid, read_mono_ns=mono, read_boot_ns=boot, age_ns=age)
    if longitudinal:
        row['longitudinal_version'] = 1
    if topic in ('can', 'sendcan'):
        row['frames'] = []
        for i, f in enumerate(value):
            if f.address not in (0x08E, 0x0B1, 0x0B2, 0x193) and not (longitudinal and f.address in LONG_RX_DLC):
                continue
            bus, kind = (f.src, 'PUBLISHED') if topic == 'sendcan' else classify_src(f.src)
            d = bytes(f.dat)
            frame = dict(index=i, addr=f.address, src=f.src, bus=bus, kind=kind, hex=d.hex())
            if longitudinal:
                frame['length'] = len(d)
                time_ok = event.logMonoTime > 0 and age >= 0
                if f.address in LONG_RX_DLC:
                    if event.valid and not time_ok:
                        frame['feedback'] = {'status': 'invalid_time'}
                    else:
                        frame['feedback'] = decode_feedback(f.address, d, bus, kind, event.valid)
                elif topic == 'sendcan' and f.address == 0x08E and event.valid and time_ok:
                    frame['command'] = decode_frame(f.address, d)
            row['frames'].append(frame)
    elif topic == 'carState':
        cs = value.cruiseState
        row.update(acc=cs.enabled, lcc=cs.lccButton, available=cs.epsAvailable, active=cs.epsActive,
                   steerFaultTemporary=value.steerFaultTemporary, steerFaultPermanent=value.steerFaultPermanent,
                   v_kph=value.vEgo * 3.6, ang_deg=value.steeringAngleDeg, torsion_nm=value.steeringTorque,
                   brake=value.brakePressed, pressed=value.steeringPressed, gas=value.gasPressed,
                   canValid=value.canValid, canTimeout=value.canTimeout, gear=str(value.gearShifter))
        if longitudinal:
            row.update(a_ego_mps2=value.aEgo, v_ego_raw_mps=value.vEgoRaw, gas_fraction=value.gas,
                       parking_brake=value.parkingBrake, epb=cs.idbEPBActive, v_cruise_kph=value.vCruise,
                       standstill=value.standstill)
    elif topic == 'carControl':
        row.update(enabled=value.enabled, latActive=value.latActive, longActive=value.longActive,
                   requested_deg=value.actuators.steeringAngleDeg)
        if longitudinal:
            row.update(upper_mps2=value.actuators.accel, cancel=value.cruiseControl.cancel,
                       override=value.cruiseControl.override, long_state=str(value.actuators.longControlState))
    elif topic == 'selfdriveState':
        row.update(sd_state=str(value.state), enabled=value.enabled)
    elif topic == 'pandaStates':
        row['pandas'] = [dict(allowed=p.controlsAllowed, blocked=p.safetyTxBlocked, overflow=p.txBufferOverflow,
                              uptime=p.uptime, bus0=bus_health(p.canState0), bus2=bus_health(p.canState2)) for p in value]
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}


def single(row, addr, bus, kind, size):
    matches = [f for f in row['frames'] if (f['addr'], f['bus'], f['kind']) == (addr, bus, kind)]
    if len(matches) == 1 and len(matches[0]['hex']) == size * 2:
        return bytes.fromhex(matches[0]['hex'])
    return None


def snapshot(latest, mono, boot):
    out = {}
    for topic, row in latest.items():
        now = boot if topic in BOOT_TOPICS else mono
        if not row['valid'] or row['ns'] <= 0 or row['age_ns'] < 0 or not 0 <= now - row['ns'] <= DISPLAY_AGE_NS:
            continue
        if topic == 'carState' and (not row['canValid'] or row['canTimeout']):
            continue
        out[topic + '_ns'] = row['ns']
        if topic == 'can':
            d = single(row, 0x0B2, 0, 'RX', 8)
            if d is not None:
                out.update(b02=d[0], b02_av=d[0] & 1, b02_act=(d[0] >> 1) & 1, mot_valid_bit=d[3] >> 7,
                           mot_tq=f'{decode_motcntrl_0b2(d):.2f}', adas_abort=d[1] >> 4, pa_abort=d[4] >> 4)
        elif topic == 'sendcan':
            d = single(row, 0x08E, 0, 'PUBLISHED', 16)
            other = single(row, 0x08E, 2, 'PUBLISHED', 16)
            if d is not None:
                fields = decode_frame(0x08E, d)
                out.update(e08_b0=d[0], e08_req=d[0] & 1, e08_type=fields['lateral_type_raw'],
                           e08_ang_field_deg=fields['angle_field_deg'])
                if fields['angle_cmd_deg'] is not None:
                    out['e08_ang_des'] = fields['angle_cmd_deg']
            if other is not None:
                out['bus2_req'] = other[0] & 1
        else:
            for key in COLUMNS:
                if key in row and row[key] is not None:
                    out[key] = int(row[key]) if isinstance(row[key], bool) else round(row[key], 3) if isinstance(row[key], float) else row[key]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hz', type=float, default=10.0, help='显示及 CSV 频率 (0, 100]')
    ap.add_argument('--secs', type=float, default=0.0, help='0=不限')
    ap.add_argument('--csv', help='新建快照文件（空值=未知）')
    ap.add_argument('--trace', help='新建逐批 JSONL，建议同时指定时长')
    ap.add_argument('--longitudinal', action='store_true', help='限时 JSONL 追加纵向请求、状态和原始反馈')
    a = ap.parse_args()
    if a.longitudinal and (not a.trace or a.secs <= 0):
        ap.error('--longitudinal requires --trace and positive --secs')
    if not 0 < a.hz <= 100 or not math.isfinite(a.secs) or a.secs < 0:
        ap.error('invalid --hz or --secs')
    from cereal import messaging
    period = round(1e9 / a.hz)
    with ExitStack() as stack:
        def output(filename):
            return stack.enter_context(open(filename, 'x', encoding='utf-8', newline=''))
        trace = output(a.trace) if a.trace else None
        writer = csv.DictWriter(output(a.csv), COLUMNS) if a.csv else None
        if writer:
            writer.writeheader()
        poller = messaging.Poller()
        # Keep strong references. Drain in bounded chunks so one busy stream cannot starve the others.
        sockets = [messaging.sub_sock(k, poller=poller, conflate=False) for k in TOPICS]
        latest = {}
        start = time.monotonic_ns()
        until = start + int(a.secs * 1e9) if a.secs else None
        next_print = start + period
        while until is None or time.monotonic_ns() < until:
            for sock in poller.poll(10):
                for _ in range(64):
                    event = messaging.recv_one_or_none(sock)
                    if event is None:
                        break
                    row = observe(event, time.monotonic_ns(), time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                                  longitudinal=a.longitudinal)
                    if trace:
                        trace.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                    if row['topic'] != 'pandaStates':
                        latest[row['topic']] = row
            now = time.monotonic_ns()
            if now < next_print and (until is None or now < until):
                continue
            next_print += max(1, (now - next_print) // period + 1) * period
            data = snapshot(latest, now, time.clock_gettime_ns(time.CLOCK_BOOTTIME))
            data['t'] = f'{(now - start) / 1e9:.3f}'
            if writer:
                writer.writerow(data)
            fields = 'v_kph ang_deg torsion_nm acc lcc pressed brake latActive longActive e08_req bus2_req e08_ang_des b02_av b02_act adas_abort pa_abort mot_tq mot_valid_bit sd_state'
            print('\r' + ' '.join(f'{k}={data.get(k, "?")}' for k in fields.split()) + '\033[K', end='', flush=True)
        print()
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
