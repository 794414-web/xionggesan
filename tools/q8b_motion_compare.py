"""Read only de-identified local exports, never CAN, OP services or sensor devices.

python -I -B tools/q8b_motion_compare.py --history q8b_carState.csv q8b_livePose.csv
  Same-trip export coverage only, NOT measurement pairs. Like local04, use the
  nearest event to each pose (earlier on ties), <=25 ms; count finite flagged
  turns at v_kph > 10 and |yaw_dps| >= 5 before any wider-window selection.
  raw_kph is not independent IDB3, and device XYZ is not a vehicle yaw axis.

python -I -B tools/q8b_motion_compare.py --windows normalized.jsonl
  One pre-associated window per line, one run and policy per file. See FIELDS
  and MotionCompareTest.window for the schema and a *synthetic* example. No
  resampling, guessed axis, validity polarity, TTL or speed gain. Exit 0
  means analyzed, not valid. Unknown channels have null statistics.

  epoch: positive anonymized boot ordinal. All times integer ns on the same
  verified BOOTTIME axis; now_ns is the evaluation instant. source_time_ns
  denotes acquisition/filter state time, NOT a restamped event; error_ns is
  its absolute uncertainty. Use the shortest approved ttl_ns. max_skew_ns
  includes both errors for every pair in a window. Use strictly increasing
  now_ns and unreused samples. sync_sha256 and mapping_sha256 reference clock
  and unit/axis/quality mappings; source_sha256 identifies each source export.
  Format checks do not authenticate these references or the exporter.

  Normalize first to one verified vehicle_FLU origin (forward, left, up),
  angular rad/s and gravity-corrected linear m/s^2 XYZ. valid=true includes
  transport, completeness and message checks; calibrated=true requires known
  calibration semantics. gyro/accel are separate successful, noncached raw
  samples; livePose omega/accel are projected angularVelocityDevice and
  accelerationDevice. acu2 yaw is VehicleDynYawRate (deg/s), long/lat are
  Long/LatAccSensorValue (DBC m/s? requires separate unit verification).
  *_v are the respective integer V/Valid bits; polarity_known=true only if
  verified active-high. idb3 speed is unscaled VehicleSpd (km/h), carState
  raw/filtered are vEgoRaw/vEgo (m/s), not independent speed references.
  Optional ground is quality-checked independent speed (m/s). Use forward
  travel only for speed. Deltas are raw and filtered minus ACU2 or IDB3;
  ground deltas are IDB3 and filtered minus ground. Omit unknown fields.
"""
import argparse
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import sys


CAR_FLAGS = {"msg_valid": "1", "can_valid": "1", "can_timeout": "0"}
POSE_FLAGS = dict.fromkeys(("msg_valid", "inputs_ok", "sensors_ok", "vision_ok", "angular_valid"), "1")
CAR_VALUES = ("v_kph", "raw_kph", "cluster_kph", "yaw_dps")
POSE_VALUES = ("device_x_rad_s", "device_y_rad_s", "device_z_rad_s")


def lines(stream):
  # One physical UTF-8 line per record; bound memory even for malformed input.
  while line := stream.readline(16385):
    if len(line) > 16384:
      raise ValueError
    yield line


def csv_rows(stream, name, required, optional, summary):
  records = iter(lines(stream))
  header = next(csv.reader([next(records, "")], strict=True), [])
  if not header or len(header) != len(set(header)) or set(header) - required - optional:
    raise ValueError
  summary["missing_columns"].extend(name + "." + col for col in sorted(required - set(header)))
  previous = 0
  for line in records:
    fields = next(csv.reader([line], strict=True))
    if len(fields) != len(header):
      raise ValueError
    row = dict(zip(header, fields))
    summary[name + "_rows"] += 1
    if "mono_ns" not in row:
      continue
    stamp = row["mono_ns"]
    if not stamp.isascii() or not stamp.isdecimal() or not previous < int(stamp) < 2**63:
      raise ValueError
    previous = int(stamp)
    yield previous, row


def history(car_file, pose_file):
  report = dict(car_rows=0, pose_rows=0, within_25ms=0, export_flags_ok=0, finite_pairs=0,
                finite_turns=dict(positive=0, negative=0), compared=0, residual=None, missing_columns=[],
                unknown=["independent_acu2_idb3_bits", "raw_six_axis", "source_clock_and_age",
                         "installation_and_calibration", "unscaled_idb3", "independent_ground_speed"])
  cars = csv_rows(car_file, "car", {"mono_ns", *CAR_FLAGS, *CAR_VALUES},
                  {"since_0300_s", "steering_deg", "brake", "gear", "acc", "lcc", "eps_available", "eps_active"}, report)
  poses = csv_rows(pose_file, "pose", {"mono_ns", *POSE_FLAGS, *POSE_VALUES}, {"since_0300_s"}, report)
  before, after = None, next(cars, None)
  for t, pose in poses:
    while after and after[0] < t:
      before, after = after, next(cars, None)
    nearest = min(filter(None, (before, after)), key=lambda pair: abs(pair[0] - t), default=None)
    if not nearest or abs(nearest[0] - t) > 25_000_000:
      continue
    report["within_25ms"] += 1
    car = nearest[1]
    if not (CAR_FLAGS.items() <= car.items() and POSE_FLAGS.items() <= pose.items()):
      continue
    report["export_flags_ok"] += 1
    try:
      values = [float(car[k]) for k in CAR_VALUES] + [float(pose[k]) for k in POSE_VALUES]
    except (KeyError, ValueError):
      continue
    if all(map(math.isfinite, values)):
      report["finite_pairs"] += 1
      if values[0] > 10 and abs(values[3]) >= 5:
        report["finite_turns"]["positive" if values[3] > 0 else "negative"] += 1
  for _ in cars:  # validate/count the tail beyond the last pose
    pass
  return report


COMMON = set("clock epoch source_time_ns received_ns error_ns valid frame source_sha256".split())
POLICY = set("scope clock epoch now_ns ttl_ns max_skew_ns mapping_sha256 sync_sha256".split())
FIELDS = {
  "acu2": "calibrated polarity_known yaw yaw_v yaw_unit long long_v lat lat_v accel_unit accel_unit_verified gravity_corrected",
  "idb3": "polarity_known speed speed_v unit",
  "gyro": "calibrated read_ok cached xyz unit",
  "accel": "calibrated read_ok cached xyz unit gravity_corrected",
  "livePose": "calibrated inputs_ok sensors_ok vision_ok omega_valid omega omega_unit accel_valid accel accel_unit gravity_corrected",
  "carState": "can_valid can_timeout raw filtered unit",
  "ground": "quality_ok independent speed unit",
}
CHANNELS = {
  "yaw_rad_s": ("acu2", "gyro", "livePose"),
  "long_m_s2": ("acu2", "accel", "livePose"),
  "lat_m_s2": ("acu2", "accel", "livePose"),
  "speed_m_s": ("idb3", "carState"),
  "ground_m_s": ("idb3", "carState", "ground"),
}


class Rejected(Exception):
  """First failed gate for one channel, never include user-provided text."""


def require(ok, reason):
  if not ok:
    raise Rejected(reason)


def integer(n, minimum=1):
  return type(n) is int and minimum <= n < 2**63


def digest(s):
  return isinstance(s, str) and len(s) == 64 and len(set(s)) > 1 and all(c in "0123456789abcdef" for c in s)


def numeric(v):
  return type(v) in (int, float) and -1e30 < v < 1e30


def vector(data, key, unit):
  require(data.get("unit" if key == "xyz" else key + "_unit") == unit, "vector_unit")
  v = data.get(key)
  require(isinstance(v, list) and len(v) == 3 and all(map(numeric, v)), "missing_or_invalid_xyz")
  return v


def sample(row, role, previous):
  data = row.get(role)
  require(data, role + ".missing")
  require(data.get("valid") is True and digest(data.get("source_sha256")), role + ".validity_or_provenance")
  require(data.get("frame") == "vehicle_FLU", role + ".axis")
  require(data.get("clock") == "boottime" and integer(data.get("epoch")) and data["epoch"] == row["epoch"], role + ".clock")
  t, rx, e = (data.get(k) for k in ("source_time_ns", "received_ns", "error_ns"))
  require(integer(t) and integer(rx) and integer(e, 0), role + ".missing_time")
  require(t > previous.get(role, 0), role + ".reuse_or_reversal")
  require(t > e and t + e <= rx <= row["now_ns"], role + ".time_order")
  require(row["now_ns"] - t + e < row["ttl_ns"], role + ".stale")
  return data


def valid_bit(oem, name):
  bit = oem.get(name + "_v")
  require(oem.get("polarity_known") is True and type(bit) is int and bit in (0, 1), name + ".validity_unknown")
  require(bit == 1, name + ".invalid")


def inertial(name, acu, raw, pose):
  require(all(d.get("calibrated") is True for d in (acu, raw, pose)), "calibration")
  require(raw.get("read_ok") is True and raw.get("cached") is False, "raw_read_or_cache")
  require(all(pose.get(k) is True for k in ("inputs_ok", "vision_ok", "sensors_ok")), "pose_flags")
  valid_bit(acu, name)
  value = acu.get(name)
  require(numeric(value), "missing_or_invalid_acu")
  if name == "yaw":
    require(acu.get("yaw_unit") == "deg/s" and abs(value) <= 180, "yaw_unit_or_range")
    value = math.radians(value)
    key, unit, axis = "omega", "rad/s", 2
  else:
    require(acu.get("accel_unit_verified") is True and acu.get("accel_unit") == "m/s^2" and abs(value) <= 16, "accel_unit_or_range")
    require(all(d.get("gravity_corrected") is True for d in (acu, raw, pose)), "gravity")
    key, unit, axis = "accel", "m/s^2", 0 if name == "long" else 1
  require(pose.get(key + "_valid") is True, "pose_vector_validity")
  return {"raw": vector(raw, "xyz", unit)[axis] - value, "filtered": vector(pose, key, unit)[axis] - value}


def speed(idb, car, ground=None):
  valid_bit(idb, "speed")
  v = idb.get("speed")
  require(idb.get("unit") == "km/h" and numeric(v) and 0 <= v <= 511.9375, "idb3_speed")
  v /= 3.6
  require(car.get("can_valid") is True and car.get("can_timeout") is False, "can_flags")
  require(car.get("unit") == "m/s" and numeric(car.get("filtered")) and car["filtered"] >= 0, "filtered_speed")
  if ground is None:
    require(numeric(car.get("raw")) and car["raw"] >= 0, "raw_speed")
    return {"raw": car["raw"] - v, "filtered": car["filtered"] - v}
  require(ground.get("quality_ok") is True and ground.get("independent") is True, "ground_quality")
  ref = ground.get("speed")
  require(ground.get("unit") == "m/s" and numeric(ref) and ref >= 0, "ground_speed")
  return {"idb3": v - ref, "filtered": car["filtered"] - ref}


def run_policy(row):
  require(row.get("scope") == "recorded" and digest(row.get("mapping_sha256")) and digest(row.get("sync_sha256")), "evidence")
  require(row.get("clock") == "boottime" and integer(row.get("epoch")), "clock")
  require(integer(row.get("now_ns")) and integer(row.get("ttl_ns")) and integer(row.get("max_skew_ns"), 0), "time_policy")
  return (row["epoch"], row["mapping_sha256"], row["sync_sha256"], row["ttl_ns"], row["max_skew_ns"])


def compare_channel(row, previous, channel, roles):
  group = [sample(row, role, previous) for role in roles]
  for i, a in enumerate(group):
    for b in group[:i]:
      skew = abs(a["source_time_ns"] - b["source_time_ns"]) + a["error_ns"] + b["error_ns"]
      require(skew <= row["max_skew_ns"], "skew")
  if roles[0] == "acu2":
    require(all(d["source_sha256"] != group[0]["source_sha256"] for d in group[1:]), "source_independence")
    return inertial(channel.split("_")[0], *group)
  if roles[-1] == "ground":
    require(all(d["source_sha256"] != group[-1]["source_sha256"] for d in group[:-1]), "source_independence")
  return speed(*group)


def unique(items):
  result = dict(items)
  if len(result) != len(items):
    raise ValueError
  return result


def finite_float(text):
  value = float(text)
  if not math.isfinite(value):
    raise ValueError
  return value


def reject(stats, reason):
  counts = stats["rejected"]
  counts[reason] = counts.get(reason, 0) + 1


def windows(stream):
  channels = {k: dict(compared=0, rejected={}, mean_delta=None, mean_abs_delta=None) for k in CHANNELS}
  previous, count = {}, 0
  policy, last_now = None, 0
  for count, line in enumerate(lines(stream), 1):
    row = json.loads(line, object_pairs_hook=unique, parse_constant=finite_float, parse_float=finite_float)
    if not isinstance(row, dict) or row.keys() - POLICY - FIELDS.keys():
      raise ValueError
    for role, fields in FIELDS.items():
      d = row.get(role, {})
      if not isinstance(d, dict) or d.keys() - COMMON - set(fields.split()):
        raise ValueError
    try:
      current = run_policy(row)
    except Rejected as exc:
      for stats in channels.values():
        reject(stats, str(exc))
      continue
    if (policy is not None and current != policy) or row["now_ns"] <= last_now:
      raise ValueError
    policy, last_now = current, row["now_ns"]
    consumed = set()
    for name, roles in CHANNELS.items():
      stats = channels[name]
      try:
        delta = compare_channel(row, previous, name, roles)
      except Rejected as exc:
        reject(stats, str(exc))
        continue
      consumed.update(roles)
      stats["compared"] += 1
      for field, transform in (("mean_delta", float), ("mean_abs_delta", abs)):
        if stats[field] is None:
          stats[field] = {}
        for key, value in delta.items():
          mean = stats[field].get(key, 0.0)
          stats[field][key] = mean + (transform(value) - mean) / stats["compared"]
    # A rejected future timestamp must not exclude later genuine samples.
    for role in consumed:
      previous[role] = row[role]["source_time_ns"]
  return dict(rows=count, channels=channels)


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument("--history", nargs=2, metavar=("CAR_CSV", "POSE_CSV"))
  mode.add_argument("--windows", metavar="WINDOWS_JSONL")
  args = parser.parse_args(argv)
  try:
    with ExitStack() as stack:
      streams = []
      for name in args.history or [args.windows]:
        path = Path(name)
        if path.as_posix().startswith("//") or path.is_symlink() or not path.is_file():
          raise ValueError
        streams.append(stack.enter_context(path.open(encoding="utf-8-sig", newline="")))
      report = history(*streams) if args.history else windows(*streams)
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0
  except (OSError, ValueError, csv.Error, RecursionError):
    print(json.dumps({"error": "invalid_export"}))
    return 2


if __name__ == "__main__":
  sys.exit(main())
