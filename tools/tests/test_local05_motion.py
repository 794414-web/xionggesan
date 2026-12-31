"""Isolated CLI regression cases; only synthetic, de-identified exports."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("motion_compare", Path(__file__).resolve().parents[1] / "q8b_motion_compare.py")
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


class MotionCompareTest(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = Path(tmp.name)

  def invoke(self, mode, *exports, code=0):
    args = [mode]
    for i, export in enumerate(exports):
      path = self.root / f"private-name-{i}"
      path.write_text(export, encoding="utf-8")
      args.append(str(path))
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      self.assertEqual(compare.main(args), code)
    self.assertNotIn("private-name", output.getvalue())
    return json.loads(output.getvalue())

  def test_history_is_coverage_only(self):
    cars = ("mono_ns,msg_valid,can_valid,can_timeout,v_kph,raw_kph,cluster_kph,yaw_dps\n"
            "100000000,1,1,0,20,19,21,6\n150000000,1,1,0,20,19,21,-7\n")
    poses = ("mono_ns,msg_valid,inputs_ok,sensors_ok,vision_ok,angular_valid,device_x_rad_s,device_y_rad_s,device_z_rad_s\n"
             "125000000,1,1,1,1,1,0,0,0.1\n150000000,1,0,1,1,1,0,0,-0.1\n"
             "151000000,1,1,1,1,1,0,NaN,0\n175000001,1,1,1,1,1,0,0,0\n")
    out = self.invoke("--history", cars, poses)
    self.assertEqual(out["pose_rows"], 4)
    self.assertEqual(out["within_25ms"], 3)
    self.assertEqual(out["export_flags_ok"], 2)
    self.assertEqual(out["finite_turns"], {"positive": 1, "negative": 0})  # earlier on tie
    self.assertEqual(out["compared"], 0)
    self.assertIsNone(out["residual"])
    self.assertIn("independent_acu2_idb3_bits", out["unknown"])
    self.assertIn("raw_six_axis", out["unknown"])

  def test_history_missing_columns_do_not_imply_validity(self):
    out = self.invoke("--history", "mono_ns,yaw_dps\n1,0\n", "mono_ns\n1\n")
    self.assertIn("car.can_valid", out["missing_columns"])
    self.assertIn("pose.angular_valid", out["missing_columns"])
    self.assertEqual(out["export_flags_ok"], 0)
    self.assertIsNone(out["residual"])

  def test_bad_csv_including_unpaired_tail_is_rejected(self):
    for bad in ["mono_ns,mono_ns\n1,2", "mono_ns\n1\n3\n4\n3", "mono_ns\n1.1", "mono_ns,private-name\n1,2"]:
      out = self.invoke("--history", bad, "mono_ns\n1\n", code=2)
      self.assertEqual(out, {"error": "invalid_export"})

  def window(self, now=1000):
    # Pre-projected vehicle_FLU vectors, not claims about installed axes or clocks.
    def sample(digest="de", **spec):
      return dict(clock="boottime", epoch=7, source_time_ns=now - 10, received_ns=now - 2, error_ns=1,
                  valid=True, frame="vehicle_FLU", source_sha256=digest * 32, **spec)

    return dict(scope="recorded", clock="boottime", epoch=7, now_ns=now, ttl_ns=20, max_skew_ns=5,
                mapping_sha256="ab" * 32, sync_sha256="cd" * 32,
                acu2=sample("12", calibrated=True, polarity_known=True, yaw=90, yaw_v=1, yaw_unit="deg/s",
                            long=0, long_v=1, lat=-1, lat_v=1, accel_unit="m/s^2", accel_unit_verified=True, gravity_corrected=True),
                idb3=sample("12", polarity_known=True, speed=36, speed_v=1, unit="km/h"),
                gyro=sample(calibrated=True, read_ok=True, cached=False, xyz=[3, 2, 1], unit="rad/s"),
                accel=sample(calibrated=True, read_ok=True, cached=False, xyz=[1, -3, 0], unit="m/s^2", gravity_corrected=True),
                livePose=sample(calibrated=True, inputs_ok=True, sensors_ok=True, vision_ok=True,
                                omega_valid=True, omega=[3, 2, 0], omega_unit="rad/s", accel_valid=True,
                                accel=[0, -1, 0], accel_unit="m/s^2", gravity_corrected=True),
                carState=sample(can_valid=True, can_timeout=False, raw=10.2, filtered=11, unit="m/s"),
                ground=sample("34", quality_ok=True, independent=True, speed=9, unit="m/s"))

  def analyze(self, *rows):
    return self.invoke("--windows", "\n".join(json.dumps(r) for r in rows))["channels"]

  def test_same_window_signed_residuals_and_valid_zero(self):
    channels = self.analyze(self.window())
    yaw = channels["yaw_rad_s"]
    self.assertEqual(yaw["compared"], 1)
    self.assertAlmostEqual(yaw["mean_delta"]["raw"], -0.5707963267948966)
    self.assertAlmostEqual(yaw["mean_delta"]["filtered"], -1.5707963267948966)
    self.assertEqual(channels["long_m_s2"]["mean_delta"], {"raw": 1, "filtered": 0})
    self.assertEqual(channels["lat_m_s2"]["mean_abs_delta"], {"raw": 2, "filtered": 0})
    self.assertAlmostEqual(channels["speed_m_s"]["mean_delta"]["raw"], 0.2)
    self.assertEqual(channels["speed_m_s"]["mean_delta"]["filtered"], 1)
    self.assertEqual(channels["ground_m_s"]["mean_delta"], {"idb3": 1, "filtered": 2})

  def test_signal_validity_not_inherited_from_topic_or_sibling(self):
    w = self.window()
    w["acu2"].update(yaw_v=True, long_v=0)  # bool is not a DBC bit
    del w["idb3"]["speed_v"]
    channels = self.analyze(w)
    self.assertEqual(channels["lat_m_s2"]["compared"], 1)
    for name in ("yaw_rad_s", "long_m_s2", "speed_m_s", "ground_m_s"):
      self.assertEqual(channels[name]["compared"], 0)
      self.assertIsNone(channels[name]["mean_delta"])

  def test_independent_clock_unit_validity_and_axis_gates(self):
    for role, key, bad in (("acu2", "polarity_known", False), ("acu2", "calibrated", False),
                           ("acu2", "yaw_unit", "rad/s"), ("acu2", "yaw", True), ("acu2", "yaw", 181),
                           ("gyro", "cached", True), ("gyro", "read_ok", False), ("gyro", "xyz", [0, 0]),
                           ("gyro", "source_sha256", "12" * 32), ("gyro", "epoch", 8), ("gyro", "clock", "monotonic"),
                           ("gyro", "source_time_ns", 981), ("gyro", "received_ns", 990), ("gyro", "received_ns", 1001),
                           ("gyro", "error_ns", -1), ("gyro", "source_time_ns", 986), ("gyro", "unit", "deg/s"),
                           ("livePose", "omega", [None, 0, 0]), ("livePose", "frame", "device"),
                           ("livePose", "inputs_ok", 1), ("livePose", "omega_valid", False), ("livePose", "vision_ok", False)):
      with self.subTest(role=role, key=key, bad=bad):
        w = self.window()
        w[role][key] = bad
        yaw = self.analyze(w)["yaw_rad_s"]
        self.assertEqual(yaw["compared"], 0)
        self.assertIsNone(yaw["mean_abs_delta"])
        self.assertEqual(sum(yaw["rejected"].values()), 1)

  def test_uncertainty_between_raw_and_filter_included(self):
    w = self.window()
    w["gyro"]["source_time_ns"] = 987  # exactly 5 including both errors
    self.assertEqual(self.analyze(w)["yaw_rad_s"]["compared"], 1)
    w["livePose"]["source_time_ns"] = 993  # each is close to ACU, not to each other
    self.assertEqual(self.analyze(w)["yaw_rad_s"]["compared"], 0)

  def test_accel_speed_ground_checked_separately(self):
    for role, key, bad, channel in (("acu2", "accel_unit_verified", False, "lat_m_s2"),
                                    ("acu2", "accel_unit", "m/s?", "long_m_s2"),
                                    ("accel", "gravity_corrected", False, "long_m_s2"),
                                    ("livePose", "accel_valid", False, "lat_m_s2"),
                                    ("carState", "can_timeout", True, "speed_m_s"),
                                    ("idb3", "unit", "m/s", "speed_m_s"),
                                    ("ground", "independent", False, "ground_m_s"),
                                    ("ground", "quality_ok", None, "ground_m_s")):
      with self.subTest(role=role, key=key):
        w = self.window()
        w[role][key] = bad
        out = self.analyze(w)
        self.assertIsNone(out[channel]["mean_delta"])
        self.assertEqual(out["yaw_rad_s"]["compared"], 1)

  def test_missing_stream_and_reused_sample(self):
    first, second = self.window(), self.window(1001)
    del first["ground"]
    second["gyro"] = first["gyro"]
    out = self.analyze(first, second)
    self.assertEqual(out["ground_m_s"]["compared"], 1)
    self.assertEqual(out["yaw_rad_s"]["compared"], 1)
    self.assertEqual(out["long_m_s2"]["compared"], 2)

  def test_do_not_mix_runs_or_accept_reversed_window_time(self):
    for key, changed in (("epoch", 8), ("now_ns", 1000), ("mapping_sha256", "45" * 32)):
      with self.subTest(key=key):
        later = self.window(1001)
        later[key] = changed
        if key == "epoch":
          for sample in later.values():
            if isinstance(sample, dict):
              sample[key] = changed
        text = json.dumps(self.window()) + "\n" + json.dumps(later)
        self.assertEqual(self.invoke("--windows", text, code=2), {"error": "invalid_export"})

  def test_future_timestamp_does_not_poison_following_good_window(self):
    first = self.window()
    first["gyro"]["source_time_ns"] = 5000
    yaw = self.analyze(first, self.window(1001))["yaw_rad_s"]
    self.assertEqual(yaw["compared"], 1)
    self.assertEqual(yaw["rejected"], {"gyro.time_order": 1})

  def test_unknown_bit_is_not_negative_evidence(self):
    unknown, invalid = self.window(), self.window(1001)
    del unknown["acu2"]["yaw_v"]
    invalid["acu2"]["yaw_v"] = 0
    yaw = self.analyze(unknown, invalid)["yaw_rad_s"]
    self.assertEqual(yaw["rejected"], {"yaw.validity_unknown": 1, "yaw.invalid": 1})

  def test_bad_schema_and_unbounded_or_ambiguous_input(self):
    for text in ('{"now_ns":1,"now_ns":2}', '{"private-name":1}', '{"now_ns":NaN}',
                 '{"now_ns":1e999}', " " * 16385, "[]"):
      self.assertEqual(self.invoke("--windows", text, code=2), {"error": "invalid_export"})
    for key in ("mapping_sha256", "epoch", "now_ns", "sync_sha256", "max_skew_ns", "ttl_ns"):
      row = self.window()
      del row[key]
      self.assertTrue(all(v["mean_delta"] is None for v in self.analyze(row).values()))


if __name__ == "__main__":
  unittest.main()
