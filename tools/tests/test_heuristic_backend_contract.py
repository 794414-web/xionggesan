"""Real OpenCV HSV producer/strict consumer and supported offline CLI contracts.

Generated color blocks are diagnostic fixtures, not road scenes or model accuracy
truth. No camera, registered Params, network, ONNX inference or device is opened.
The optional source override loads an isolated producer mutant for regression
sensitivity; it does not replace the consumer or any old test assertion.
"""
from pathlib import Path
import base64
import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.perception.profiles import PROFILES, ProfileError
from openpilot.selfdrive.experience.perception.signals import adapt_detections, choose_group

MUTANT_SOURCE = os.environ.get('OP_HEURISTIC_TEST_SOURCE')
if MUTANT_SOURCE:
  # Explicit isolated producer mutation only; normal execution uses package import.
  SOURCE = Path(MUTANT_SOURCE).resolve(strict=True)
  _spec = importlib.util.spec_from_file_location('heuristic_contract_subject', SOURCE)
  v = importlib.util.module_from_spec(_spec)
  _spec.loader.exec_module(v)
else:
  v = importlib.import_module('openpilot.selfdrive.carrot.trafficlight_vision')
  SOURCE = Path(v.__file__).resolve()


def color_frame(color):
  frame = np.zeros((120, 160, 3), np.uint8)
  if color != 'empty':
    frame[30:50, 70:90] = (0, 0, 255) if color == 'red' else (0, 255, 0)
  return frame


def video(path, color):
  writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10., (160, 120))
  if not writer.isOpened():
    raise AssertionError('real MJPG writer unavailable')
  try:
    writer.write(color_frame(color))
  finally:
    writer.release()
  cap = cv2.VideoCapture(str(path))
  try:
    ok, decoded = cap.read()
    if not ok or decoded.shape != (120, 160, 3):
      raise AssertionError('real MJPG fixture does not decode')
    if cap.read()[0]:
      raise AssertionError('fixture must contain exactly one frame')
  finally:
    cap.release()
  return hashlib.sha256(path.read_bytes()).hexdigest()


def isolated_env(folder):
  env = os.environ.copy()
  env.pop('PYTHONPATH', None)
  params = folder / 'params'
  params.mkdir(exist_ok=True)
  for key in ('TLAuditEnable', 'TrafficLightVisionEnabled'):
    (params / key).write_text('0', encoding='utf-8')
  env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
             OP_PARAM_DIR=str(params),
             OP_NAV_LIGHT_AHEAD_PATH=str(folder / 'no-nav'),
             OP_TRAFFIC_LIGHT_STATE_PATH=str(folder / 'unused-state'),
             OP_NAV_LIGHTS_PATH=str(folder / 'no-lights'))
  return env


def synthetic_stamp():
  return SourceStamp('real-cv2-color-block', 'synthetic', 'replay', 0,
                     sequence=1, epoch_id='hsv-contract')


class HeuristicBackendContracts(unittest.TestCase):
  def check_row(self, color, class_id):
    rows = v.HeuristicBackend().infer(color_frame(color))
    self.assertEqual(len(rows), 1)
    row = rows[0]
    self.assertIs(type(row[0]), int)
    self.assertTrue(all(type(number) is float for number in row[1:]),
                    'producer must emit built-in scalar values, including confidence')
    self.assertEqual(row[0], class_id)
    self.assertAlmostEqual(row[1], .425)
    self.assertEqual(row[2:], (70., 30., 90., 50.))
    return rows

  def test_real_cv2_red_produces_builtin_scalars(self):
    self.check_row('red', 2)

  def test_real_cv2_green_produces_builtin_scalars(self):
    self.check_row('green', 0)

  def test_real_cv2_empty_has_no_detection_or_light(self):
    rows = v.HeuristicBackend().infer(color_frame('empty'))
    self.assertEqual(rows, [])
    self.assertEqual(choose_group(adapt_detections(rows, PROFILES[0], synthetic_stamp()),
                                 160, 120).state, 0)
    self.assertIsNone(v.pick_main_light_ex(rows, 160, 120))

  def test_real_cv2_red_enters_strict_adaptation_and_selection(self):
    rows = v.HeuristicBackend().infer(color_frame('red'))
    detections = adapt_detections(rows, PROFILES[0], synthetic_stamp())
    self.assertEqual(detections[0].color, 'red')
    self.assertEqual(detections[0].stamp.source_kind, 'synthetic')
    self.assertEqual(choose_group(detections, 160, 120).state, 1)
    self.assertEqual(v.pick_main_light_ex(rows, 160, 120)[0], 1)

  def test_real_cv2_green_enters_strict_adaptation_and_selection(self):
    rows = v.HeuristicBackend().infer(color_frame('green'))
    detections = adapt_detections(rows, PROFILES[0], synthetic_stamp())
    self.assertEqual(detections[0].color, 'green')
    self.assertEqual(detections[0].stamp.source_kind, 'synthetic')
    self.assertEqual(choose_group(detections, 160, 120).state, 2)
    self.assertEqual(v.pick_main_light_ex(rows, 160, 120)[0], 2)

  def test_real_cv2_roi_and_consumer_geometry_stay_restrictive(self):
    for top, bottom in ((0, 10), (90, 110)):
      with self.subTest(roi=(top, bottom)):
        frame = np.zeros((120, 160, 3), np.uint8)
        frame[top:bottom, 70:90] = (0, 0, 255)
        self.assertEqual(v.HeuristicBackend().infer(frame), [])
    frame = np.zeros((120, 160, 3), np.uint8)
    frame[30:40, 70:80] = (0, 0, 255)  # producer sees it, selection rejects area<144
    rows = v.HeuristicBackend().infer(frame)
    self.assertEqual(len(rows), 1)
    self.assertEqual(choose_group(adapt_detections(rows, PROFILES[0], synthetic_stamp()),
                                 160, 120).state, 0)

  def test_nan_and_both_infinities_in_every_numeric_slot_stay_rejected(self):
    for bad in (float('nan'), float('inf'), float('-inf')):
      for index in range(1, 6):
        with self.subTest(value=repr(bad), slot=index):
          row = [2, .425, 70., 30., 90., 50.]
          row[index] = bad
          with self.assertRaisesRegex(ProfileError, '^detection_nonfinite$'):
            adapt_detections([row], PROFILES[0], synthetic_stamp())

  def test_nonbuiltin_and_boolean_scalars_stay_rejected(self):
    for index, bad in ((1, np.float64(.425)), (1, np.float32(.425)),
                       (1, True), (1, '.425'), (2, np.int32(70)), (2, np.float64(70.))):
      with self.subTest(slot=index, type=type(bad).__name__):
        row = [2, .425, 70., 30., 90., 50.]
        row[index] = bad
        with self.assertRaisesRegex(ProfileError, '^detection_nonfinite$'):
          adapt_detections([row], PROFILES[0], synthetic_stamp())

  def test_classes_probability_range_and_invalid_boxes_stay_rejected(self):
    for bad in (-1, 7, True, 2., np.int32(2), '2'):
      with self.subTest(class_id=repr(bad)):
        with self.assertRaisesRegex(ProfileError, '^detection_class_invalid$'):
          adapt_detections([(bad, .425, 70., 30., 90., 50.)], PROFILES[0], synthetic_stamp())
    for row in ((2, -.01, 70., 30., 90., 50.), (2, 1.01, 70., 30., 90., 50.),
                (2, .425, 90., 30., 90., 50.), (2, .425, 70., 50., 90., 30.)):
      with self.subTest(row=row):
        with self.assertRaisesRegex(ProfileError, '^detection_box_or_probability_invalid$'):
          adapt_detections([row], PROFILES[0], synthetic_stamp())

  def test_sixclass_generic_directions_and_yellow_never_become_green(self):
    for profile in PROFILES[1:]:
      for cls, expected in ((0, 0), (2, 0), (4, 0), (5, 3)):
        with self.subTest(profile=profile.profile_id, class_id=cls):
          adapted = adapt_detections([(cls, .9, 70., 30., 90., 50.)],
                                     profile, synthetic_stamp())
          selected = choose_group(adapted, 160, 120)
          self.assertEqual(selected.state, expected)
          self.assertNotEqual(selected.color, 'green')

  def test_real_cv2_video_loop_keeps_synthetic_provenance_and_clears_exit(self):
    with tempfile.TemporaryDirectory(prefix='hsv_loop_contract_') as temp:
      folder = Path(temp)
      for color in ('red', 'green', 'empty'):
        with self.subTest(color=color):
          path = folder / (color + '.avi')
          video(path, color)
          outputs = []
          args = SimpleNamespace(force=True, hz=3., model=str(folder / 'missing.onnx'),
                                 imgsz=0, conf=.35, iou=.45, resize='letterbox', window=.8,
                                 video=str(path), stream='road', audit='', audit_max=10,
                                 state_path=str(folder / 'state'), verbose=False,
                                 lat_limit=150., once=True, snapshot='', allow_heuristic=True)
          with patch.object(v, 'YoloBackend', side_effect=RuntimeError('deliberately missing model')), \
               patch.object(v, 'param_num', return_value=0), \
               patch.object(v, 'nav_gate', return_value=(None, False)), \
               patch.object(v, 'Nv12Source', side_effect=AssertionError('no live camera')), \
               patch.object(v, 'publish', side_effect=lambda *args: outputs.append(args)), \
               contextlib.redirect_stdout(io.StringIO()):
            code = v.run_loop(args)
          self.assertEqual(code, 0)
          frames = [item for item in outputs if 'rz' in item[3]]
          self.assertEqual(len(frames), 1)
          self.assertEqual(frames[0][3]['source_kind'], 'synthetic')
          self.assertEqual(frames[0][3]['kind'], 'heuristic')
          self.assertEqual(frames[0][3]['n'], 0 if color == 'empty' else 1)
          self.assertEqual(frames[0][1], 0, 'one diagnostic observation is not confirmed')
          self.assertEqual(outputs[0][1], 0)
          self.assertEqual(outputs[-1][1], 0)
          self.assertEqual(outputs[-1][3]['stopped'], 1)

  def test_actual_cli_real_video_opt_in_and_default_unknown(self):
    # No module/backend/video/publish replacement in these six actual CLI processes.
    with tempfile.TemporaryDirectory(prefix='hsv_cli_contract_') as temp:
      folder = Path(temp)
      env = isolated_env(folder)
      for color in ('red', 'green', 'empty'):
        path = folder / (color + '.avi')
        fixture_sha = video(path, color)
        for allow in (True, False):
          with self.subTest(color=color, allow_heuristic=allow):
            state = folder / ('%s-%s.json' % (color, allow))
            target = ['-m', 'openpilot.selfdrive.carrot.trafficlight_vision']
            if MUTANT_SOURCE:
              target = ['-c', 'import runpy,sys;sys.argv=[sys.argv[1],*sys.argv[2:]];runpy.run_path(sys.argv[0],run_name="__main__")', str(SOURCE)]
            argv = [sys.executable, '-B', *target, '--force', '--once', '--video', str(path),
                    '--model', str(folder / 'missing.onnx'), '--state-path', str(state), '--verbose']
            if allow:
              argv.append('--allow-heuristic')
            start = time.time_ns()
            done = subprocess.run(argv, cwd=str(ROOT), env=env, capture_output=True, timeout=30)
            state_bytes = state.read_bytes() if state.is_file() else b''
            # Emit the original bytes BEFORE assertions, even for an unexpected exit.
            receipt = {'argv': argv, 'cwd': str(ROOT), 'start_unix_ns': start,
                       'exit_code': done.returncode, 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                       'fixture_sha256': fixture_sha, 'cv2_version': cv2.__version__,
                       'environment': {key: env.get(key) for key in ('PYTHONPATH', 'PYTHONUTF8',
                                       'PYTHONDONTWRITEBYTECODE', 'OP_PARAM_DIR', 'OP_NAV_LIGHT_AHEAD_PATH')},
                       'stdout_base64': base64.b64encode(done.stdout).decode('ascii'),
                       'stderr_base64': base64.b64encode(done.stderr).decode('ascii'),
                       'stdout_sha256': hashlib.sha256(done.stdout).hexdigest(),
                       'stderr_sha256': hashlib.sha256(done.stderr).hexdigest(),
                       'state_base64': base64.b64encode(state_bytes).decode('ascii'),
                       'state_sha256': hashlib.sha256(state_bytes).hexdigest()}
            print('HSV_CLI_RECEIPT ' + json.dumps(receipt, ensure_ascii=False, allow_nan=False), flush=True)
            self.assertEqual(done.returncode, 0 if allow else 2)
            payload = json.loads(state_bytes)
            self.assertEqual(payload['state'], 0)
            if allow:
              self.assertEqual(payload['kind'], 'heuristic')
              self.assertEqual(payload['stopped'], 1)
            else:
              self.assertEqual(payload['reason'], 'backend_unavailable')
              self.assertNotIn('kind', payload)


if __name__ == '__main__':
  unittest.main(verbosity=2)
