#!/usr/bin/env python3
"""Pure offline metadata and inference-call timing. Never opens VisionIPC/cameras.

Synthetic images are timing inputs, not a labeled accuracy or lane-assignment set.
No dependency installation, Params writes or process/service changes occur here.
"""
import argparse
import ast
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'selfdrive/carrot/trafficlight_vision.py'
DEFAULT_MODEL = ROOT / 'tools/camerastream/best.onnx'


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def varint(raw, offset):
  value = 0
  for shift in range(0, 70, 7):
    if offset >= len(raw):
      raise ValueError('truncated protobuf varint')
    byte = raw[offset]
    offset += 1
    value |= (byte & 127) << shift
    if byte < 128:
      return value, offset
  raise ValueError('oversized protobuf varint')


def protobuf_fields(raw):
  """Bounded wire reader; ONNX ModelProto.metadata_props is field 14."""
  offset = 0
  while offset < len(raw):
    tag, offset = varint(raw, offset)
    number, wire = tag >> 3, tag & 7
    if number == 0:
      raise ValueError('invalid protobuf field zero')
    if wire == 0:
      value, offset = varint(raw, offset)
    elif wire in (1, 5):
      size = 8 if wire == 1 else 4
      if offset + size > len(raw):
        raise ValueError('truncated fixed field')
      value, offset = raw[offset:offset + size], offset + size
    elif wire == 2:
      size, offset = varint(raw, offset)
      if offset + size > len(raw):
        raise ValueError('truncated length-delimited field')
      value, offset = raw[offset:offset + size], offset + size
    else:
      raise ValueError(f'unsupported protobuf wire type {wire}')
    yield number, wire, value


def onnx_metadata(path):
  path = Path(path)
  raw = path.read_bytes()
  props = {}
  model = {'path': str(path.resolve()), 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
  for number, wire, value in protobuf_fields(raw):
    if number == 14 and wire == 2:
      entry = {n: v.decode('utf-8') for n, w, v in protobuf_fields(value) if w == 2 and n in (1, 2)}
      if 1 in entry and 2 in entry:
        if entry[1] in props:
          raise ValueError('duplicate ONNX metadata key: ' + entry[1])
        props[entry[1]] = entry[2]
    elif number in (2, 3) and wire == 2:
      model['producer_name' if number == 2 else 'producer_version'] = value.decode('utf-8')
  model['metadata_props'] = props
  names = None
  if 'names' in props:
    names = ast.literal_eval(props['names'])
    if isinstance(names, dict):
      names = {str(k): str(v) for k, v in names.items()}
    elif isinstance(names, list):
      names = {str(i): str(v) for i, v in enumerate(names)}
    else:
      raise ValueError('unsupported names metadata shape')
  model['class_names'] = names
  model['metadata_limit'] = 'Exporter metadata only; not training provenance, class accuracy or deployment identity.'
  return model


def distribution(values):
  return {'n': len(values), 'min': min(values), 'p50': float(np.percentile(values, 50)),
          'p95': float(np.percentile(values, 95)), 'max': max(values), 'mean': float(np.mean(values))}


def version(name):
  try:
    return importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:
    return None


def load_vision():
  spec = importlib.util.spec_from_file_location('trafficlight_offline_diagnostic', SOURCE)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--model', type=Path, default=DEFAULT_MODEL)
  ap.add_argument('--metadata-only', action='store_true')
  ap.add_argument('--backend', choices=('yolo', 'heuristic'), default='yolo')
  ap.add_argument('--frames', type=int, default=12)
  ap.add_argument('--warmup', type=int, default=2)
  ap.add_argument('--width', type=int, default=1928)
  ap.add_argument('--height', type=int, default=1208)
  ap.add_argument('--imgsz', type=int, default=0)
  ap.add_argument('--resize', choices=('letterbox', 'squash'), default='letterbox')
  ap.add_argument('--out', type=Path)
  args = ap.parse_args()
  if not 1 <= args.frames <= 256 or not 0 <= args.warmup <= 16 or not 16 <= args.width <= 4096 or not 16 <= args.height <= 4096:
    ap.error('frames 1..256, warmup 0..16, image width/height 16..4096 required')
  result = {'scope': 'offline; no camera, device, CAN, App, deployment or control validation',
            'accuracy': 'not assessed; synthetic images are not labeled data',
            'python': sys.version, 'platform': platform.platform(),
            'versions': {k: version(k) for k in ('numpy', 'onnxruntime', 'opencv-python', 'opencv-python-headless')},
            'source_sha256': sha(SOURCE), 'tool_sha256': sha(__file__),
            'input_shape_hwc': [args.height, args.width, 3], 'requested_backend': args.backend}
  logs = io.StringIO()
  rc = 2
  try:
    vision = load_vision()
    result['model'] = onnx_metadata(args.model)
    expected = {str(i): name for i, name in enumerate(vision.CLASSES)}
    result['class_contract'] = {'expected_by_source': expected,
                                'matches_exporter_metadata': result['model']['class_names'] == expected}
    if args.metadata_only:
      result['status'] = 'metadata_read'
      rc = 0 if result['class_contract']['matches_exporter_metadata'] else 2
    else:
      if args.backend == 'yolo' and not result['class_contract']['matches_exporter_metadata']:
        raise RuntimeError('model class metadata does not match production CLASSES')
      with contextlib.redirect_stdout(logs):
        backend = (vision.YoloBackend(str(args.model), args.imgsz, resize=args.resize)
                   if args.backend == 'yolo' else vision.HeuristicBackend())
        result['backend'] = {'kind': backend.kind, 'resize': backend.resize,
                             'imgsz': getattr(backend, 'imgsz', None),
                             'providers': (backend._sess.get_providers() if getattr(backend, '_sess', None) else None)}
        rng = np.random.default_rng(20261212)
        gray = np.full((args.height, args.width, 3), 96, np.uint8)
        noise = rng.integers(0, 256, gray.shape, dtype=np.uint8)
        blocks = gray.copy()
        blocks[args.height//4:args.height//2, args.width//3:args.width//2] = [0, 0, 255]
        blocks[args.height//4:args.height//2, args.width//2:2*args.width//3] = [0, 255, 0]
        samples = [('uniform_gray', gray), ('seeded_noise', noise), ('red_green_blocks', blocks)]
        for _ in range(args.warmup):
          backend.infer(gray)
        timings = []
        for i in range(args.frames):
          kind, image = samples[i % len(samples)]
          t0 = time.perf_counter()
          dets = backend.infer(image)
          elapsed = (time.perf_counter() - t0) * 1000.0
          timings.append({'input': kind, 'infer_call_ms': elapsed, 'detections': len(dets)})
        result['timing_scope'] = 'infer only: resize/blob + forward + decode/NMS; excludes NV12, frame transport, vote, file publish and camera exposure'
        result['timing_ms'] = distribution([t['infer_call_ms'] for t in timings])
        result['samples'] = timings
        result['warmup_calls_excluded'] = args.warmup
        result['status'] = 'measured'
        rc = 0
  except Exception as exc:
    result['status'] = 'unavailable'
    result['error'] = f'{type(exc).__name__}: {exc}'
  result['backend_logs'] = logs.getvalue().splitlines()
  result['exit_code'] = rc
  text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + '\n', encoding='utf-8')
  print(text)
  return rc


if __name__ == '__main__':
  raise SystemExit(main())
