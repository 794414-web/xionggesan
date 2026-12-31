"""Pinned traffic-light model identities and explicit class semantics.

A shape is never a class contract. Selection uses exact bytes; names and static
IO are independently checked before execution, and arrays are checked each run.
The registry does not install weights or choose a new default model.
"""
import ast
import hashlib
from pathlib import Path
from typing import NamedTuple


class ProfileError(ValueError):
  pass


class ClassSemantic(NamedTuple):
  color: str
  direction: str


class TrafficLightProfile(NamedTuple):
  profile_id: str
  sha256: str
  names: tuple
  input_shape: tuple
  output_shape: tuple
  semantics: tuple
  input_name: str = 'images'
  output_name: str = 'output0'
  dtype: str = 'float32'
  input_layout: str = 'RGB_NCHW_0_1_letterbox114'
  output_layout: str = 'BCA_xywh_class_scores'
  license: str = 'Ultralytics AGPL-3.0; retain upstream model attribution'


SIX_NAMES = ('traffic_light', 'green_light', 'left_light', 'red_light', 'right_light', 'yellow_light')
LEGACY_NAMES = ('GREEN', 'GREEN', 'RED', 'RED_LEFT', 'YELLOW', 'GREEN_LEFT', 'RED_YELLOW')
SIX_SEMANTICS = tuple(ClassSemantic(*s) for s in (
  ('unknown', 'unspecified'), ('green', 'unspecified'), ('unknown', 'left'),
  ('red', 'unspecified'), ('unknown', 'right'), ('yellow', 'unspecified')))
LEGACY_SEMANTICS = tuple(ClassSemantic(*s) for s in (
  ('green', 'unspecified'), ('green', 'unspecified'), ('red', 'unspecified'),
  ('red', 'left'), ('yellow', 'unspecified'), ('green', 'left'), ('red_yellow', 'unspecified')))
PROFILES = (
  TrafficLightProfile('legacy-seven-512-v1', 'ac8d7a208e8889e62cb187fa2ba931db0396eeae085dcb53db54e74ac06ec906',
                      LEGACY_NAMES, (1, 3, 512, 512), (1, 11, 5376), LEGACY_SEMANTICS),
  TrafficLightProfile('six-class-512-v1', '4eb9a400d66f8b32ee2f728ff47c60c473e225f1c162c10b0bb37547dd6a5ade',
                      SIX_NAMES, (1, 3, 512, 512), (1, 10, 5376), SIX_SEMANTICS),
  TrafficLightProfile('six-class-640-v1', '19fe49a80186d1e28c769bf6eeca787123b230840882680b74751c796a0bd41d',
                      SIX_NAMES, (1, 3, 640, 640), (1, 10, 8400), SIX_SEMANTICS),
)


def file_sha256(path):
  digest = hashlib.sha256()
  with Path(path).open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def select_profile(path, profile_id=None):
  """Return the pinned immutable profile or reject. No shape/name guessing."""
  digest = file_sha256(path)
  found = next((p for p in PROFILES if p.sha256 == digest and
                (profile_id is None or p.profile_id == profile_id)), None)
  if found is None:
    raise ProfileError('unregistered_model_or_profile_mismatch')
  return found


def _registered(profile):
  if not isinstance(profile, TrafficLightProfile) or profile not in PROFILES:
    raise ProfileError('unregistered_profile')


def parse_names(raw):
  """Ultralytics stores a Python dictionary, not JSON; never eval it."""
  try:
    value = ast.literal_eval(raw)
  except (ValueError, SyntaxError, TypeError):
    raise ProfileError('names_invalid') from None
  if not isinstance(value, dict) or any(type(k) is not int for k in value):
    raise ProfileError('names_invalid')
  if set(value) != set(range(len(value))) or any(type(v) is not str for v in value.values()):
    raise ProfileError('names_invalid')
  return tuple(value[k] for k in range(len(value)))


def validate_io(profile, inputs, outputs, names):
  """Validate [(name, shape, dtype)] descriptors from ORT or static ONNX."""
  _registered(profile)
  expected_in = [(profile.input_name, profile.input_shape, profile.dtype)]
  expected_out = [(profile.output_name, profile.output_shape, profile.dtype)]
  try:
    actual_in = [(name, tuple(shape), dtype) for name, shape, dtype in inputs]
    actual_out = [(name, tuple(shape), dtype) for name, shape, dtype in outputs]
  except (ValueError, TypeError):
    raise ProfileError('io_descriptor_invalid') from None
  if actual_in != expected_in or actual_out != expected_out:
    raise ProfileError('io_shape_dtype_name_mismatch')
  if any(type(n) is not int for _, shape, _ in actual_in + actual_out for n in shape):
    raise ProfileError('dynamic_or_invalid_shape')
  if parse_names(names) != profile.names:
    raise ProfileError('names_order_mismatch')
  return profile


def validate_session(profile, session):
  convert = lambda nodes: [(n.name, n.shape, {'tensor(float)': 'float32'}.get(n.type, n.type)) for n in nodes]
  return validate_io(profile, convert(session.get_inputs()), convert(session.get_outputs()),
                     session.get_modelmeta().custom_metadata_map.get('names'))


def validate_static_onnx(profile, path):
  """cv2 has no reliable IO introspection. Require the installed ONNX reader."""
  import onnx
  graph = onnx.load(str(path), load_external_data=False)
  if any(t.data_location == onnx.TensorProto.EXTERNAL for t in graph.graph.initializer):
    raise ProfileError('external_model_data_forbidden')
  def descriptor(nodes):
    return [(n.name, tuple(d.dim_value if d.HasField('dim_value') else None
                           for d in n.type.tensor_type.shape.dim),
             'float32' if n.type.tensor_type.elem_type == onnx.TensorProto.FLOAT else 'unsupported') for n in nodes]
  metadata = {entry.key: entry.value for entry in graph.metadata_props}
  return validate_io(profile, descriptor(graph.graph.input), descriptor(graph.graph.output), metadata.get('names'))


def validate_array(profile, value, output=False):
  import numpy as np
  _registered(profile)
  shape = profile.output_shape if output else profile.input_shape
  if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != np.dtype(profile.dtype):
    raise ProfileError('output_shape_dtype_mismatch' if output else 'input_shape_dtype_mismatch')
  if not np.isfinite(value).all():
    raise ProfileError('output_nonfinite' if output else 'input_nonfinite')
  if output:
    # All registered layouts are raw xywh + probabilities (no objectness/NMS).
    if (value[:, 2:4, :] < 0).any() or (value[:, 4:, :] < 0).any() or (value[:, 4:, :] > 1).any():
      raise ProfileError('output_box_or_probability_invalid')
  elif (value < 0).any() or (value > 1).any():
    raise ProfileError('input_range_invalid')
  return value
