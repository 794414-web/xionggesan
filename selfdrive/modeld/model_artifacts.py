"""Describe four saved artifacts without loading or executing a runner pickle."""
import hashlib
import io
from pathlib import Path
import pickle
import pickletools
from typing import NamedTuple

MODEL_FILES = ('driving_vision_tinygrad.pkl', 'driving_policy_tinygrad.pkl',
               'driving_vision_metadata.pkl', 'driving_policy_metadata.pkl')
COMPILED_DEVICES = frozenset(('GPU', 'QCOM', 'AMD', 'CPU', 'DSP', 'METAL', 'CUDA', 'NV'))


class ModelArtifactError(ValueError):
  """An explicitly selected loader has no valid complete artifact bundle."""


class ModelArtifactSpec(NamedTuple):
  filename: str
  sha256: str


class ModelBundleSpec(NamedTuple):
  profile_id: str
  device: str
  artifacts: tuple[ModelArtifactSpec, ...]


class BundlePreflight(NamedTuple):
  profile: ModelBundleSpec | None
  reasons: tuple[str, ...]


def compiled_device(path: Path) -> str | None:
  # The first captured tensor carries the backend before its binary buffers.
  # A bounded header check deliberately refuses unknown pickle layouts.
  try:
    with path.open('rb') as stream:
      header = stream.read(4096)
    for _, value, _ in pickletools.genops(header):
      if isinstance(value, str) and value.split(':', 1)[0] in COMPILED_DEVICES:
        return value.split(':', 1)[0]
  except (OSError, ValueError):
    pass
  return None


class _MetadataReader(pickle.Unpickler):
  def find_class(self, module, name):
    if module == 'builtins' and name == 'slice':
      return slice
    raise pickle.UnpicklingError('model metadata may only contain data and slices')


def metadata_contract(path: Path):
  """Return validated data-only IO dictionaries, including without a reference.

  The current loader slices one flat ``outputs`` vector. Negative/open bounds
  are real metadata (policy pad=-2:, vision pad=0:) and overlap is intentional.
  Bounds must fit that vector; clipping an invalid bound is never validation.
  """
  try:
    with path.open('rb') as stream:
      data = stream.read(65537)
    if len(data) > 65536:
      return None
    stream = io.BytesIO(data)
    metadata = _MetadataReader(stream).load()
    if stream.read(1):
      return None
    keys = ('input_shapes', 'output_shapes', 'output_slices')
    if type(metadata) is not dict or not all(type(metadata.get(k)) is dict and metadata[k] for k in keys):
      return None
    inputs, outputs, slices = (metadata[k] for k in keys)
    for shapes in (inputs, outputs):
      for name, shape in shapes.items():
        if (type(name) is not str or not name.strip() or type(shape) not in (tuple, list) or not shape or
            any(type(dimension) is not int or dimension <= 0 for dimension in shape)):
          return None
    if set(outputs) != {'outputs'} or len(outputs['outputs']) != 2 or outputs['outputs'][0] != 1:
      return None
    length = outputs['outputs'][1]
    for name, section in slices.items():
      if type(name) is not str or not name.strip() or type(section) is not slice:
        return None
      if section.step is not None and (type(section.step) is not int or section.step != 1):
        return None
      if any(bound is not None and (type(bound) is not int or not -length <= bound <= length)
             for bound in (section.start, section.stop)):
        return None
      start, stop, _ = section.indices(length)
      if start >= stop:
        return None
    return ({name: tuple(shape) for name, shape in inputs.items()},
            {name: tuple(shape) for name, shape in outputs.items()}, slices)
  except (OSError, pickle.UnpicklingError, EOFError, ValueError, TypeError, OverflowError):
    return None


def compatible_bundle(directory: Path, device: str, reference: Path | None = None) -> bool:
  return bundle_preflight(directory, device, reference).profile is not None


def _artifact_digest(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def bundle_preflight(directory, device, reference=None, profile_id='local-bundle-v1') -> BundlePreflight:
  """Single diagnostic entry for structure, backend tags, reference and identity.

  A valid header and SHA describe bytes only. No runner is unpickled, and this
  record grants no execution, numerical, resource or runtime qualification.
  """
  if type(device) is not str or device not in COMPILED_DEVICES:
    return BundlePreflight(None, ('device_invalid',))
  if type(profile_id) is not str or not profile_id.strip():
    return BundlePreflight(None, ('profile_id_invalid',))
  try:
    directory = Path(directory)
    reference = Path(reference) if reference is not None else None
  except (OSError, ValueError, TypeError):
    return BundlePreflight(None, ('directory_invalid',))
  reasons = []
  for name in MODEL_FILES:
    path = directory / name
    try:
      if not path.is_file():
        reasons.append(name + ':missing_or_not_file')
        continue
      if name in MODEL_FILES[:2]:
        if compiled_device(path) != device:
          reasons.append(name + ':compiled_device_mismatch_or_unknown')
      else:
        contract = metadata_contract(path)
        if contract is None:
          reasons.append(name + ':metadata_invalid')
        if reference is not None:
          expected = metadata_contract(reference / name)
          if expected is None:
            reasons.append(name + ':reference_metadata_invalid')
          elif contract is not None and contract != expected:
            reasons.append(name + ':metadata_reference_mismatch')
    except OSError as exc:
      reasons.append(name + ':io_error:' + type(exc).__name__)
  if reasons:
    return BundlePreflight(None, tuple(reasons))
  try:
    artifacts = tuple(ModelArtifactSpec(name, _artifact_digest(directory / name)) for name in MODEL_FILES)
  except OSError as exc:
    return BundlePreflight(None, ('artifact_digest_io_error:' + type(exc).__name__,))
  return BundlePreflight(ModelBundleSpec(profile_id, device, artifacts), ())


def describe_bundle(directory: Path, device: str, reference: Path | None = None,
                    profile_id: str = 'local-bundle-v1') -> ModelBundleSpec | None:
  return bundle_preflight(directory, device, reference, profile_id).profile


def validate_profile(directory: Path, profile: ModelBundleSpec, reference: Path | None = None) -> bool:
  """Reject wrong/reordered/partial/drifted descriptions. False, never fallback.

  Expected ordinary IO/type/value failures return False. No backend, file or
  selected profile is changed; consumers own fallback and execution lifecycle.
  """
  if not isinstance(profile, ModelBundleSpec) or type(profile.artifacts) is not tuple:
    return False
  if any(not isinstance(item, ModelArtifactSpec) for item in profile.artifacts):
    return False
  if tuple(item.filename for item in profile.artifacts) != MODEL_FILES:
    return False
  if any(type(item.sha256) is not str or len(item.sha256) != 64 or
         any(c not in '0123456789abcdef' for c in item.sha256) for item in profile.artifacts):
    return False
  actual = describe_bundle(directory, profile.device, reference, profile.profile_id)
  return actual is not None and actual == profile
