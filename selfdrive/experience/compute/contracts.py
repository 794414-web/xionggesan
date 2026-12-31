"""Data-only IO contracts shared by CPU, GPU and isolated DSP sessions."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np


class BackendError(RuntimeError):
  """No usable result was produced; callers must fallback or stop publishing."""


def file_sha256(path):
  digest = hashlib.sha256()
  with Path(path).open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


@dataclass(frozen=True)
class TensorSpec:
  name: str
  shape: tuple[int, ...]
  dtype: str

  def __post_init__(self):
    object.__setattr__(self, 'shape', tuple(self.shape))
    dtype = np.dtype(self.dtype)
    if not self.name or not isinstance(self.name, str) or len(self.shape) > 8:
      raise ValueError('tensor must have a name and a reviewed rank')
    if any(type(dim) is not int or dim <= 0 for dim in self.shape):
      raise ValueError('only positive static dimensions are accepted')
    if dtype.name not in ('uint8', 'float16', 'float32') or not dtype.isnative:
      raise ValueError('unsupported native IO dtype')
    object.__setattr__(self, 'dtype', dtype.name)
    if self.nbytes > 2 ** 32 - 1:
      raise ValueError('IO exceeds RAW buffer byte limit')

  @property
  def nbytes(self):
    return math.prod(self.shape) * np.dtype(self.dtype).itemsize

  def validate(self, value, writable=False):
    if not isinstance(value, np.ndarray):
      raise BackendError(f'{self.name}: expected ndarray without implicit casting')
    if value.shape != self.shape or value.dtype != np.dtype(self.dtype) or value.nbytes != self.nbytes:
      raise BackendError(f'{self.name}: shape/dtype/byte contract mismatch')
    if not value.flags.c_contiguous or not value.flags.aligned or (writable and not value.flags.writeable):
      raise BackendError(f'{self.name}: expected aligned dense C buffer')
    if not np.isfinite(value).all():
      raise BackendError(f'{self.name}: nonfinite tensor')


@dataclass(frozen=True)
class GraphSpec:
  name: str
  artifact: Path
  sha256: str
  inputs: tuple[TensorSpec, ...]
  outputs: tuple[TensorSpec, ...]

  def __post_init__(self):
    object.__setattr__(self, 'artifact', Path(self.artifact))
    for attr in ('inputs', 'outputs'):
      rows = tuple(getattr(self, attr))
      object.__setattr__(self, attr, rows)
      if not rows or len({row.name for row in rows}) != len(rows):
        raise ValueError('missing or duplicate tensor names')
    if not self.name or len(self.sha256) != 64 or any(c not in '0123456789abcdef' for c in self.sha256):
      raise ValueError('graph identity requires exact lowercase SHA256')

  def verify_artifact(self):
    if file_sha256(self.artifact) != self.sha256:
      raise BackendError(f'{self.name}: artifact SHA256 mismatch')


def validate_arrays(specs, values: Mapping[str, np.ndarray]):
  if not isinstance(values, Mapping) or set(values) != {row.name for row in specs}:
    raise BackendError('tensor names must exactly match contract')
  for row in specs:
    row.validate(values[row.name])


@dataclass(frozen=True)
class BackendSpec:
  backend: str
  graphs: tuple[GraphSpec, ...]
  # Read-only ModelBundleSpec from model_artifacts; compute never owns model metadata.
  profile: object | None = None
  profile_directory: Path | None = None
  threads: int = 2

  def __post_init__(self):
    object.__setattr__(self, 'graphs', tuple(self.graphs))
    if self.backend not in ('CPU', 'GPU', 'DSP') or not self.graphs or self.threads < 1:
      raise ValueError('invalid backend session')
    if len({graph.name for graph in self.graphs}) != len(self.graphs):
      raise ValueError('duplicate graph names')


@dataclass(frozen=True)
class InferenceResult:
  outputs: Mapping[str, np.ndarray]
  backend: str
  graph: str
  stamp: object
  # load is a once-per-session cost. total is validation+owned input/output copies+execute.
  load_ns: int
  input_copy_ns: int
  execute_ns: int
  output_copy_ns: int
  total_ns: int
  native_execute_ns: int | None = None
