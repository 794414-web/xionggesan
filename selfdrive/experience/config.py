"""Shared parameter access with explicit I/O and public keys.

Import is inert. Read-only callers inject directories/backend; no directory creation,
value materialization or native Params construction happens during reads.
"""
import math
import os
from pathlib import Path
from opendbc.feature_compat import PUBLIC_PARAM_KEYS, resolve_environment


def parameter_directories(env=None):
  env = os.environ if env is None else env
  result = []
  for path in (resolve_environment('OP_PARAM_DIR', env), os.path.expanduser('~/.comma/params/d'),
               '/data/params/d', '/cache/params/d'):
    if path and path not in result:
      result.append(path)
  return result


def read_parameter(key, directories=None):
  """Read the first present public value. Invalid or empty data blocks fallback."""
  if not isinstance(key, str) or not key or key.startswith('.') or any(c in key for c in '/\\\0'):
    raise ValueError('invalid parameter name')
  for directory in parameter_directories() if directories is None else directories:
    path = Path(directory) / key
    try:
      if path.is_symlink():
        return ''
      return path.read_bytes().strip().rstrip(b'\0').decode('utf-8').strip()
    except FileNotFoundError:
      continue
    except (OSError, UnicodeDecodeError):
      return ''
  return ''


class FeatureParams:
  """Injected public facade. Constructors/read calls never materialize defaults.

  A navigation integration can explicitly supply NavigationParamsAdapter to retain
  its characterized JSON/system semantics. Other callers can inject a minimal raw
  backend or read-only file directories. Errors remain observable via last_read.
  """
  def __init__(self, backend=None, directories=None):
    self.backend = backend
    self.directories = directories
    self.last_read = None

  def get(self, key, default=None):
    if self.backend is not None:
      value = self.backend.get(key)
      self.last_read = {'key': key, 'source': 'backend', 'error': None}
      if value is not None:
        return value
    value = read_parameter(key, self.directories)
    self.last_read = {'key': key, 'source': 'parameter_file' if value != '' else 'default',
                      'error': None if value != '' else 'missing_empty_or_invalid'}
    return value if value != '' else default

  def _typed(self, method, key, default, cast):
    if self.backend is not None and hasattr(self.backend, method):
      # This is a declared adapter boundary; preserve its current parser/defaults.
      value = (getattr(self.backend, method)(key) if default is None
               else getattr(self.backend, method)(key, default))
      self.last_read = {'key': key, 'source': 'backend', 'error': None}
      return default if value is None else value
    try:
      return cast(self.get(key, default))
    except (ValueError, TypeError, OverflowError, UnicodeDecodeError) as exc:
      self.last_read = {'key': key, 'source': 'default', 'error': type(exc).__name__}
      return default

  def get_int(self, key, default=None):
    return self._typed('get_int', key, default, int)

  def get_float(self, key, default=0.0):
    return self._typed('get_float', key, default, float)

  def get_bool(self, key, default=False):
    def parse(value):
      if isinstance(value, bytes):
        value = value.decode('utf-8', 'strict')
      if value in (True, 1, '1', 'true', 'on', 'yes'):
        return True
      if value in (False, 0, '0', 'false', 'off', 'no'):
        return False
      raise ValueError('invalid bool')
    return self._typed('get_bool', key, default, parse)

  def set(self, key, value):
    if self.backend is None:
      raise RuntimeError('writing requires an explicit parameter backend')
    return self.backend.put(key, value)

  def put(self, key, value):
    return self.set(key, value)

  def put_bool(self, key, value):
    if self.backend is None:
      raise RuntimeError('writing requires an explicit parameter backend')
    return self.backend.put_bool(key, value)

  def put_int(self, key, value):
    if self.backend is None:
      raise RuntimeError('writing requires an explicit parameter backend')
    return self.backend.put_int(key, value)

  def put_float(self, key, value):
    if self.backend is None:
      raise RuntimeError('writing requires an explicit parameter backend')
    return self.backend.put_float(key, value)
