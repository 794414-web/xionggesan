"""Refresh the existing UI car-name caches without a shell or cwd assumptions.

Each brand retains its legacy sorted CAR.config.car_docs names. Generation and
validation complete before an atomic same-directory replacement. A failed brand
keeps its old file. These are UI names, not fingerprint or vehicle acceptance.
"""
from importlib import import_module
import os
from pathlib import Path
import tempfile

CAR_LISTS = (
  ('hyundai', 'SupportedCars'), ('gm', 'SupportedCars_gm'),
  ('toyota', 'SupportedCars_toyota'), ('mazda', 'SupportedCars_mazda'),
  ('honda', 'SupportedCars_honda'), ('ford', 'SupportedCars_ford'),
  ('tesla', 'SupportedCars_tesla'), ('volkswagen', 'SupportedCars_volkswagen'),
)


def refresh_supported_cars(param_dir):
  """Return per-key errors; never truncate old caches on import/IO failure."""
  directory = Path(param_dir)
  failures = {}
  for brand, key in CAR_LISTS:
    temporary = None
    try:
      names = sorted(doc.name for platform in import_module(f'opendbc.car.{brand}.values').CAR
                     for doc in platform.config.car_docs)
      if not names or any(not isinstance(v, str) or not v.strip() or '\n' in v or '\r' in v or '\0' in v for v in names):
        raise ValueError('invalid or empty car-name list')
      data = ('\n'.join(names) + '\n').encode('utf-8')
      if len(data) > 65536:
        raise ValueError('car-name list exceeds 64 KiB')
      target = directory / key
      if target.is_symlink():
        raise ValueError('car-name cache must not be a symlink')
      try:
        if target.read_bytes() == data:
          continue
      except FileNotFoundError:
        pass
      fd, temporary = tempfile.mkstemp(prefix='.' + key + '.', dir=directory)
      with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
      os.replace(temporary, target)
      temporary = None
    except Exception as exc:
      failures[key] = type(exc).__name__ + ': ' + str(exc)
    finally:
      if temporary is not None:
        try:
          os.unlink(temporary)
        except OSError:
          pass
  return failures
