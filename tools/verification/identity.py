"""Exact-path, fresh-byte identities and lexical alias validation (stdlib only).
No directory discovery, imports, alias dereference, cached hashes or execution.
"""
from pathlib import Path, PureWindowsPath
import hashlib
import ntpath
import os
import stat


def lexical_path(value):
  """Remove a recognized Windows extended prefix without following a target."""
  value = os.fspath(value)
  if value.startswith('\\\\?\\UNC\\'):
    return '\\\\' + value[8:]
  if value.startswith('\\\\?\\') and len(value) > 6 and value[5:7] == ':\\':
    return value[4:]
  return value


def nofollow_path(path):
  """Reject every existing reparse/symlink component, including the leaf."""
  # Inspect lexical components before abspath collapses '..': alias/../file
  # must not silently hide a reparse component from the no-follow check.
  requested = Path(lexical_path(path))
  if not requested.is_absolute():
    requested = Path.cwd() / requested
  current = Path(requested.anchor)
  for component in requested.parts[1:]:
    current = current / component
    try:
      value = os.lstat(current)
    except FileNotFoundError:
      continue
    if stat.S_ISLNK(value.st_mode) or getattr(value, 'st_file_attributes', 0) & 0x400:
      raise ValueError('reparse_not_followed: ' + str(current))
  return Path(os.path.abspath(requested))


def file_identity(path):
  path = nofollow_path(path)
  before = os.lstat(path)
  if not stat.S_ISREG(before.st_mode):
    raise ValueError('not_regular_file: ' + str(path))
  flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
  with os.fdopen(os.open(path, flags), 'rb') as stream:
    opened = os.fstat(stream.fileno())
    if (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
      raise ValueError('identity_changed_before_open: ' + str(path))
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after_open = os.fstat(stream.fileno())
  after = os.lstat(nofollow_path(path))
  # Windows lstat/fstat ctime has different creation/change-time semantics.
  key = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
  if key(before) != key(after_open) or key(before) != key(after):
    raise ValueError('identity_changed_during_read: ' + str(path))
  return {'path': str(path), 'kind': 'regular_file', 'bytes': after.st_size, 'sha256': digest}


def verify_paths(paths, *, root=None):
  """Read only exact requested files. Absent tombstones need explicit declaration.

  Each entry is a string, or {path, expected_absent?, sha256?}. Missing files,
  reparse objects and unsupported objects remain distinct unsuccessful rows.
  """
  base = nofollow_path(root or os.getcwd())
  rows = []
  seen = set()
  for item in paths:
    spec = {'path': item} if isinstance(item, str) else dict(item)
    name = spec['path']
    path = Path(name)
    requested = path if path.is_absolute() else base / path
    path = Path(os.path.abspath(requested))
    if path == base or base not in path.parents:
      rows.append({'path': name, 'status': 'outside_root', 'sha256': None})
      continue
    if str(path) in seen:
      rows.append({'path': name, 'status': 'duplicate_request', 'sha256': None})
      continue
    seen.add(str(path))
    try:
      nofollow_path(requested)
      if spec.get('expected_absent') is True:
        exists = os.path.lexists(path)
        rows.append({'path': name, 'status': 'unexpected_present' if exists else 'expected_absent', 'sha256': None, 'present': exists})
        continue
      identity = file_identity(path)
      status = 'passed' if spec.get('sha256', identity['sha256']) == identity['sha256'] else 'hash_mismatch'
      rows.append(dict(identity, path=name, status=status))
    except FileNotFoundError:
      rows.append({'path': name, 'status': 'missing', 'sha256': None})
    except (OSError, ValueError) as error:
      rows.append({'path': name, 'status': 'unsupported_or_unreadable', 'sha256': None, 'error': str(error)})
  return {'rows': rows, 'success': all(r['status'] in ('passed', 'expected_absent') for r in rows),
          'scope': 'exact fresh bytes; no alias target followed; not import/build/runtime qualification'}


def validate_aliases(aliases, *, root, existing=()):
  """Validate a supplied alias graph against a supplied no-follow inventory.

  No filesystem read occurs. Unknown/opaque targets never become passed. A known
  opaque object may be represented with target=None. Input names are root-relative.
  """
  win = bool(PureWindowsPath(lexical_path(root)).drive)
  mod = ntpath if win else os.path
  base = mod.normcase(mod.normpath(lexical_path(root)))
  mapping = {}
  result = []
  inventory = {mod.normcase(mod.normpath(x.replace('/', mod.sep))) for x in existing}
  for alias, target in aliases.items():
    name = mod.normcase(mod.normpath(alias.replace('/', mod.sep)))
    if mod.isabs(name) or name == '..' or name.startswith('..' + mod.sep):
      result.append({'alias': alias, 'status': 'escape'})
      continue
    if target is None:
      mapping[name] = None
      continue
    target = lexical_path(target).replace('/', mod.sep)
    absolute = mod.normcase(mod.normpath(target if mod.isabs(target) else mod.join(base, mod.dirname(name), target)))
    try:
      if mod.commonpath((base, absolute)) != base:
        raise ValueError('outside root')
      mapping[name] = mod.relpath(absolute, base)
    except ValueError:
      result.append({'alias': alias, 'status': 'escape'})
  for alias, target in mapping.items():
    current, chain = target, [alias]
    while current in mapping and current not in chain:
      chain.append(current)
      current = mapping[current]
    status = ('opaque_unknown' if current is None else 'cycle' if current in chain
              else 'passed' if current in inventory else 'target_unknown')
    result.append({'alias': alias, 'literal_target': aliases.get(alias), 'target': current,
                   'chain': chain, 'status': status, 'filesystem_followed': False})
  return {'rows': result, 'success': all(r['status'] == 'passed' for r in result)}
