#!/usr/bin/env python3
"""Read-only dependency/profile metadata. This module never imports a subject.

Exit 0 means the requested metadata obligations are present, not that a driver,
native import, build, UI or vehicle has run. Missing/unknown requirements exit 2.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import struct
import sys
import sysconfig
import tomllib
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SHA256 = re.compile(r'[0-9a-f]{64}\Z')
MPC_GENERATED_ALIAS = {'path':'third_party/acados/x86_64/lib/libqpOASES_e.so', 'target':'libqpOASES_e.so.3.1',
                       'target_bytes':262824, 'target_sha256':'a6abea4815e3f03cff06fe8a9602e97f9acf102f18f803571460a94595b93be4',
                       'elf_machine':62, 'elf_class':64}


def digest(path: Path) -> str:
  value = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      value.update(block)
  return value.hexdigest()


def relative_path(value: str) -> str:
  if not isinstance(value, str) or not value or '\\' in value or '\0' in value or ':' in value:
    raise ValueError('invalid portable relative path')
  parts = value.split('/')
  if value.startswith('/') or any(p in ('', '.', '..') for p in parts):
    raise ValueError('path escape/non-canonical path: ' + value)
  return str(PurePosixPath(value))


def inside(root: Path, path: Path) -> bool:
  try:
    path.relative_to(root)
    return True
  except ValueError:
    return False


def member(root: Path, value: str) -> Path:
  """Resolve internal aliases only; external, broken and cyclic aliases fail."""
  path = root / relative_path(value)
  resolved = path.resolve(strict=True)
  if not inside(root, resolved):
    raise ValueError('alias escapes profile root: ' + value)
  return resolved


def read_json(path: Path) -> dict:
  with path.open(encoding='utf-8') as stream:
    value = json.load(stream)
  if not isinstance(value, dict):
    raise ValueError('JSON object required: ' + str(path))
  return value


def elf_metadata(path: Path) -> dict:
  """Parse ELF headers and DT_NEEDED/RPATH without loading or executing it."""
  with path.open('rb') as stream:
    ident = stream.read(16)
    if len(ident) != 16 or ident[:4] != b'\x7fELF' or ident[4] not in (1, 2) or ident[5] not in (1, 2):
      raise ValueError('not a supported ELF file')
    bits = 64 if ident[4] == 2 else 32
    endian = '<' if ident[5] == 1 else '>'
    fmt = endian + ('HHIQQQIHHHHHH' if bits == 64 else 'HHIIIIIHHHHHH')
    raw = stream.read(struct.calcsize(fmt))
    if len(raw) != struct.calcsize(fmt):
      raise ValueError('truncated ELF header')
    header = struct.unpack(fmt, raw)
    phoff, phentsize, phnum = header[4], header[8], header[9]
    if phnum > 4096:
      raise ValueError('ELF program-header budget exceeded')
    segments = []
    pfmt = endian + ('IIQQQQQQ' if bits == 64 else 'IIIIIIII')
    expected = struct.calcsize(pfmt)
    if phnum and phentsize < expected:
      raise ValueError('bad ELF program-header size')
    for i in range(phnum):
      stream.seek(phoff + i * phentsize)
      data = stream.read(expected)
      if len(data) != expected:
        raise ValueError('truncated ELF program header')
      fields = struct.unpack(pfmt, data)
      if bits == 64:
        ptype, _, offset, address, _, size, _, _ = fields
      else:
        ptype, offset, address, _, size, _, _, _ = fields
      segments.append((ptype, offset, address, size))
    dynamic = next((s for s in segments if s[0] == 2), None)
    entries = []
    if dynamic:
      if dynamic[3] > 16 * 1024 * 1024:
        raise ValueError('ELF dynamic-table budget exceeded')
      stream.seek(dynamic[1])
      efmt = endian + ('qQ' if bits == 64 else 'iI')
      esize = struct.calcsize(efmt)
      for _ in range(dynamic[3] // esize):
        data = stream.read(esize)
        if len(data) != esize:
          raise ValueError('truncated ELF dynamic table')
        tag, val = struct.unpack(efmt, data)
        if tag == 0:
          break
        entries.append((tag, val))
    needed, paths = [], []
    straddress = next((v for t, v in entries if t == 5), None)
    strsize = next((v for t, v in entries if t == 10), 0)
    if entries:
      mapping = next((s for s in segments if s[0] == 1 and straddress is not None and s[2] <= straddress < s[2] + s[3]), None)
      if mapping is None or not 0 < strsize <= 32 * 1024 * 1024:
        raise ValueError('missing/bad ELF string table')
      stream.seek(mapping[1] + straddress - mapping[2])
      strings = stream.read(strsize)
      if len(strings) != strsize:
        raise ValueError('truncated ELF string table')
      for tag, val in entries:
        if tag in (1, 15, 29):
          if val >= len(strings) or b'\0' not in strings[val:]:
            raise ValueError('bad ELF string index')
          text = strings[val:strings.index(b'\0', val)].decode('utf-8')
          (needed if tag == 1 else paths).append(text)
    return {'class': bits, 'machine': header[1], 'machine_name': {62: 'x86_64', 183: 'aarch64'}.get(header[1], str(header[1])),
            'type': header[0], 'needed': needed, 'rpaths': paths}


def module_location(name: str, paths=None):
  """Resolve each leaf against explicit paths without importing any parent.

  A dotted fullname makes PathFinder's namespace path consult sys.modules for
  its parent. Those parents deliberately are not imported here, so query the
  leaf at each already-resolved level and materialize its search paths now.
  """
  if not re.fullmatch(r'[A-Za-z_]\w*(\.[A-Za-z_]\w*)*', name):
    raise ValueError('invalid module name')
  search = list(sys.path if paths is None else paths)
  spec = None
  parts = name.split('.')
  for index, part in enumerate(parts):
    spec = importlib.machinery.PathFinder.find_spec(part, search)
    if spec is None:
      return None
    locations = spec.submodule_search_locations
    if index < len(parts)-1 and locations is None:
      return None
    search = list(locations) if locations is not None else None
  return spec.origin if spec is not None else None


def _issue(rows, code, subject, detail):
  rows.append({'code': code, 'subject': subject, 'detail': str(detail)})


def _file_row(root, row, issues):
  name = row['path']
  try:
    path = member(root, name)
    if not stat.S_ISREG(path.stat().st_mode):
      raise ValueError('regular file required')
    observed = {'path': name, 'bytes': path.stat().st_size, 'sha256': digest(path)}
    if row.get('bytes') is not None and observed['bytes'] != row['bytes']:
      _issue(issues, 'size_mismatch', name, observed['bytes'])
    expected = row.get('sha256')
    if not isinstance(expected, str) or not SHA256.fullmatch(expected):
      _issue(issues, 'unbound_digest', name, 'required member needs an exact SHA-256')
    elif observed['sha256'] != expected:
      _issue(issues, 'digest_mismatch', name, observed['sha256'])
    if row.get('elf_machine') is not None:
      observed['elf'] = elf_metadata(path)
      if observed['elf']['machine'] != row['elf_machine']:
        _issue(issues, 'wrong_elf_machine', name, observed['elf'])
    return observed
  except (OSError, RuntimeError, ValueError, UnicodeError) as exc:
    _issue(issues, 'missing_or_unsafe_member', name, exc)
    return {'path': name, 'state': 'blocked'}


def check_aliases(root: Path, aliases: list, issues: list) -> list:
  observed = []
  seen = set()
  for row in aliases:
    name, target = relative_path(row['path']), row['target']
    if name in seen:
      _issue(issues, 'duplicate_alias', name, 'one row per alias required')
      continue
    seen.add(name)
    path = root / name
    try:
      if not path.is_symlink():
        raise ValueError('portable relative symlink required; opaque Windows reparse is unknown')
      actual = os.readlink(path)
      if os.path.isabs(actual) or '\\' in actual or ':' in actual or actual != target:
        raise ValueError('alias target differs or is not relative')
      resolved = path.resolve(strict=True)
      if not inside(root, resolved):
        raise ValueError('alias escape')
      observed.append({'path': name, 'target': actual, 'resolved': resolved.relative_to(root).as_posix()})
    except (OSError, RuntimeError, ValueError) as exc:
      _issue(issues, 'alias_invalid', name, exc)
  return observed


def check_generated_aliases(root: Path, rows: list, issues: list, *, required=False) -> list:
  """Generated native link names are separate from the original source aliases."""
  if required and rows != [MPC_GENERATED_ALIAS]:
    _issue(issues,'generated_alias_missing_or_unbound','qpOASES_e','exact generated alias and target identity required')
  observed=[]
  for row in rows:
    try:
      if row != MPC_GENERATED_ALIAS:raise ValueError('only exact task-bound MPC alias is supported')
      path=root/relative_path(row['path'])
      for parent in (path.parent,*path.parent.parents):
        if parent==root:break
        if parent.is_symlink():raise ValueError('generated alias parent must be ordinary')
      if not path.is_symlink() or os.readlink(path)!=row['target']:
        raise ValueError('exact relative generated alias required')
      target=path.parent/row['target']
      info=target.lstat()
      if not stat.S_ISREG(info.st_mode) or target.is_symlink():raise ValueError('generated alias target must be regular')
      resolved=target.resolve(strict=True)
      if not inside(root,resolved) or path.resolve(strict=True)!=resolved:raise ValueError('generated alias escape/cycle')
      if info.st_size!=row['target_bytes'] or digest(target)!=row['target_sha256']:
        raise ValueError('generated alias target identity drift')
      meta=elf_metadata(target)
      if meta['machine']!=row['elf_machine'] or meta['class']!=row['elf_class']:
        raise ValueError('generated alias target ABI mismatch')
      observed.append({**row,'resolved':resolved.relative_to(root).as_posix()})
    except (OSError,RuntimeError,ValueError,KeyError) as exc:
      _issue(issues,'generated_alias_invalid',row.get('path','unknown'),exc)
  return observed


def resource_references(root: Path, qrcs: list[str], languages: str | None, issues: list) -> list[str]:
  refs = set()
  for value in qrcs:
    try:
      path = member(root, value)
      for item in ET.parse(path).getroot().iter('file'):
        if not item.text:
          raise ValueError('empty qrc file reference')
        resolved = (path.parent / item.text).resolve(strict=True)
        if not inside(root, resolved) or not resolved.is_file():
          raise ValueError('qrc reference escape/non-file')
        refs.add(resolved.relative_to(root).as_posix())
    except (OSError, RuntimeError, ValueError, ET.ParseError) as exc:
      _issue(issues, 'qrc_unresolved', value, exc)
  if languages:
    try:
      path = member(root, languages)
      names = read_json(path)
      for name in names.values():
        if not isinstance(name, str) or '/' in name or '\\' in name or '..' in name:
          raise ValueError('invalid language id')
        for suffix in ('.ts', '.qm'):
          resolved = member(root, str(PurePosixPath(languages).parent / (name + suffix)))
          refs.add(resolved.relative_to(root).as_posix())
    except (OSError, RuntimeError, ValueError) as exc:
      _issue(issues, 'translation_unresolved', languages, exc)
  return sorted(refs)


def check_closure(root: Path, manifest: dict, profile_id: str) -> dict:
  issues, files = [], []
  spec = manifest.get('profiles', {}).get(profile_id)
  if not isinstance(spec, dict):
    return {'profile': profile_id, 'success': False, 'issues': [{'code': 'unknown_closure_profile', 'subject': profile_id, 'detail': 'not declared'}]}
  seen = set()
  for row in spec.get('members', []):
    if row['path'] in seen:
      _issue(issues, 'duplicate_member', row['path'], 'duplicate closure input')
    seen.add(row['path'])
    files.append(_file_row(root, row, issues))
  if spec.get('state') != 'bound':
    _issue(issues, 'profile_unbound', profile_id, spec.get('state', 'missing state'))
  for missing in spec.get('unresolved', []):
    _issue(issues, 'unresolved_requirement', profile_id, missing)
  inventory = spec.get('inventory')
  generated_required = bool(spec.get('generated_aliases_required')) or profile_id in ('linux_x86_64_native_headless','linux_x86_64_ui')
  generated_checked = False
  if inventory:
    observed = _file_row(root, inventory, issues)
    files.append(observed)
    if observed.get('state') != 'blocked':
      try:
        bound = read_json(member(root, inventory['path']))
        if not bound.get('complete') or bound.get('profile') != profile_id:
          raise ValueError('complete inventory for this profile required')
        for row in bound['files']:
          if row['path'] in seen:
            raise ValueError('inventory/member overlap: ' + row['path'])
          seen.add(row['path'])
          files.append(_file_row(root, row, issues))
        check_aliases(root, bound.get('aliases', []), issues)
        check_generated_aliases(root,bound.get('generated_aliases',[]),issues,
                                required=generated_required or bool(bound.get('generated_aliases_required')))
        generated_checked = True
      except (OSError, RuntimeError, ValueError, KeyError) as exc:
        _issue(issues, 'inventory_invalid', inventory['path'], exc)
  aliases = check_aliases(root, spec.get('aliases', []), issues)
  if generated_required and not generated_checked:
    check_generated_aliases(root,[],issues,required=True)
  refs = resource_references(root, spec.get('qrc', []), spec.get('languages'), issues)
  for ref in refs:
    if ref not in seen:
      _issue(issues, 'resource_not_byte_bound', ref, 'qrc/translation reference must occur in closure')
  for record in spec.get('build_receipts', []):
    observed = _file_row(root, record, issues)
    files.append(observed)
    if observed.get('state') != 'blocked':
      try:
        receipt = read_json(member(root, record['path']))
        if receipt.get('status') != 'passed' or receipt.get('actual_exit_code') != 0:
          raise ValueError('actual successful build/smoke receipt required')
      except (OSError, ValueError) as exc:
        _issue(issues, 'build_not_passed', record['path'], exc)
  if spec.get('runnable') and not spec.get('build_receipts'):
    _issue(issues, 'no_execution_evidence', profile_id, 'runnable profiles require actual build and consumer receipts')
  return {'profile': profile_id, 'success': not issues, 'issues': issues, 'files': files, 'aliases': aliases, 'resource_references': refs,
          'level': 'metadata_current_bytes', 'native_import_executed': False, 'driver_executed': False}


def check(root: Path, profile_id: str, *, table: dict | None = None, closure: dict | None = None,
          distribution_version=None, search_paths=None, tool_manifest: dict | None = None,
          closure_path: Path | None = None) -> dict:
  root = root.resolve(strict=True)
  table = read_json(root / 'tools/runtime_profiles.json') if table is None else table
  profile_id = table.get('requirements', {}).get(profile_id, profile_id)
  issues, packages, modules, tools = [], [], [], []
  spec = table.get('profiles', {}).get(profile_id)
  if not isinstance(spec, dict):
    return {'profile': profile_id, 'success': False, 'issues': [{'code': 'unknown_profile', 'subject': profile_id, 'detail': 'explicit profile required'}]}
  components = []
  visited = set()
  def expand(name):
    if name in visited:
      return
    visited.add(name)
    component = table.get('components', {}).get(name)
    if not isinstance(component, dict):
      _issue(issues, 'unknown_component', name, 'missing profile component')
      return
    for parent in component.get('requires', []):
      expand(parent)
    components.append(component)
  for name in spec.get('components', []):
    expand(name)
  expected = spec.get('platform', {})
  actual = {'system': platform.system(), 'machine': platform.machine(), 'python': f'{sys.version_info.major}.{sys.version_info.minor}',
            'soabi': sysconfig.get_config_var('SOABI')}
  for key, value in expected.items():
    if actual.get(key) != value:
      _issue(issues, 'platform_mismatch', key, {'expected': value, 'actual': actual.get(key)})
  version = distribution_version or importlib.metadata.version
  package_seen, module_seen, tool_seen = set(), set(), set()
  consumer_requirements = []
  if tool_manifest is None and any(c.get('tools') for c in components):
    try:
      tool_manifest = read_json(root / '.native/toolchain.json')
    except (OSError, ValueError) as exc:
      _issue(issues, 'toolchain_unbound', '.native/toolchain.json', exc)
      tool_manifest = {}
  artifact_plan = None
  artifact_plan_digest = None
  if any(pinned == '@artifact-plan' for c in components for pinned in c.get('tools', {}).values()):
    try:
      artifact_path = member(root,(tool_manifest or {}).get('artifact_plan_path','.native/artifact_plan.json'))
      artifact_plan_digest = digest(artifact_path)
      artifact_plan = read_json(artifact_path)
      if (tool_manifest or {}).get('artifact_plan_sha256') != artifact_plan_digest:
        raise ValueError('toolchain does not bind exact artifact plan SHA')
    except (OSError, RuntimeError, ValueError) as exc:
      _issue(issues, 'toolchain_plan_unbound', '.native/artifact_plan.json', exc)
      artifact_plan = {}
  for component in components:
    for name, pinned in component.get('packages', {}).items():
      if name in package_seen:
        continue
      package_seen.add(name)
      try:
        observed = version(name)
        packages.append({'name': name, 'expected': pinned, 'version': observed})
        if observed != pinned:
          _issue(issues, 'package_version_mismatch', name, {'expected': pinned, 'actual': observed})
      except importlib.metadata.PackageNotFoundError:
        _issue(issues, 'package_missing', name, pinned)
    module_rows = [*component.get('modules', []), *component.get('required_modules', [])]
    for item in module_rows:
      name = item['name']
      if name in module_seen:
        continue
      module_seen.add(name)
      try:
        paths = list(search_paths if search_paths is not None else [str(root), *sys.path])
        origin = module_location(name, paths)
        if not origin or not Path(origin).is_file():
          raise ValueError('module spec/file unavailable without imports')
        row = {'name': name, 'origin': origin, 'sha256': digest(Path(origin)),
               'api_obligations': item.get('api_obligations', []), 'API_executed': False}
        if item.get('native'):
          row['elf'] = elf_metadata(Path(origin))
          if row['elf']['machine'] != 62 or row['elf']['class'] != 64:
            _issue(issues, 'native_abi_mismatch', name, row['elf'])
          if not inside(root, Path(origin).resolve()) and item.get('owned', True):
            _issue(issues, 'native_outside_candidate', name, origin)
        elif item.get('owned', False) and not inside(root, Path(origin).resolve()):
          _issue(issues, 'module_outside_candidate', name, origin)
        modules.append(row)
      except (OSError, RuntimeError, ValueError, UnicodeError) as exc:
        if not item.get('optional', False):
          _issue(issues, 'module_missing_or_incompatible', name, exc)
        else:
          modules.append({'name': name, 'state': 'optional_missing', 'detail': str(exc)})
    for name, pinned in component.get('tools', {}).items():
      if name in tool_seen:
        continue
      tool_seen.add(name)
      observed = (tool_manifest or {}).get('tools', {}).get(name)
      executable = shutil.which(name)
      if not executable or not observed:
        _issue(issues, 'tool_missing_or_unbound', name, 'PATH presence and artifact/version record are both required')
        continue
      try:
        path = Path(executable).resolve(strict=True)
        expected_version = pinned
        if pinned == '@artifact-plan':
          plan_row = next((row for row in artifact_plan.get('toolchain', []) if row.get('name') == name), None)
          if plan_row is None or not plan_row.get('version'):
            raise ValueError('exact version absent from pinned artifact plan')
          expected_version = plan_row['version']
          if observed.get('planned_version') != expected_version:
            raise ValueError('toolchain row differs from exact artifact plan version')
        if observed.get('version') != expected_version or Path(observed['path']).resolve(strict=True) != path or observed.get('sha256') != digest(path):
          raise ValueError('tool artifact/version/path drift')
        tools.append({'name': name, **observed})
      except (OSError, RuntimeError, ValueError, KeyError) as exc:
        _issue(issues, 'tool_identity_mismatch', name, exc)
    consumer_requirements.extend(component.get('native_consumers', []))
  for row in spec.get('files', []):
    try:
      member(root, row)
    except (OSError, RuntimeError, ValueError) as exc:
      _issue(issues, 'source_missing', row, exc)
  closure_result = None
  if spec.get('closure'):
    try:
      selected_closure_path = (root/'release/runtime_closure.json') if closure_path is None else closure_path
      closure_result = check_closure(root, read_json(selected_closure_path) if closure is None else closure, spec['closure'])
      issues.extend(closure_result['issues'])
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
      _issue(issues, 'closure_unavailable', profile_id, exc)
  return {'schema_version': 1, 'profile': profile_id, 'root': str(root), 'success': not issues, 'status': 'ready_metadata' if not issues else 'blocked',
          'issues': issues, 'platform': actual, 'packages': packages, 'modules': modules, 'tools': tools, 'closure': closure_result,
          'native_consumers': consumer_requirements,
          'metadata_only': True, 'native_import_executed': False, 'driver_executed': False, 'device_accessed': False}


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', type=Path, default=ROOT)
  parser.add_argument('--metadata-only', action='store_true', required=True)
  parser.add_argument('--closure-manifest', type=Path)
  select = parser.add_mutually_exclusive_group(required=True)
  select.add_argument('--require')
  select.add_argument('--profile')
  args = parser.parse_args(argv)
  try:
    selected_closure = args.closure_manifest
    if selected_closure is not None and not selected_closure.is_absolute():
      selected_closure = args.root/selected_closure
    result = check(args.root, args.require or args.profile, closure_path=selected_closure)
  except (OSError, RuntimeError, ValueError, KeyError, tomllib.TOMLDecodeError) as exc:
    result = {'success': False, 'status': 'blocked', 'issues': [{'code': 'invalid_contract', 'detail': str(exc)}], 'metadata_only': True}
  print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
  return 0 if result['success'] else 2


if __name__ == '__main__':
  raise SystemExit(main())
