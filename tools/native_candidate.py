#!/usr/bin/env python3
"""One owned Linux candidate entry: environment, native, then exact-SHA overlay.

Use `python -B -m tools.native_candidate --help` from a bound source root.
No production SCons/manager/launcher is ever run. Every executable child goes
through the independently verified shared capture API. Gate receipts are inputs,
not a command-line claim that verification passed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from pathlib import PureWindowsPath
import posixpath
import re
import shutil
import stat
import sys
import tarfile
import time
import tomllib
import urllib.parse
import urllib.request
import zipfile

PRIVATE_ROOT = Path('/root/op_native_candidate/t31_v1')
SOURCE_ROOT = Path(__file__).resolve().parents[1]
_CHECKER_CACHE = {}
DOWNLOAD_LIMIT = 8 * 1024**3
TOTAL_LIMIT = 40 * 1024**3
TOTAL_SECONDS = 8 * 3600
BUILD_SECONDS = 90 * 60
OFFICIAL_HOSTS = frozenset(('github.com', 'objects.githubusercontent.com', 'release-assets.githubusercontent.com',
                            'files.pythonhosted.org', 'pypi.org', 'capnproto.org', 'archive.ubuntu.com',
                            'security.ubuntu.com', 'ports.ubuntu.com'))
GENERATED_ROLES = ('cereal/gen/cpp/', 'cereal/services.h', 'common/params_pyx.so', 'msgq_repo/',
                   'selfdrive/modeld/models/commonmodel_pyx.so', 'selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/',
                   'selfdrive/assets/assets.cc', 'selfdrive/assets/translations_assets.qrc',
                   'selfdrive/ui/translations/', 'panda/board/obj/', 'selfdrive/ui/ui', 'release/runtime_closure.json',
                   'common/params_pyx.cpp', 'msgq_repo/msgq/ipc_pyx.cpp', 'msgq_repo/msgq/visionipc/visionipc_pyx.cpp',
                     'selfdrive/modeld/models/commonmodel_pyx.cpp', '.native/t72_build_environment.py',
                    'common/transformations/transformations.so', 'common/transformations/transformations.cpp',
                     'common/transformations/transformations.o', 'common/transformations/coordinates.o',
                     'common/transformations/orientation.o', 'common/transformations/libtransformations.a',
                     'third_party/acados/x86_64/lib/libqpOASES_e.so')
MPC_LINK = {'path':'third_party/acados/x86_64/lib/libqpOASES_e.so', 'target':'libqpOASES_e.so.3.1',
            'target_bytes':262824, 'target_sha256':'a6abea4815e3f03cff06fe8a9602e97f9acf102f18f803571460a94595b93be4',
            'elf_machine':62, 'elf_class':64}
MPC_SNAPSHOT_SHA = '6e1257d956b14938bdb43087758d70ca277b618d897aa8ce2d4c20e98e795c98'
BUILD_HELPER_SHA = '9b45dee985abaef3e47ff8bcb120f0d939643e477045179e94873816e3b4915c'
T72_EVIDENCE = Path('/mnt/e/Downloads/OP (1)/OP完整性提升_20261212/implementation/native_current')


def _checker():
  # SOURCE_ROOT is fixed by this module's resolved __file__. Re-resolving it on
  # every per-file helper call crosses /mnt/e unnecessarily during provisioning.
  key = str(SOURCE_ROOT)
  if key in _CHECKER_CACHE:
    return _CHECKER_CACHE[key]
  spec = importlib.util.spec_from_file_location('candidate_metadata', SOURCE_ROOT/'tools/runtime_preflight.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  _CHECKER_CACHE[key] = module
  return module


def sha(path):
  value = hashlib.sha256()
  with Path(path).open('rb') as stream:
    for block in iter(lambda:stream.read(1024*1024),b''):
      value.update(block)
  return value.hexdigest()


def new_json(path, value):
  with Path(path).open('x', encoding='utf-8') as stream:
    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())


def read_json(path):
  with Path(path).open(encoding='utf-8') as stream:
    return json.load(stream)


def exact_json(path, value):
  """Create once or verify the same immutable operational witness, never rewrite."""
  path = Path(path)
  if path.exists() or path.is_symlink():
    if path.is_symlink() or read_json(path) != value:
      raise RuntimeError('existing continuation witness differs: '+str(path))
  else:
    new_json(path, value)


def validate_lock_extras(source: Path):
  """Require CPU/vision test extras without changing core/default selection."""
  with (source/'pyproject.toml').open('rb') as stream:
    project = tomllib.load(stream)
  with (source/'uv.lock').open('rb') as stream:
    lock = tomllib.load(stream)
  optional = project.get('project',{}).get('optional-dependencies',{})
  group = optional.get('compute-testing')
  packages = [p for p in lock.get('package',[]) if p.get('name') == 'openpilot']
  if len(packages) != 1:
    raise ValueError('uv.lock must have one project root package')
  root_group = packages[0].get('optional-dependencies',{}).get('compute-testing')
  version_pin = any(isinstance(item,str) and item.startswith('onnxruntime ==1.20.1') and 'platform_system' in item and 'platform_machine' in item and 'python_version' in item for item in (group or []))
  if not version_pin or not root_group:
    raise ValueError('pyproject/uv.lock missing exact Linux cp312 CPU compute-testing extra')
  runtime = [p for p in lock.get('package',[]) if p.get('name') == 'onnxruntime' and p.get('version') == '1.20.1']
  if len(runtime) != 1:
    raise ValueError('uv.lock does not contain exactly onnxruntime 1.20.1')
  wheels = runtime[0].get('wheels',[])
  selected = [row for row in wheels if 'cp312-cp312' in row.get('url','') and 'manylinux' in row.get('url','') and 'x86_64' in row.get('url','')]
  if len(selected) != 1 or not selected[0].get('hash','').startswith('sha256:') or 'files.pythonhosted.org' not in selected[0].get('url',''):
    raise ValueError('onnxruntime must have one official pinned cp312 manylinux x86_64 CPU wheel')
  numpy = [p for p in lock.get('package',[]) if p.get('name') == 'numpy' and p.get('version') == '2.1.3']
  if len(numpy) != 1:
    raise ValueError('locked NumPy must remain exactly 2.1.3')
  if optional.get('vision-testing') != ['opencv-python-headless ==4.11.0.86'] or not packages[0].get('optional-dependencies',{}).get('vision-testing'):
    raise ValueError('explicit pinned vision-testing root extra required')
  vision = [p for p in lock.get('package',[]) if p.get('name') == 'opencv-python-headless' and p.get('version') == '4.11.0.86']
  if len(vision) != 1 or not any('0e0a27c19dd1f40ddff94976cfe43066fbbe9dfbb2ec1907d66c19caef42a57b' in row.get('hash','') for row in vision[0].get('wheels',[])):
    raise ValueError('official pinned vision wheel absent from lock')
  return {'extra':'compute-testing','onnxruntime':'1.20.1','wheel_sha256':selected[0]['hash'].split(':',1)[1],
          'wheel_url':selected[0]['url'],'numpy':'2.1.3','vision-testing':'4.11.0.86'}


def _reparse(path: Path, info):
  is_junction = getattr(path, 'is_junction', None)
  return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 0x400) or bool(is_junction and is_junction())


def _hash_nofollow(path: Path):
  before = path.lstat()
  if not stat.S_ISREG(before.st_mode) or _reparse(path,before):
    raise ValueError('source inventory accepts only nofollow regular files: '+str(path))
  flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
  fd = os.open(str(path), flags)
  value = hashlib.sha256()
  count = 0
  try:
    opened = os.fstat(fd)
    key = lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
    if key(opened) != key(before):
      raise RuntimeError('source changed before hash: '+str(path))
    while True:
      block = os.read(fd, 1024*1024)
      if not block:
        break
      count += len(block)
      value.update(block)
    after_fd = os.fstat(fd)
  finally:
    os.close(fd)
  after = path.lstat()
  if key(before) != key(after_fd) or key(before) != key(after):
    raise RuntimeError('source changed during hash: '+str(path))
  return {'bytes':count,'sha256':value.hexdigest()}


def _wsl_path(path: Path):
  windows = PureWindowsPath(str(path.resolve()))
  if not windows.drive or not windows.drive.endswith(':'):
    raise ValueError('Windows source path needs one local drive for WSL mapping')
  drive = windows.drive[0].lower()
  return '/mnt/'+drive+'/'+ '/'.join(windows.parts[1:]).replace('\\','/')


def inventory_source(source: Path, output: Path):
  """Fresh nofollow source inventory plus an internal relative 11-alias graph."""
  source = source.resolve(strict=True)
  source_info = source.lstat()
  if not stat.S_ISDIR(source_info.st_mode) or _reparse(source, source_info):
    raise ValueError('CP source root must be an ordinary directory')
  files, directories, aliases = [], {'.'}, {}
  total = 0
  for current, children, names in os.walk(source, topdown=True, followlinks=False):
    current_path = Path(current)
    rel_dir = current_path.relative_to(source).as_posix()
    dirs_to_walk = []
    for name in sorted(children):
      path = current_path/name
      info = path.lstat()
      rel = path.relative_to(source).as_posix()
      if _reparse(path, info):
        aliases[rel] = {'raw_target':os.readlink(path),'directory':True}
      else:
        if not stat.S_ISDIR(info.st_mode):
          raise ValueError('non-directory object in source directory list: '+rel)
        directories.add(rel)
        dirs_to_walk.append(name)
    children[:] = dirs_to_walk
    for name in sorted(names):
      path = current_path/name
      info = path.lstat()
      rel = path.relative_to(source).as_posix()
      if _reparse(path, info):
        aliases[rel] = {'raw_target':os.readlink(path),'directory':False}
        continue
      row = _hash_nofollow(path)
      total += row['bytes']
      files.append({'path':rel,**row})
  alias_rows = []
  for alias, row in sorted(aliases.items()):
    raw = row['raw_target']
    # Windows os.readlink exposes an internal NT extended-length prefix. It
    # identifies the same local drive, not an external alias or another volume.
    if raw.startswith('\\\\?\\'):
      raw = raw[4:]
    win_target = PureWindowsPath(raw)
    if win_target.is_absolute():
      if win_target.drive.lower() != PureWindowsPath(str(source)).drive.lower():
        raise ValueError('source alias points to a different drive: '+alias)
      target_abs = Path(str(win_target))
      target_root_relative = os.path.relpath(target_abs, source).replace('\\','/')
      raw = posixpath.relpath(target_root_relative, posixpath.dirname(alias) or '.')
    else:
      raw = raw.replace('\\','/')
    target = posixpath.normpath(posixpath.join(posixpath.dirname(alias), raw))
    if target == '..' or target.startswith('../') or target.startswith('/') or ':' in target:
      raise ValueError('source alias escapes its root: '+alias)
    row['target'] = raw
    row['resolved_lexical'] = '.' if target == '.' else target
    alias_rows.append({'path':alias,'target':raw,'directory':row['directory']})
  alias_map = {name:value['resolved_lexical'] for name,value in aliases.items()}
  existing = directories | {row['path'] for row in files} | set(aliases)
  def resolve(rel, stack=()):
    parts = [] if rel in ('','.') else rel.split('/')
    for index in range(1,len(parts)+1):
      prefix='/'.join(parts[:index])
      if prefix in alias_map:
        if prefix in stack:
          raise ValueError('alias cycle: '+prefix)
        suffix=parts[index:]
        return resolve(posixpath.normpath(posixpath.join(alias_map[prefix],*suffix)),(*stack,prefix))
    return rel or '.'
  for name in alias_map:
    resolved=resolve(name)
    if resolved not in existing and resolved != '.':
      raise ValueError('broken internal alias target: '+name+' -> '+resolved)
  if len(alias_rows) != 11:
    raise ValueError('expected exactly 11 current aliases; observed '+str(len(alias_rows)))
  if total > TOTAL_LIMIT:
    raise RuntimeError('current source input set exceeds 40GiB private budget')
  rows = {'schema_version':1,'complete':True,'source_root':_wsl_path(source),
          'source_root_windows':str(source),'files':sorted(files,key=lambda item:item['path']),
          'aliases':alias_rows,'vendor_commit':'unknown','regular_files':len(files),'total_bytes':total,
          'external_inputs':[],
          'inventory_scope':'exact finite nofollow regular files and exact internal aliases; no directory claim'}
  out = Path(output)
  out.parent.mkdir(parents=True,exist_ok=True)
  with out.open('x',encoding='utf-8') as stream:
    json.dump(rows,stream,ensure_ascii=False,indent=2)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())
  return rows


def require_gate(path, expected_sha):
  if not re.fullmatch('[0-9a-f]{64}', expected_sha) or sha(path) != expected_sha:
    raise ValueError('independent gate receipt SHA mismatch')
  value = read_json(path)
  # V0 verdict/report layouts may wrap their result; no arbitrary exit0 receipt.
  if value.get('gate') != 'V0' or value.get('verdict') != 'pass' or value.get('independent') is not True:
    raise ValueError('captain-bound independent V0 pass receipt required')
  return {'path': str(Path(path).resolve()), 'sha256': expected_sha}


def owner(root: Path, token: str):
  if root != PRIVATE_ROOT or root.is_symlink():
    raise ValueError('exact exclusive private root required')
  value = read_json(root/'owner.json')
  if value.get('owner_token') != token or value.get('root') != str(root) or value.get('package') != 'I0':
    raise ValueError('private root owner mismatch; do not take over or clean')
  return value


def create_owned_root(root: Path, token: str, gate: dict, capture_sha256: str):
  if root != PRIVATE_ROOT or not re.fullmatch('[A-Za-z0-9_-]{16,96}', token):
    raise ValueError('exact private root and explicit exclusive token required')
  if not re.fullmatch('[0-9a-f]{64}', capture_sha256):
    raise ValueError('I5-reviewed capture.py SHA-256 is required')
  if root.exists() or root.is_symlink():
    raise FileExistsError('private candidate already exists: stop; never adopt/clean')
  root.parent.mkdir(parents=True, exist_ok=True)
  root.mkdir(mode=0o700, exist_ok=False)
  for part in ('bin', 'downloads', 'wheels', 'sysroot', 'build', 'vendor', 'output', 'retained-incompatible', 'env'):
    (root/part).mkdir(mode=0o700)
  value = {'schema_version': 1, 'package': 'I0', 'root': str(root), 'owner_token': token,
           'created_unix_ns': time.time_ns(), 'gate': gate, 'generated_write_roles': GENERATED_ROLES,
           'capture_sha256': capture_sha256, 'production_source_read_only': True}
  new_json(root/'owner.json', value)
  return value


def active_environment_controllers(token):
  matches = []
  for item in Path('/proc').iterdir():
    if not item.name.isdigit() or int(item.name)==os.getpid():
      continue
    try:
      argv = (item/'cmdline').read_bytes().split(b'\0')
      if b'tools.native_candidate' in argv and b'environment' in argv and token.encode() in argv:
        matches.append(int(item.name))
    except (FileNotFoundError,ProcessLookupError):
      pass
  return matches


def resume_environment(root, token, gate, capture_sha256, request_path, source_manifest, plan_path):
  """A new, explicit same-task continuation; never adopt a foreign candidate.

  The old execution and plan stay immutable. Only three I0 tooling inputs may
  be replaced after the complete preimage batch passes. Downloads are verified
  independently below; an incomplete original is retained under its own name.
  """
  value = owner(root, token)
  request = read_json(request_path)
  if (request.get('kind') != 't69_same_owner_environment_resume' or request.get('task') != 't69'
      or request.get('root') != str(root) or request.get('owner_token') != token
      or value.get('capture_sha256') != capture_sha256 or value.get('gate') != gate):
    raise ValueError('resume is restricted to the original task/owner/gate/capture')
  for capture in (SOURCE_ROOT/'tools/verification/capture.py',root/'source/tools/verification/capture.py'):
    if capture.is_symlink() or sha(capture)!=capture_sha256:
      raise ValueError('resume shared capture source identity drift')
  for key, path in (('owner',root/'owner.json'), ('initial_snapshot',root/'source/.native/snapshot.json'),
                    ('original_plan',root/'source/.native/artifact_plan.json'),
                    ('source_manifest',source_manifest), ('corrected_plan',plan_path)):
    expected = request[key]
    if path.is_symlink() or path.stat().st_size != expected['bytes'] or sha(path) != expected['sha256']:
      raise ValueError('resume input identity mismatch: '+key)
  old = read_json(root/'source/.native/artifact_plan.json')
  new = read_json(plan_path)
  # A host metadata correction is not permission to change artifact choices.
  if {k:v for k,v in old.items() if k!='host_dependencies'} != {k:v for k,v in new.items() if k!='host_dependencies'}:
    raise ValueError('resume correction may only change host dependency metadata')
  old_rows = old['host_dependencies']['installed_packages']
  new_rows = new['host_dependencies']['installed_packages']
  if old_rows.keys() != new_rows.keys():
    raise ValueError('resume may not expand the host dependency set')
  for name, row in new_rows.items():
    if row['Package'] != name or row['Version'] != old_rows[name]['Version'] or row['Architecture'] not in ('amd64','all'):
      raise ValueError('resume host correction has an unexpected package/version/architecture')
  # No live original command may be running when this new continuation starts.
  if active_environment_controllers(token):
    raise RuntimeError('another environment controller is still alive')
  updates = request['tool_updates']
  allowed = {'tools/native_candidate.py','tools/runtime_preflight.py','tools/tests/test_runtime_preflight.py'}
  if len(updates)!=len(allowed) or {row['path'] for row in updates} != allowed:
    raise ValueError('resume needs the exact finite I0 tooling update batch')
  previous = request.get('previous_resume')
  if previous:
    previous_id = previous['resume_id']
    if not re.fullmatch('[A-Za-z0-9_-]{1,64}', previous_id):
      raise ValueError('invalid previous resume identifier')
    previous_stage = root/'source/.native/environment-resume'/previous_id
    for key in ('request','applied'):
      path = previous_stage/(key+'.json')
      if path.is_symlink() or path.stat().st_size != previous[key]['bytes'] or sha(path) != previous[key]['sha256']:
        raise ValueError('previous applied continuation identity drift: '+key)
    prior_request, prior_applied = (read_json(previous_stage/(name+'.json')) for name in ('request','applied'))
    if (prior_applied['request_sha256'] != previous['manifest_sha256'] or
        prior_applied['owner_token'] != token or prior_applied['tool_updates'] != prior_request['tool_updates']):
      raise ValueError('previous applied continuation is not the bound original owner batch')
    prior_rows = {row['path']:row for row in prior_request['tool_updates']}
    if set(prior_rows) != allowed:
      raise ValueError('previous continuation tool set differs')
    for row in updates:
      prior = prior_rows[row['path']]
      saved = previous_stage/'preimage'/row['path']
      if row['preimage_sha256'] != prior['sha256'] or saved.is_symlink() or sha(saved) != prior['preimage_sha256']:
        raise ValueError('previous tooling preimages do not form the exact continuation chain')
    prior_plan = previous_stage/'artifact_plan.json'
    if prior_plan.is_symlink() or sha(prior_plan) != request['corrected_plan']['sha256']:
      raise ValueError('previous continuation plan identity drift')
  if not re.fullmatch('[A-Za-z0-9_-]{1,64}',request['resume_id']):
    raise ValueError('invalid finite resume identifier')
  stage = root/'source/.native/environment-resume'/request['resume_id']
  continuing = stage.exists()
  if stage.is_symlink():
    raise ValueError('resume stage may not be an alias')
  if continuing:
    # A complete saved preimage batch and request must predate any before/after
    # publication. An unwitnessed incoming tool is never silently adopted.
    if read_json(stage/'request.json') != request:
      raise ValueError('existing resume request differs')
    for row in updates:
      saved = stage/'preimage'/row['path']
      if saved.is_symlink() or sha(saved) != row['preimage_sha256']:
        raise ValueError('existing resume preimage drift: '+row['path'])
  for row in updates:
    current, incoming = root/'source'/row['path'], SOURCE_ROOT/row['path']
    accepted = {row['preimage_sha256'],row['sha256']} if continuing else {row['preimage_sha256']}
    if current.is_symlink() or incoming.is_symlink() or sha(current) not in accepted or sha(incoming)!=row['sha256'] or incoming.stat().st_size!=row['bytes']:
      raise ValueError('resume tool preimage/current input drift: '+row['path'])
  if not continuing:
    stage.mkdir(parents=True,exist_ok=False)
    for row in updates:
      current = root/'source'/row['path']
      saved = stage/'preimage'/row['path']
      saved.parent.mkdir(parents=True,exist_ok=True)
      with current.open('rb') as inp, saved.open('xb') as out:
        shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
      if sha(saved)!=row['preimage_sha256']:
        raise RuntimeError('resume preimage copy changed')
    new_json(stage/'request.json',request)
  for row in updates:
    current, incoming = root/'source'/row['path'], SOURCE_ROOT/row['path']
    staged = stage/'staged'/row['path']
    staged.parent.mkdir(parents=True,exist_ok=True)
    if current.is_symlink() or sha(current) not in {row['preimage_sha256'],row['sha256']}:
      raise RuntimeError('resume target drift before staging')
    if staged.exists() or staged.is_symlink():
      if staged.is_symlink() or sha(staged)!=row['sha256']:
        raise RuntimeError('resume staged input drift')
    elif sha(current)!=row['sha256']:
      with incoming.open('rb') as inp, staged.open('xb') as out:
        shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
    if sha(incoming)!=row['sha256']:
      raise RuntimeError('resume tool changed during preparation')
  for row in updates:
    current = root/'source'/row['path']
    if sha(current)!=row['sha256']:
      if sha(current)!=row['preimage_sha256']:
        raise RuntimeError('resume target drift before publishing')
      os.replace(stage/'staged'/row['path'],current)
  private_plan = stage/'artifact_plan.json'
  if private_plan.exists():
    if private_plan.is_symlink() or sha(private_plan)!=sha(plan_path):
      raise ValueError('existing private corrected plan differs')
  else:
    with Path(plan_path).open('rb') as inp, private_plan.open('xb') as out:
      shutil.copyfileobj(inp,out);out.flush();os.fsync(out.fileno())
  exact_json(stage/'applied.json',{'original_execution_exit':None,'old_gap_remains_open':True,
      'request_sha256':sha(request_path),'source_manifest_sha256':sha(source_manifest),'private_plan_sha256':sha(private_plan),
      'tool_updates':updates,'owner_token':token})
  return private_plan


def safe_target(base: Path, name: str) -> Path:
  rel = _checker().relative_path(name)
  target = base/rel
  resolved = target.resolve(strict=False)
  if not _checker().inside(base.resolve(), resolved):
    raise ValueError('candidate output escape')
  return target


def budgets(root: Path):
  root = Path(root)
  totals = {'owned_bytes': 0, 'download_bytes': 0}
  for directory, children, files in os.walk(root, followlinks=False):
    base = Path(directory)
    children[:] = [name for name in children if not (base/name).is_symlink()]
    relative = base.relative_to(root)
    in_downloads = bool(relative.parts and relative.parts[0] in ('downloads','wheels'))
    for name in files:
      path = base/name
      if path.is_symlink():
        continue
      size = path.stat().st_size
      totals['owned_bytes'] += size
      if in_downloads:
        totals['download_bytes'] += size
  if totals['owned_bytes'] > TOTAL_LIMIT or totals['download_bytes'] > DOWNLOAD_LIMIT:
    raise RuntimeError('8GiB download/40GiB owned budget exceeded')
  return totals


def owned_environment(root: Path, run_id: str):
  base = root/'env'/run_id
  base.mkdir(mode=0o700, exist_ok=False)
  dirs = {name: base/name for name in ('home', 'tmp', 'params-native', 'params-public', 'log', 'cache', 'xdg', 'runtime')}
  for path in dirs.values():
    path.mkdir(mode=0o700)
  native_children = root/'output'/('native_children_'+run_id)
  native_children.mkdir(mode=0o700,exist_ok=False)
  env = {k: v for k, v in os.environ.items() if k in ('LANG', 'LC_ALL', 'SYSTEMROOT')}
  lib = ':'.join(str(root/p) for p in ('sysroot/usr/lib/x86_64-linux-gnu', 'sysroot/usr/lib',
                                    'source/third_party/acados/x86_64/lib', 'source/third_party/maplibre-native-qt/x86_64/lib'))
  env.update(PATH=f'{root}/venv/bin:{root}/bin:{root}/sysroot/usr/lib/qt5/bin:{root}/sysroot/usr/bin:/usr/bin:/bin',
             VIRTUAL_ENV=str(root/'venv'), UV_PROJECT_ENVIRONMENT=str(root/'venv'), UV_CACHE_DIR=str(dirs['cache']/'uv'),
             UV_PYTHON_DOWNLOADS='never', UV_NO_PROGRESS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1',
              HOME=str(dirs['home']), TMPDIR=str(dirs['tmp']), TMP=str(dirs['tmp']), TEMP=str(dirs['tmp']),
             PARAMS_ROOT=str(dirs['params-native']), OP_PARAM_DIR=str(dirs['params-public']), OPENPILOT_PREFIX='t31_'+run_id,
             LOG_ROOT=str(dirs['log']), COMMA_CACHE=str(dirs['cache']), XDG_CACHE_HOME=str(dirs['xdg']),
             XDG_CONFIG_HOME=str(dirs['xdg']), XDG_DATA_HOME=str(dirs['xdg']), XDG_RUNTIME_DIR=str(dirs['runtime']),
             CPATH=f'{root}/sysroot/usr/include:{root}/sysroot/usr/include/x86_64-linux-gnu',
             LIBRARY_PATH=lib, LD_LIBRARY_PATH=lib, PKG_CONFIG_PATH=f'{root}/sysroot/usr/lib/x86_64-linux-gnu/pkgconfig:{root}/sysroot/usr/lib/pkgconfig',
              QT_QPA_PLATFORM='offscreen', QT_PLUGIN_PATH=f'{root}/sysroot/usr/lib/x86_64-linux-gnu/qt5/plugins',
              QT_CONF_PATH=f'{root}/sysroot/usr/lib/qt5/bin/qt.conf',
              UV_NATIVE_TLS='true', UV_CONCURRENT_BUILDS='2', CMAKE_BUILD_PARALLEL_LEVEL='2',
              QTWEBENGINE_DISABLE_SANDBOX='0', QT_LOGGING_RULES='*.debug=false',
               NATIVE_CANDIDATE_ROOT=str(root),NATIVE_CAPTURE_OUTPUT_ROOT=str(native_children),
               NATIVE_CAPTURE_SHA256=read_json(root/'owner.json')['capture_sha256'])
  return env


def child_dispatch(argv, offline):
  executable = Path(argv[0]).resolve(strict=True)
  if offline:
    # The capture executable is regular unshare; retain business invocation
    # names for venv sys.prefix and capnpc/clang++ driver mode semantics.
    actual = ['/usr/bin/unshare','--net','--',*argv]
  else:
    actual = [str(executable),*argv[1:]]
  capture_executable = Path(actual[0])
  if capture_executable.is_symlink() or capture_executable.resolve(strict=True)!=capture_executable or not capture_executable.is_file():
    raise ValueError('capture needs the actual regular executable; invocation aliases remain behind unshare')
  return actual, executable


def run_child(root: Path, token: str, argv: list[str], label: str, *, offline=True, timeout=BUILD_SECONDS, inputs=()):
  owner_info = owner(root, token)
  capture_path = root/'source/tools/verification/capture.py'
  if not capture_path.is_file() or capture_path.is_symlink() or sha(capture_path) != owner_info['capture_sha256']:
    raise RuntimeError('shared I5 capture source differs from its independently reviewed SHA')
  cwd = root/'source'
  from tools.verification.capture import capture_command
  capture_module = __import__('tools.verification.capture', fromlist=['capture_command'])
  loaded_capture = Path(capture_module.__file__).resolve()
  allowed_capture = (SOURCE_ROOT/'tools/verification/capture.py').resolve()
  if loaded_capture != allowed_capture or sha(loaded_capture) != owner_info['capture_sha256']:
    raise RuntimeError('capture API must be the exact reviewed shared source bytes')
  state = budgets(root)
  elapsed = (time.time_ns() - read_json(root/'owner.json')['created_unix_ns']) / 1e9
  # Only execution budgets count; waiting at a captain phase gate is excluded.
  timing = root/'output/native_seconds.json'
  used = read_json(timing)['seconds'] if timing.exists() else 0
  if used >= TOTAL_SECONDS:
    raise RuntimeError('8h cumulative native execution budget exhausted')
  timeout = min(timeout, BUILD_SECONDS, TOTAL_SECONDS-used)
  run_id = label+'_'+str(time.time_ns())
  env = owned_environment(root, run_id)
  if not cwd.is_dir() or cwd.is_symlink():
    raise ValueError('materialized owned source required')
  actual, executable = child_dispatch(argv,offline)
  started = time.monotonic()
  # Bind the actual controller/checker/profile/test inputs for every explicit
  # child, including native executable commands dispatched through unshare.
  bound = [SOURCE_ROOT/'tools/native_candidate.py',cwd/'tools/native_candidate.py',
           cwd/'tools/runtime_preflight.py',cwd/'tools/runtime_profiles.json',
           cwd/'pyproject.toml',cwd/'uv.lock',cwd/'.native/snapshot.json',
           cwd/'tools/tests/test_runtime_preflight.py',cwd/'tools/tests/test_native_runtime_contract.py',
             executable,*inputs]
  build_environment = cwd/'.native/t72_build_environment.py'
  if build_environment.exists():
    bound.append(build_environment)
  bound = tuple(dict.fromkeys(Path(p).resolve(strict=True) for p in bound))
  record = capture_command(actual, output_new=root/'output'/run_id, cwd=cwd, env=env, inputs=bound,
                            timeout=timeout, network='deny', isolation='external',
                            parent_id=os.environ.get('VERIFICATION_EXECUTION_ID'),
                           external_isolation={'root': str(root), 'source': str(cwd), 'production_tree': 'read-only input; never cwd',
                                               'network': 'Linux unshare --net' if offline else 'official artifacts / lock registry only',
                                               'write_boundary': 'owned copied source and explicit env paths; not an OS filesystem sandbox',
                                                'budget_before': state, 'age_seconds_including_gate_wait': elapsed})
  summary_dir = cwd/'.native/receipts'
  summary_dir.mkdir(mode=0o700, exist_ok=True)
  full_receipt = root/'output'/run_id/'receipt.json'
  summary_path = summary_dir/(label+'_'+record['execution_id']+'.json')
  summary = {'schema_version':1,'status':record['status'],'actual_exit_code':record['actual_exit_code'],
             'expected_exit_code':record['expected_exit_code'],'timeout':record['timeout'],'execution_id':record['execution_id'],
              'requested_argv':record['requested_argv'],'cwd':record['cwd'],'inputs':record['inputs'],
              'candidate_requested_argv':list(argv),'resolved_business_executable':str(executable),
             'full_receipt':str(full_receipt),'full_receipt_sha256':sha(full_receipt),
             'raw_streams':{name:{'path':value['path'],'bytes':value['bytes'],'sha256':value['sha256']}
                            for name,value in record['streams'].items()},
             'external_isolation':record['isolation']['external_description']}
  new_json(summary_path, summary)
  record['candidate_summary_path'] = str(summary_path)
  duration = time.monotonic()-started
  # A fresh immutable ledger row, never an append to a closed execution receipt.
  new_json(root/'output'/(run_id+'.duration.json'), {'seconds': duration, 'actual_exit_code': record['actual_exit_code']})
  accumulated = sum(read_json(p)['seconds'] for p in (root/'output').glob('*.duration.json'))
  # Aggregate is operational state only; raw receipts above remain immutable.
  temporary = timing.with_suffix('.new')
  with temporary.open('x', encoding='utf8') as stream:
    json.dump({'seconds': accumulated}, stream)
  os.replace(temporary, timing)
  budgets(root)
  return record


def _inventory(root: Path, profile: str, *, require_mpc_link=False):
  source = root/'source'
  snapshot = read_json(source/'.native/snapshot.json')
  issues = []
  files = []
  skip = {'release/runtime_closure.json'}
  for directory, children, names in os.walk(source, followlinks=False):
    base = Path(directory)
    children[:] = [name for name in children if not (base/name).is_symlink() and not (base == source/'.native' and name in ('closure', 'receipts'))]
    for name in names:
      path = base/name
      rel = path.relative_to(source).as_posix()
      if rel in skip or path.is_symlink():
        continue
      info = path.lstat()
      if not stat.S_ISREG(info.st_mode):
        continue
      row = {'path':rel,'bytes':info.st_size,'sha256':sha(path)}
      if name.endswith('.so') or name == 'ui':
        try:
          row['elf_machine'] = _checker().elf_metadata(path)['machine']
        except (OSError, ValueError) as exc:
          issues.append({'path':rel,'error':str(exc)})
      files.append(row)
      if len(files) > 10000:
        raise RuntimeError('finite candidate inventory exceeded 10000 exact regular inputs')
  if issues:
    raise RuntimeError('candidate contains unparseable native artifacts: '+str(issues))
  files.sort(key=lambda row:row['path'])
  aliases = snapshot['aliases']
  alias_issues = []
  _checker().check_aliases(source.resolve(), aliases, alias_issues)
  if alias_issues:
    raise RuntimeError('current candidate alias graph failed: '+str(alias_issues))
  generated = [dict(MPC_LINK)] if require_mpc_link else []
  _checker().check_generated_aliases(source.resolve(), generated, alias_issues, required=require_mpc_link)
  if alias_issues:
    raise RuntimeError('current generated alias graph failed: '+str(alias_issues))
  return {'schema_version':1,'complete':True,'profile':profile,'files':files,'aliases':aliases,
          'generated_aliases':generated,'generated_aliases_required':require_mpc_link,
          'external_inputs':snapshot.get('external_inputs',[]),'generated_preimages':snapshot.get('generated_preimages',[]),
          'vendor_commit':snapshot.get('vendor_commit','unknown')}


def bind_closure(root: Path, phase: str, phase_rows=None):
  """Write an exact current byte inventory and replace the unbound private manifest."""
  source = root/'source'
  closure_dir = source/'.native/closure'
  closure_dir.mkdir(mode=0o700, exist_ok=True)
  closure = {'schema_version':1,'claim':'Private candidate byte inventory; profile metadata does not imply target or vehicle qualification.',
             'profiles':{}}
  phase_rows = phase_rows or []
  summaries = []
  for value in phase_rows:
    path = Path(value['candidate_summary_path'])
    rel = path.relative_to(source).as_posix()
    summaries.append({'path':rel,'bytes':path.stat().st_size,'sha256':sha(path)})
  if phase in ('bc','d'):
    stage_path = source/'.native'/('phase-'+phase+'.json')
    new_json(stage_path, {'schema_version':1,'phase':phase,'receipts':summaries})
  active = ['stdlib_offline','linux_x86_64_source_build']
  if phase in ('bc','d'):
    active.append('linux_x86_64_native_headless')
  if phase == 'd':
    active.append('linux_x86_64_ui')
  for profile in active:
    inventory = _inventory(root, profile, require_mpc_link=phase in ('bc','d'))
    inventory_path = closure_dir/(profile+'.'+phase+'.json')
    new_json(inventory_path, inventory)
    inventory_row = {'path':inventory_path.relative_to(source).as_posix(),'bytes':inventory_path.stat().st_size,'sha256':sha(inventory_path)}
    spec = {'state':'bound','runnable':profile in ('linux_x86_64_native_headless','linux_x86_64_ui'),
            'members':[],'inventory':inventory_row,'aliases':[],'unresolved':[],
            'generated_aliases_required':phase in ('bc','d')}
    if profile == 'linux_x86_64_ui':
      spec['qrc']=['selfdrive/assets/assets.qrc','selfdrive/assets/translations_assets.qrc']
      spec['languages']='selfdrive/ui/translations/languages.json'
    if profile == 'linux_x86_64_native_headless':
      phase_receipt = read_json(source/'.native/phase-bc.json')
      spec['build_receipts']=[{'path':row['path'],'bytes':row['bytes'],'sha256':row['sha256']}
                              for row in phase_receipt['receipts']]
    if profile == 'linux_x86_64_ui':
      phase_receipt = read_json(source/'.native/phase-d.json')
      spec['build_receipts']=[{'path':row['path'],'bytes':row['bytes'],'sha256':row['sha256']} for row in phase_receipt['receipts']]
    closure['profiles'][profile] = spec
  for profile in ('q8b_target',):
    closure['profiles'][profile] = {'state':'target_gate_not_run','runnable':True,'members':[],'aliases':[],
                                     'build_receipts':[],'unresolved':['target-only same-version qualification is not run by I0']}
  manifest_path = source/'release/runtime_closure.json'
  temp_path = source/'.native/runtime_closure.new'
  with temp_path.open('x', encoding='utf-8') as stream:
    json.dump(closure, stream, ensure_ascii=False, indent=2)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())
  os.replace(temp_path, manifest_path)
  return {'path':str(manifest_path),'sha256':sha(manifest_path),'profiles':sorted(closure['profiles'])}


def record_toolchain(root: Path, token: str, plan: dict, plan_path: Path):
  records = {}
  for row in plan.get('toolchain', []):
    name, version = row.get('name'), row.get('version')
    if not isinstance(name, str) or not re.fullmatch('[A-Za-z0-9_+.-]+', name) or not isinstance(version, str) or not version:
      raise ValueError('toolchain row needs exact name and pinned version')
    if row.get('provenance') == 'host_read_only':
      executable = Path(row['path']).resolve(strict=True)
      if name not in ('clang','clang++') or not executable.is_relative_to(Path('/usr')) or sha(executable) != row.get('sha256'):
        raise ValueError('host compiler needs exact read-only /usr executable identity')
    else:
      executable = safe_target(root, row['path']).resolve(strict=True)
      if not _checker().inside(root.resolve(), executable) or not executable.is_file():
        raise ValueError('toolchain executable must be an owned regular file')
    argv = [str(executable), *row['version_argv']]
    record = run_child(root, token, argv, 'version-'+name, inputs=(plan_path,))
    if record['status'] != 'passed':
      raise RuntimeError('tool version command failed: '+name)
    stdout = base64.b64decode(record['streams']['stdout']['base64']).decode('utf-8','replace')
    stderr = base64.b64decode(record['streams']['stderr']['base64']).decode('utf-8','replace')
    version_pattern = row.get('version_pattern')
    if not isinstance(version_pattern, str) or not re.search(version_pattern, stdout+'\n'+stderr):
      raise RuntimeError('tool actual version does not match exact artifact plan: '+name)
    records[name] = {'version':version,'planned_version':version,'path':str(executable),'sha256':sha(executable),
                      'provenance':row.get('provenance','official_owned_artifact'),
                      'elf':_checker().elf_metadata(executable),
                     'version_stdout_sha256':hashlib.sha256(stdout.encode()).hexdigest(),
                     'version_stderr_sha256':hashlib.sha256(stderr.encode()).hexdigest(),
                     'version_receipt_sha256':sha(Path(record['candidate_summary_path']))}
  expected = {'uv','clang','clang++','capnp','capnpc','qmake','moc','rcc','lrelease'}
  if set(records) != expected:
    raise ValueError('private toolchain is incomplete: '+str(sorted(expected-set(records))))
  target = root/'source/.native/toolchain.json'
  new_json(target, {'schema_version':1,'artifact_plan_sha256':sha(plan_path),
                   'artifact_plan_path':plan_path.relative_to(root/'source').as_posix(),'tools':records,
                    'compiler_headers_libraries_checked_in_stage':'environment-preflight-required'})
  return {'path':str(target),'sha256':sha(target),'tools':sorted(records)}


def prepare_sysroot(root: Path, token: str, plan: dict, plan_path: Path, archives=None):
  """Extract verified deb data only and build matching Capnp inside owned root."""
  for row in plan['artifacts']:
    if row['role'] != 'deb-sysroot':
      continue
    archive = (archives or {}).get(row['filename'],safe_target(root/'downloads', row['filename']))
    result = run_child(root, token, ['/usr/bin/dpkg-deb', '--extract', str(archive), str(root/'sysroot')],
                       'extract-'+row['package'], inputs=(archive, plan_path))
    if result['status'] != 'passed':
      raise RuntimeError('private deb extraction failed: '+row['package'])
  # All extraction paths are private; relocate Qt tools with their native config,
  # never an unverified wrapper that disguises a system /usr path as owned.
  qt_bin = root/'sysroot/usr/lib/qt5/bin'
  qt_bin.mkdir(parents=True, exist_ok=True)
  with (qt_bin/'qt.conf').open('x', encoding='utf-8') as stream:
    stream.write('[Paths]\nPrefix=../../..\nHeaders=include/x86_64-linux-gnu/qt5\nLibraries=lib/x86_64-linux-gnu\nPlugins=lib/x86_64-linux-gnu/qt5/plugins\nArchData=lib/x86_64-linux-gnu/qt5\nData=share/qt5\n')
  spec = plan['capnp_build']
  source = safe_target(root, spec['source'])
  build = safe_target(root, spec['build'])
  prefix = safe_target(root, spec['prefix'])
  commands = [
    ('capnp-configure', ['/usr/bin/cmake','-S',str(source),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release',
      '-DCMAKE_INSTALL_PREFIX='+str(prefix),'-DBUILD_TESTING=OFF','-DBUILD_SHARED_LIBS=ON']),
    ('capnp-build', ['/usr/bin/cmake','--build',str(build),'--parallel','2']),
    ('capnp-private-install', ['/usr/bin/cmake','--install',str(build)])]
  for label, argv in commands:
    result = run_child(root, token, argv, label, inputs=(plan_path,))
    if result['status'] != 'passed':
      raise RuntimeError('owned Capnp stage failed: '+label)


def materialize(root: Path, source: Path, manifest: dict, capture_sha256: str):
  """Exact nofollow inputs; no directory copy, no current-byte copy race."""
  source = source.resolve(strict=True)
  if source.is_symlink() or not source.is_dir():
    raise ValueError('current CP source root must be an ordinary directory')
  if manifest.get('complete') is not True or manifest.get('source_root') != str(source):
    raise ValueError('complete explicit source inventory required')
  files, aliases = manifest['files'], manifest['aliases']
  if len(aliases) != 11:
    raise ValueError('the actual 11-alias graph must be explicitly bound')
  destination = root/'source'
  destination.mkdir(mode=0o700, exist_ok=False)
  seen, copied, excluded = set(), [], []
  copied_bytes = budgets(root)['owned_bytes']
  for row in files:
    name = _checker().relative_path(row['path'])
    if name in seen:
      raise ValueError('duplicate snapshot input')
    seen.add(name)
    incoming = source/name
    info = incoming.lstat()
    if not stat.S_ISREG(info.st_mode) or _reparse(incoming, info):
      raise ValueError('snapshot input is not nofollow regular: '+name)
    # No symlink/reparse ancestor may redirect materialization reads.
    for ancestor in incoming.parents:
      if ancestor == source:
        break
      st = ancestor.lstat()
      if ancestor.is_symlink() or getattr(st, 'st_file_attributes', 0) & 0x400:
        raise ValueError('snapshot input has alias ancestor: '+name)
    if info.st_size != row['bytes'] or sha(incoming) != row['sha256']:
      raise RuntimeError('source drift before copy: '+name)
    target_base = destination
    machines = binary_machines(incoming)
    if machines and any(machine != 62 for machine in machines):
      target_base = root/'retained-incompatible'
      excluded.append({'path':name,'machines':sorted(machines),'sha256':row['sha256'],'role':'not_in_host_link_tree'})
    copied_bytes += row['bytes']
    if copied_bytes > TOTAL_LIMIT:
      raise RuntimeError('source copy would exceed 40GiB budget')
    output = safe_target(target_base, name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with incoming.open('rb') as inp, output.open('xb') as out:
      shutil.copyfileobj(inp, out, 1024*1024)
    os.chmod(output, stat.S_IMODE(info.st_mode) & 0o777)
    if sha(output) != row['sha256'] or sha(incoming) != row['sha256']:
      raise RuntimeError('source/copy drift: '+name)
    copied.append({**row, 'destination_role': 'source' if target_base == destination else 'retained-incompatible'})
  budgets(root)
  for row in aliases:
    path = safe_target(destination, row['path'])
    target = row['target']
    if not isinstance(target, str) or os.path.isabs(target) or ':' in target or '\\' in target:
      raise ValueError('portable internal relative alias required')
    if not _checker().inside(destination.resolve(), (path.parent/target).resolve(strict=False)):
      raise ValueError('alias escape')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=row.get('directory', True))
  issues = []
  _checker().check_aliases(destination.resolve(), aliases, issues)
  if issues:
    raise ValueError('snapshot alias failure: '+str(issues))
  if manifest.get('external_inputs'):
    raise ValueError('public snapshot requires a fresh inventory without external inputs')
  capture_path = destination/'tools/verification/capture.py'
  if not capture_path.is_file() or sha(capture_path) != capture_sha256:
    raise RuntimeError('I5 capture byte identity does not match the independent V0-reviewed input')
  (destination/'.native').mkdir(mode=0o700, exist_ok=True)
  preimages = []
  preimage_root = destination/'.native/preimage'
  for row in copied:
    if row['destination_role'] != 'source' or not row['path'].startswith(GENERATED_ROLES):
      continue
    origin = safe_target(destination, row['path'])
    saved = safe_target(preimage_root, row['path'])
    saved.parent.mkdir(parents=True, exist_ok=True)
    with origin.open('rb') as inp, saved.open('xb') as out:
      shutil.copyfileobj(inp, out, 1024*1024)
    if saved.stat().st_size != row['bytes'] or sha(saved) != row['sha256']:
      raise RuntimeError('generated source preimage did not preserve exact bytes: '+row['path'])
    preimages.append({'path':'.native/preimage/'+row['path'],'bytes':row['bytes'],'sha256':row['sha256'],'source_path':row['path']})
  new_json(destination/'.native/snapshot.json', {'complete': True, 'files': copied, 'aliases': aliases,
                                               'external_inputs': [], 'generated_preimages': preimages,
                                               'excluded_host_binaries': excluded,
                                               'vendor_commit': manifest.get('vendor_commit', 'unknown')})
  return copied


def binary_machines(path: Path):
  """Read ELF/ar object machine IDs; never load inherited binaries."""
  machines = set()
  def machine(raw):
    if len(raw) >= 20 and raw[:4] == b'\x7fELF' and raw[5] in (1,2):
      machines.add(int.from_bytes(raw[18:20], 'little' if raw[5] == 1 else 'big'))
  with path.open('rb') as stream:
    head = stream.read(64)
    machine(head)
    if head[:8] == b'!<arch>\n':
      stream.seek(8)
      for _ in range(100000):
        header = stream.read(60)
        if not header:
          break
        if len(header) != 60 or header[58:60] != b'`\n':
          raise ValueError('malformed inherited static archive: '+str(path))
        size = int(header[48:58].decode('ascii').strip())
        start = stream.tell()
        machine(stream.read(min(size,64)))
        stream.seek(start+size+(size%2))
      else:
        raise ValueError('inherited archive member budget exceeded')
  return machines


class OfficialRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self, req, fp, code, msg, headers, newurl):
    validate_url(newurl)
    return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_url(url):
  parsed = urllib.parse.urlsplit(url)
  if parsed.scheme != 'https' or parsed.hostname not in OFFICIAL_HOSTS or parsed.username or parsed.password:
    raise ValueError('only exact official HTTPS artifact hosts are authorized')


def download(root: Path, row: dict, *, resume_id=None, prior_resume_ids=()):
  for field in ('url', 'version', 'bytes', 'sha256', 'license', 'role'):
    if row.get(field) in (None, ''):
      raise ValueError('artifact provenance missing: '+field)
  validate_url(row['url'])
  if not isinstance(row['bytes'], int) or not 0 < row['bytes'] <= DOWNLOAD_LIMIT or not re.fullmatch('[0-9a-f]{64}', row['sha256']):
    raise ValueError('artifact size/hash required before download')
  before = budgets(root)
  if before['download_bytes'] + row['bytes'] > DOWNLOAD_LIMIT or before['owned_bytes'] + row['bytes'] > TOTAL_LIMIT:
    raise RuntimeError('artifact would exceed download/total budget')
  path = safe_target(root/'downloads', row['filename'])
  path.parent.mkdir(parents=True, exist_ok=True)
  if resume_id:
    ids = tuple(dict.fromkeys((*prior_resume_ids,resume_id)))
    if any(not re.fullmatch('[A-Za-z0-9_-]{1,64}',item) for item in ids):
      raise ValueError('invalid download continuation identifier')
    candidates = [path,*[path.with_name(path.name+'.resume-'+item) for item in ids]]
    reusable = []
    for candidate in candidates:
      verified = candidate.with_name(candidate.name+'.verified.json')
      if not verified.exists():
        continue
      prior = read_json(verified)
      if (verified.is_symlink() or candidate.is_symlink() or candidate.stat().st_size != row['bytes'] or sha(candidate) != row['sha256']
          or prior.get('verified') is not True or any(prior.get(key)!=row[key] for key in ('url','bytes','sha256','version','role'))):
        raise RuntimeError('verified artifact drift; no reuse or redownload')
      side = {'state':'reverified_reused','sha256':row['sha256'],'bytes':row['bytes'],'original_verified_sha256':sha(verified)}
      for prior_id in ids:
        witness = candidate.with_name(candidate.name+'.reuse-'+prior_id+'.json')
        if witness.exists() or prior_id==resume_id:
          exact_json(witness,side)
      reusable.append(candidate)
    if reusable:
      if len(reusable)!=1:
        raise RuntimeError('ambiguous verified continuation artifacts')
      return reusable[0]
    alternative = path.with_name(path.name+'.resume-'+resume_id)
    if path.exists() or path.with_name(path.name+'.provenance.json').exists():
      # The old partial/provenance remains unchanged and cannot be promoted.
      path = alternative
    if path.exists() or path.with_name(path.name+'.provenance.json').exists():
      raise FileExistsError('unverified continuation partial retained; use a new explicit resume identifier')
  new_json(path.with_name(path.name+'.provenance.json'), {**row, 'state': 'planned_before_download'})
  count, value = 0, hashlib.sha256()
  opener = urllib.request.build_opener(OfficialRedirect())
  with path.open('xb') as out, opener.open(row['url'], timeout=60) as response:
    validate_url(response.geturl())
    while True:
      block = response.read(1024*1024)
      if not block:
        break
      count += len(block)
      if count > row['bytes']:
        raise RuntimeError('official artifact exceeded pinned size; partial bytes retained')
      out.write(block)
      value.update(block)
    out.flush();os.fsync(out.fileno())
  if count != row['bytes'] or value.hexdigest() != row['sha256']:
    raise RuntimeError('artifact size/SHA mismatch; preserve failure and stop')
  new_json(path.with_name(path.name+'.verified.json'), {**row, 'actual_bytes': count, 'actual_sha256': value.hexdigest(), 'verified': True})
  return path


def unpack(archive: Path, destination: Path):
  destination.mkdir(parents=True, exist_ok=False)
  # Artifact hashes are verified before this call. Never execute archive scripts.
  if zipfile.is_zipfile(archive):
    with zipfile.ZipFile(archive) as bundle:
      for entry in bundle.infolist():
        name = entry.filename.rstrip('/')
        if not name:
          continue
        output = safe_target(destination, name)
        mode = entry.external_attr >> 16
        if stat.S_ISLNK(mode):
          raise ValueError('artifact symlinks need an explicit reviewed extraction manifest')
        if entry.is_dir():
          output.mkdir(parents=True, exist_ok=True)
        else:
          output.parent.mkdir(parents=True, exist_ok=True)
          with bundle.open(entry) as inp, output.open('xb') as out:
            shutil.copyfileobj(inp, out)
          os.chmod(output, (mode & 0o777) or 0o644)
  else:
    with tarfile.open(archive, 'r:*') as bundle:
      entries = bundle.getmembers()
      if sum(max(0, e.size) for e in entries) > TOTAL_LIMIT:
        raise RuntimeError('expanded artifact exceeds owned budget')
      for entry in entries:
        name = entry.name.removeprefix('./').rstrip('/')
        if not name:
          continue
        safe_target(destination, name)
        if not (entry.isfile() or entry.isdir()):
          raise ValueError('only regular files/directories may be auto-extracted')
      bundle.extractall(destination, members=entries, filter='data')


def verify_unpacked(archive: Path, destination: Path):
  """Validate the supplied archive's finite file members before reusing a tree."""
  rows = []
  def check(name, raw):
    name = name.removeprefix('./').rstrip('/')
    if not name:
      return
    path = safe_target(destination,name)
    expected = hashlib.sha256(raw).hexdigest()
    if path.is_symlink() or path.stat().st_size!=len(raw) or sha(path)!=expected:
      raise RuntimeError('existing extracted artifact differs from verified archive: '+name)
    rows.append({'path':name,'bytes':len(raw),'sha256':expected})
  if zipfile.is_zipfile(archive):
    with zipfile.ZipFile(archive) as bundle:
      for entry in bundle.infolist():
        if not entry.is_dir():
          check(entry.filename,bundle.read(entry))
  else:
    with tarfile.open(archive,'r:*') as bundle:
      for entry in bundle:
        if entry.isfile():
          with bundle.extractfile(entry) as stream:
            check(entry.name,stream.read())
        elif not entry.isdir():
          raise ValueError('existing extracted tree has unreviewed special archive member')
  return {'archive_sha256':sha(archive),'files':rows}


def overlay(root: Path, source: Path, manifest: dict, assignment=None):
  owner_info = read_json(root/'owner.json')
  if manifest.get('gate') == 'captain_authorized_t72_native_delta':
    if (manifest.get('task_id') != 't72' or manifest.get('authorized') is not True or
        not assignment or assignment.get('task_id') != 't72' or assignment.get('authorized') is not True or
        assignment.get('delta_contract_sha256') != '8d4f189f2573d5c06dbef11aa4e46fad9473b621406757c5aa0269fcfd7ab75e'):
      raise ValueError('native delta needs the explicit t72 six-key task authorization')
  elif manifest.get('accepted') is not True or manifest.get('gate') != 'captain_accepted_I1_I2_I3_I4':
    raise ValueError('exact accepted software byte manifest required')
  rows = manifest['files']
  if len(rows) > 160:
    raise ValueError('overlay direct input cap exceeded')
  prepared = root/'build'/('overlay_'+str(time.time_ns()))
  prepared.mkdir(mode=0o700)
  checked = []
  for row in rows:
    name = _checker().relative_path(row['path'])
    incoming = _checker().member(source.resolve(), name)
    if sha(incoming) != row['sha256'] or incoming.stat().st_size != row['bytes']:
      raise RuntimeError('accepted software source SHA drift: '+name)
    target = safe_target(root/'source', name)
    if target.is_symlink():
      raise ValueError('overlay target may not be an alias: '+name)
    old = sha(target) if target.exists() else None
    if old != row.get('preimage_sha256'):
      raise RuntimeError('private overlay preimage drift: '+name)
    staged = safe_target(prepared, name)
    staged.parent.mkdir(parents=True, exist_ok=True)
    with incoming.open('rb') as inp, staged.open('xb') as out:
      shutil.copyfileobj(inp, out)
    if sha(staged) != row['sha256'] or sha(incoming) != row['sha256']:
      raise RuntimeError('software copy race: '+name)
    checked.append((row, target, staged))
  # Validate the entire batch before publishing any patch; preserve old bytes.
  rollback = prepared/'rollback'
  rollback.mkdir()
  # Check every destination before publishing even the first byte.
  for row, target, staged in checked:
    if target.is_symlink() or (sha(target) if target.exists() else None) != row.get('preimage_sha256'):
      raise RuntimeError('private overlay target changed during staging: '+row['path'])
    if target.exists():
      backup = safe_target(rollback, row['path'])
      backup.parent.mkdir(parents=True, exist_ok=True)
      shutil.copyfile(target, backup)
  for row, target, staged in checked:
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staged, target)
  new_json(prepared/'receipt.json', {'status': 'applied', 'owner_token': owner_info['owner_token'], 'files': rows,
                                     'authorization_category':manifest['gate'], 'task_id':manifest.get('task_id'),
                                    'original_source_unchanged': True, 'native_tests_required_after_overlay': True})


def prepare_mpc_link(root, token, *, preimage_path=None, binding_path=None):
  """One exclusive generated relative alias; never replace a library or source alias.

  Open every owned parent and the target with O_NOFOLLOW. Reuse requires this
  task's exact completed binding; an arbitrary pre-existing link is rejected.
  """
  owner(root, token)
  source = root/'source'
  preimage_path = preimage_path or T72_EVIDENCE/'runs/mpc_link.v1.preimage.json'
  binding_path = binding_path or T72_EVIDENCE/'runs/mpc_link.v1.binding.json'
  snapshot = source/'.native/snapshot.json'
  helper = source/'.native/t72_build_environment.py'
  if source.is_symlink() or (source/'.native').is_symlink():
    raise ValueError('MPC alias requires ordinary owned source metadata directory')
  _hash_nofollow(preimage_path)
  if _hash_nofollow(snapshot)['sha256'] != MPC_SNAPSHOT_SHA or _hash_nofollow(helper)['sha256'] != BUILD_HELPER_SHA:
    raise ValueError('MPC alias requires exact owner snapshot and unchanged helper v1')
  before = read_json(preimage_path)
  expected = {'owner_sha256':_hash_nofollow(root/'owner.json')['sha256'],
              'snapshot_sha256':MPC_SNAPSHOT_SHA, 'helper_sha256':BUILD_HELPER_SHA,
              'generator_sha256':_hash_nofollow(source/'tools/native_candidate.py')['sha256']}
  if (before.get('task_id') != 't72' or before.get('alias') != MPC_LINK or before.get('exists') is not False
      or before.get('identities') != expected or preimage_path.is_symlink()
      or before.get('root_identity') != {'path':str(root),'device':root.stat().st_dev,'inode':root.stat().st_ino}):
    raise ValueError('MPC alias exact absent preimage/identity required')
  target_name = MPC_LINK['path'].rsplit('/',1)[0]+'/'+MPC_LINK['target']
  matches = [row for row in read_json(snapshot)['files'] if row['path']==target_name]
  if (len(matches)!=1 or matches[0]['bytes']!=MPC_LINK['target_bytes']
      or matches[0]['sha256']!=MPC_LINK['target_sha256']):
    raise ValueError('MPC target differs from original owned snapshot')
  flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
  parent = os.open(root, flags)
  try:
    for name in ('source','third_party','acados','x86_64','lib'):
      child = os.open(name, flags, dir_fd=parent)
      os.close(parent);parent=child
    target = os.open(MPC_LINK['target'], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
    try:
      info = os.fstat(target)
      if not stat.S_ISREG(info.st_mode):raise ValueError('MPC target must be regular')
      with os.fdopen(os.dup(target),'rb') as stream: raw=stream.read(MPC_LINK['target_bytes']+1)
      if len(raw)!=MPC_LINK['target_bytes'] or hashlib.sha256(raw).hexdigest()!=MPC_LINK['target_sha256']:
        raise ValueError('MPC target size/SHA drift before alias')
      if (raw[:6]!=b'\x7fELF\x02\x01' or int.from_bytes(raw[18:20],'little')!=62):
        raise ValueError('MPC target must be x86_64 ELF64')
      name = MPC_LINK['path'].rsplit('/',1)[1]
      try: existing=os.stat(name,dir_fd=parent,follow_symlinks=False)
      except FileNotFoundError:existing=None
      if existing is not None:
        _hash_nofollow(binding_path)
        bound=read_json(binding_path)
        if (not stat.S_ISLNK(existing.st_mode) or os.readlink(name,dir_fd=parent)!=MPC_LINK['target']
            or binding_path.is_symlink() or bound.get('task_id')!='t72' or bound.get('generated_alias')!=MPC_LINK
            or bound.get('identities')!=expected or bound.get('status')!='passed'):
          raise ValueError('MPC alias exists without this task exact binding; never overwrite')
      else:
        os.symlink(MPC_LINK['target'],name,dir_fd=parent)
      after=os.fstat(target)
      if (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)!=(info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns):
        raise RuntimeError('MPC target changed during alias publication')
    finally:os.close(target)
  finally:os.close(parent)
  issues=[]
  _checker().check_generated_aliases(source.resolve(),[MPC_LINK],issues,required=True)
  if issues:raise RuntimeError('MPC generated alias validation failed: '+str(issues))
  return dict(MPC_LINK)


def prepare_build_environment(root, token):
  """Generated private SCons configuration, not a product build-file patch.

  SConstruct's explicit lenv replaces CPATH/LIBRARY_PATH/LD_LIBRARY_PATH. Apply
  the already-pinned owned environment to every existing target environment via
  the project's supported external-sconscript entry, including cloned envs.
  """
  owner(root, token)
  source = root/'source'
  if source.is_symlink() or not source.is_dir() or (source/'.native').is_symlink():
    raise ValueError('private build configuration requires the owned ordinary source')
  target = safe_target(source, '.native/t72_build_environment.py')
  text = '''import json
import os
from SCons.Script import Dir, SetOption
SetOption('num_jobs', 2)
pending = [Dir('#')]
seen = set()
environments = set()
while pending:
  node = pending.pop()
  if id(node) in seen:
    continue
  seen.add(id(node))
  pending.extend(getattr(node, 'entries', {}).values())
  env = getattr(node, 'env', None)
  if env is None or id(env) in environments:
    continue
  environments.add(id(env))
  for key in ('LD_LIBRARY_PATH','CPATH','LIBRARY_PATH','PKG_CONFIG_PATH','QT_PLUGIN_PATH','QT_CONF_PATH',
              'HOME','TMPDIR','TMP','TEMP','PARAMS_ROOT','OP_PARAM_DIR','OPENPILOT_PREFIX','LOG_ROOT',
              'PYTHONDONTWRITEBYTECODE','PYTHONUTF8'):
    if key in os.environ:
      env['ENV'][key] = os.environ[key]
if not environments:
  raise RuntimeError('private build environment did not reach any target environment')
print(json.dumps({'t72_private_build_environment_targets':len(environments),
                  'LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH'),
                  'CPATH':os.environ.get('CPATH'),
                  'LIBRARY_PATH':os.environ.get('LIBRARY_PATH')},sort_keys=True))
'''
  if target.exists():
    if target.is_symlink() or target.read_text(encoding='utf-8') != text:
      raise ValueError('private generated build configuration drift')
  else:
    with target.open('x',encoding='utf-8') as stream:
      stream.write(text);stream.flush();os.fsync(stream.fileno())
  return target


def native_commands(root, phase):
  py, scons = str(root/'venv/bin/python'), str(root/'venv/bin/scons')
  sconscript = '--external-sconscript='+str(root/'source/.native/t72_build_environment.py')
  model_resources = 'model_resources=host-validation'
  if phase == 'bc':
    return [
      ('schema-generate', [str(root/'bin/capnpc'), '--src-prefix=cereal', 'cereal/log.capnp', 'cereal/car.capnp', 'cereal/legacy.capnp', 'cereal/custom.capnp', '-o', 'c++:cereal/gen/cpp/']),
      ('params-build', [scons, '--cache-disable', '-j2', sconscript, model_resources, 'cereal/libcereal.a', 'cereal/services.h', 'common/params_pyx.so']),
      ('ipc-vipc-commonmodel-build', [scons, '--cache-disable', '-j2', sconscript, model_resources, 'msgq_repo/msgq/ipc_pyx.so', 'msgq_repo/msgq/visionipc/visionipc_pyx.so', 'selfdrive/modeld/models/commonmodel_pyx.so',
                                    'common/transformations/transformations.so', 'common/transformations/libtransformations.a']),
      # Full manager_init/CarState import real messaging; build native leaves
      # before those lifecycle tests, never fake an IPC module to test earlier.
      ('schema-params-contract', [py, '-B', '-m', 'tools.tests.test_native_runtime_contract', 'SchemaWireTests', 'NativeParamsTests']),
      ('mpc-build', [scons, '--cache-disable', '-j2', sconscript, model_resources, 'selfdrive/controls/lib/longitudinal_mpc_lib/c_generated_code/acados_ocp_solver_pyx.so']),
      ('whole-native-imports', [py, '-B', '-m', 'tools.tests.test_native_runtime_contract', 'NativeImportsTests'])]
  if phase == 'd':
    return [
      ('ui-build', [scons, '--cache-disable', '-j2', sconscript, model_resources, 'selfdrive/ui/ui']),
      ('ui-readelf-header', ['/usr/bin/readelf', '-h', 'selfdrive/ui/ui']),
      ('ui-readelf-dynamic', ['/usr/bin/readelf', '-d', 'selfdrive/ui/ui']),
      ('ui-offscreen', [py, '-B', '-m', 'tools.tests.test_native_runtime_contract', 'UiOffscreenTests']),
      ('hostminimal-build', [scons, '--cache-disable', '-j2', sconscript, model_resources, '--minimal'])]
  raise ValueError('explicit bc or d phase required')


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('stage', choices=('source-inventory', 'environment', 'native', 'overlay'))
  parser.add_argument('--root', type=Path, default=PRIVATE_ROOT)
  parser.add_argument('--owner-token')
  parser.add_argument('--gate-receipt', type=Path)
  parser.add_argument('--gate-sha256')
  parser.add_argument('--capture-sha256')
  parser.add_argument('--manifest', type=Path)
  parser.add_argument('--source', type=Path)
  parser.add_argument('--inventory-output', type=Path)
  parser.add_argument('--artifact-plan', type=Path)
  parser.add_argument('--resume-manifest', type=Path,
                      help='explicit same-task owner-bound interrupted-environment continuation; never adopt a root')
  parser.add_argument('--phase', choices=('bc', 'd'))
  parser.add_argument('--captain-phase-receipt', type=Path)
  args = parser.parse_args(argv)
  if args.stage == 'source-inventory':
    if not args.source or not args.inventory_output:
      parser.error('source-inventory needs --source and --inventory-output')
    result = inventory_source(args.source, args.inventory_output)
    print(json.dumps({'source_root':result['source_root'],'files':result['regular_files'],'total_bytes':result['total_bytes'],
                      'aliases':len(result['aliases']),'inventory_output':str(args.inventory_output.resolve()),'status':'captured'},ensure_ascii=False))
    return 0
  if not args.gate_receipt or not args.gate_sha256 or not args.capture_sha256 or not args.owner_token:
    parser.error('execution stages require the verified gate, capture SHA, and exclusive owner token')
  gate = require_gate(args.gate_receipt, args.gate_sha256)
  if sys.platform != 'linux' or os.uname().machine != 'x86_64' or sys.version_info[:2] != (3, 12):
    raise RuntimeError('Ubuntu cp312 x86_64 required; never run this on production/Windows')
  root = args.root
  if args.stage == 'environment':
    if not args.manifest or not args.source or not args.artifact_plan:
      parser.error('environment needs an exact source manifest/source and pinned artifact plan')
    lock_contract = validate_lock_extras(args.source)
    plan = read_json(args.artifact_plan)
    if plan.get('schema_version') != 1 or plan.get('complete') is not True:
      raise ValueError('complete exact artifact plan required before private root creation')
    resume_id = None
    prior_resume_ids = ()
    if args.resume_manifest:
      plan_path = resume_environment(root,args.owner_token,gate,args.capture_sha256,
                                     args.resume_manifest,args.manifest,args.artifact_plan)
      resume_id = read_json(args.resume_manifest)['resume_id']
      prior_resume_ids = tuple(read_json(args.resume_manifest).get('prior_artifact_resume_ids',()))
    else:
      create_owned_root(root, args.owner_token, gate, args.capture_sha256)
      materialize(root, args.source, read_json(args.manifest), args.capture_sha256)
      plan_path = root/'source/.native/artifact_plan.json'
      new_json(plan_path, plan)
      new_json(root/'source/.native/compute_testing_lock.json',lock_contract)
    archives = {}
    for row in plan['artifacts']:
      archive = download(root, row, resume_id=resume_id, prior_resume_ids=prior_resume_ids)
      archives[row['filename']] = archive
      if row.get('unpack_to'):
        destination = safe_target(root, row['unpack_to'])
        if not resume_id or not destination.exists():
          unpack(archive, destination)
        if resume_id:
          exact_json(destination.parent/(destination.name+'.reused-'+resume_id+'.json'),verify_unpacked(archive,destination))
    prepare_sysroot(root, args.owner_token, plan, plan_path, archives)
    # Official artifact plans name exact extracted executables, never shell text.
    for name, rel in plan['bin_links'].items():
      if not re.fullmatch('[A-Za-z0-9_+.-]+', name):
        raise ValueError('invalid tool name')
      target = safe_target(root, rel)
      if not target.is_file():
        raise ValueError('tool artifact missing')
      (root/'bin'/name).symlink_to(os.path.relpath(target, root/'bin'))
    result = run_child(root, args.owner_token, ['/usr/bin/python3', '-m', 'venv', str(root/'venv')], 'venv-initial', offline=False, timeout=300)
    if result['actual_exit_code'] != 0:
      # Preserve ensurepip failure; private official pinned uv is the sole fallback.
      result = run_child(root, args.owner_token, [str(root/'bin/uv'), 'venv', '--python', '/usr/bin/python3', str(root/'venv')], 'venv-uv-fallback', offline=False, timeout=300)
      if result['status'] != 'passed':
        return 2
    sync = [str(root/'bin/uv'), 'sync', '--project', str(root/'source'), '--frozen', '--no-dev', '--no-install-project', '--extra', 'testing', '--extra', 'compute-testing', '--extra', 'vision-testing']
    result = run_child(root, args.owner_token, sync, 'uv-frozen-sync', offline=False)
    if result['status'] != 'passed':
      return 2
    # The plan may contain only explicit owned build/tool version commands.
    for step in plan.get('private_steps', []):
      argv = [arg.replace('{root}', str(root)) for arg in step['argv']]
      if not Path(argv[0]).is_absolute() or step.get('offline') is not True:
        raise ValueError('private provision steps require exact executable and offline build')
      result = run_child(root, args.owner_token, argv, step['id'], inputs=(plan_path,))
      if result['status'] != 'passed':
        return 2
    record_toolchain(root,args.owner_token,plan,plan_path)
    result = run_child(root, args.owner_token, [str(root/'venv/bin/python'), '-B', '-m',
                       'tools.tests.test_runtime_preflight'], 'environment-checker-tests')
    if result['status'] != 'passed':
      return 2
    expected_prefix = str(root/'venv')
    prefix_code = ('import json,sys;from pathlib import Path;expected=Path('+repr(expected_prefix)+').resolve();'
                   'print(json.dumps({"executable":sys.executable,"prefix":sys.prefix,"exec_prefix":sys.exec_prefix,"base_prefix":sys.base_prefix}));'
                   'assert Path(sys.prefix).resolve()==expected and Path(sys.exec_prefix).resolve()==expected;'
                   'assert Path(sys.base_prefix).resolve()!=expected')
    result = run_child(root,args.owner_token,[str(root/'venv/bin/python'),'-B','-c',prefix_code],'environment-venv-prefix')
    if result['status'] != 'passed':
      return 2
    result = run_child(root, args.owner_token, [str(root/'venv/bin/python'), '-B', '-m',
                       'tools.tests.test_native_runtime_contract', 'EnvironmentApiTests'], 'environment-normal-apis')
    if result['status'] != 'passed':
      return 2
    bind_closure(root,'a')
    result = run_child(root, args.owner_token, [str(root/'venv/bin/python'), '-B', 'tools/runtime_preflight.py', '--metadata-only', '--require', 'native-build', '--root', '.'], 'environment-preflight')
    if result['status'] == 'passed':
      new_json(root/'output/environment.complete.json', {'stage': 'a', 'status': 'passed', 'gate': gate})
    return 0 if result['status'] == 'passed' else 2
  owner(root, args.owner_token)
  if not args.captain_phase_receipt:
    parser.error('native/overlay require the later captain phase assignment receipt')
  assignment = read_json(args.captain_phase_receipt)
  if assignment.get('package') != 'I0' or assignment.get('phase') != (args.phase if args.stage == 'native' else 'd') or assignment.get('authorized') is not True:
    raise ValueError('captain phase gate does not authorize this stage')
  if args.stage == 'overlay':
    if not args.manifest or not args.source:
      parser.error('overlay requires accepted manifest/source')
    overlay(root, args.source, read_json(args.manifest), assignment)
    return 0
  if not (root/'output/environment.complete.json').is_file():
    raise ValueError('actual I0.a environment completion required')
  if args.phase == 'd' and not (root/'output/phase-bc.complete.json').is_file():
    raise ValueError('actual schema/native bc completion required before d')
  prepare_build_environment(root, args.owner_token)
  prepare_mpc_link(root, args.owner_token)
  phase_rows = []
  for label, command in native_commands(root, args.phase):
    result = run_child(root, args.owner_token, command, label, inputs=(args.captain_phase_receipt,))
    if result['status'] != 'passed':
      return 2
    phase_rows.append(result)
  bind_closure(root,args.phase,phase_rows)
  profiles = ['linux_x86_64_source_build','linux_x86_64_native_headless']
  if args.phase == 'd':
    profiles.append('linux_x86_64_ui')
  for profile in profiles:
    command = [str(root/'venv/bin/python'),'-B','release/check_runtime_closure.py','--root','.',
               '--profile',profile,'--check-only']
    result = run_child(root,args.owner_token,command,'closure-'+profile,inputs=(root/'source/release/runtime_closure.json',))
    if result['status'] != 'passed':
      return 2
  new_json(root/'output'/('phase-'+args.phase+'.complete.json'), {'status': 'passed', 'phase': args.phase, 'gate': gate})
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
