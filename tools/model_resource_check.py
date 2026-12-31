#!/usr/bin/env python3
"""Offline identity and contract check for managed model resources.

This standard-library checker hashes existing files and reads Python source as
AST data. It never imports a model runtime, loads weights, fetches resources, or
executes an artifact.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath


MANIFEST_RELATIVE = PurePosixPath('selfdrive/modeld/model_resources.json')
FROZEN_ORDER = (
  'driving_vision_tinygrad.pkl', 'driving_policy_tinygrad.pkl',
  'driving_vision_metadata.pkl', 'driving_policy_metadata.pkl',
)


def _sha256(path):
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def _path_under_root(root, raw):
  if type(raw) is not str or not raw or '\\' in raw:
    raise ValueError('resource path must be nonempty POSIX relative text')
  relative = PurePosixPath(raw)
  if (str(relative) != raw or relative.is_absolute() or ':' in raw or
      any(part in ('', '.', '..') for part in relative.parts)):
    raise ValueError('resource path escapes or is not canonical')
  candidate = root.joinpath(*relative.parts)
  resolved = candidate.resolve(strict=True)
  resolved.relative_to(root)
  if not candidate.is_file():
    raise ValueError('resource is not a regular file')
  return candidate


def _resource_identity(root, row):
  raw = row.get('path')
  if (type(row.get('bytes')) is not int or row['bytes'] < 0 or
      type(row.get('sha256')) is not str or len(row['sha256']) != 64 or
      any(ch not in '0123456789abcdef' for ch in row['sha256']) or
      type(row.get('role')) is not str or not row['role'] or
      type(row.get('source')) is not str or not row['source'] or
      type(row.get('license')) is not str or not row['license']):
    raise ValueError('resource row contract invalid')
  path = _path_under_root(root, raw)
  return path.stat().st_size, _sha256(path)


def _verify_resource(root, row):
  size, digest = _resource_identity(root, row)
  if size != row['bytes'] or digest != row['sha256']:
    raise ValueError('resource identity drift')


def _constant(node, constants):
  if isinstance(node, ast.Name) and node.id in constants:
    return constants[node.id]
  if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'tuple':
    if len(node.args) != 1 or not isinstance(node.args[0], ast.GeneratorExp):
      raise ValueError('unexpected tuple expression in profile source')
    generator = node.args[0]
    if len(generator.generators) != 1 or not isinstance(generator.generators[0].iter, ast.Tuple):
      raise ValueError('unexpected semantic generator in profile source')
    return tuple(ast.literal_eval(item) for item in generator.generators[0].iter.elts)
  return ast.literal_eval(node)


def _profile_defaults(tree):
  for node in tree.body:
    if not isinstance(node, ast.ClassDef) or node.name != 'TrafficLightProfile':
      continue
    values = {}
    for member in node.body:
      if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name) and member.value is not None:
        values[member.target.id] = ast.literal_eval(member.value)
    return values
  raise ValueError('TrafficLightProfile declaration missing')


def _registered_profiles(path):
  tree = ast.parse(path.read_bytes(), filename=str(path))
  constants = {}
  for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
      name = node.targets[0].id
      if name in ('SIX_NAMES', 'LEGACY_NAMES', 'SIX_SEMANTICS', 'LEGACY_SEMANTICS'):
        constants[name] = _constant(node.value, constants)
  registry = next((node.value for node in tree.body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1 and
                   isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'PROFILES'), None)
  defaults = _profile_defaults(tree)
  if not isinstance(registry, ast.Tuple):
    raise ValueError('PROFILES registry is not a tuple')
  result = {}
  for row in registry.elts:
    if not isinstance(row, ast.Call) or not isinstance(row.func, ast.Name) or row.func.id != 'TrafficLightProfile':
      raise ValueError('unexpected traffic profile registry row')
    if len(row.args) < 6:
      raise ValueError('traffic profile row is incomplete')
    profile_id, digest = ast.literal_eval(row.args[0]), ast.literal_eval(row.args[1])
    names = _constant(row.args[2], constants)
    input_shape, output_shape = _constant(row.args[3], constants), _constant(row.args[4], constants)
    semantics = _constant(row.args[5], constants)
    fields = dict(defaults)
    fields.update({keyword.arg: _constant(keyword.value, constants) for keyword in row.keywords if keyword.arg})
    result[profile_id] = {
      'profile_id': profile_id, 'sha256': digest, 'names': list(names),
      'input': {'name': fields['input_name'], 'shape': list(input_shape), 'dtype': fields['dtype'],
                'layout': fields['input_layout']},
      'output': {'name': fields['output_name'], 'shape': list(output_shape), 'dtype': fields['dtype'],
                 'layout': fields['output_layout']},
      'semantics': [list(item) for item in semantics], 'license': fields['license'],
    }
  return result


def check_resources(root):
  root = Path(root).resolve(strict=True)
  errors = []
  manifest_path = _path_under_root(root, str(MANIFEST_RELATIVE))
  manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
  if type(manifest) is not dict or manifest.get('schema_version') != 1:
    raise ValueError('unsupported model resource manifest')
  rows = manifest.get('files')
  if type(rows) is not list:
    raise ValueError('manifest files must be a list')
  indexed = {}
  for row in rows:
    if type(row) is not dict:
      errors.append('file row is not an object')
      continue
    raw = row.get('path')
    try:
      if raw in indexed:
        errors.append('duplicate resource path: ' + str(raw))
        continue
      indexed[raw] = row
      try:
        _verify_resource(root, row)
      except ValueError as exc:
        if 'identity drift' in str(exc):
          errors.append('resource identity drift: ' + raw)
        else:
          raise
    except (OSError, ValueError, TypeError) as exc:
      errors.append('resource unavailable/unsafe %s: %s' % (raw, type(exc).__name__))

  groups = {row.get('id'): row for row in manifest.get('bundles', []) if type(row) is dict}
  default = groups.get('driving_default_four')
  if default is None or tuple(default.get('artifacts', ())) != FROZEN_ORDER:
    errors.append('default driving bundle order mismatch')
  else:
    for name in FROZEN_ORDER:
      expected_role = 'driving_default_' + ('runner_' if name.endswith('_tinygrad.pkl') else 'restricted_metadata_') + \
        ('vision' if name.startswith('driving_vision') else 'policy')
      row = indexed.get('selfdrive/modeld/models/' + name)
      if row is None or row.get('role') != expected_role:
        errors.append('default driving artifact role missing/mismatched: ' + name)
  dm = groups.get('dmonitoring_conditional_two')
  if dm is None or dm.get('required') is not False or tuple(dm.get('artifacts', ())) != (
      'dmonitoring_model_tinygrad.pkl', 'dmonitoring_model_metadata.pkl'):
    errors.append('dmonitoring conditional two-artifact declaration mismatch')

  generation = manifest.get('generation', {})
  for key, role in (('rules', 'model_generation_rules'), ('metadata_generator', 'metadata_generator'),
                    ('runner_generator', 'tinygrad_runner_generator_entrypoint')):
    path = generation.get(key) if type(generation) is dict else None
    row = indexed.get(path)
    if row is None or row.get('role') != role:
      errors.append('generation source role missing/mismatched: ' + str(path))
  for path in generation.get('inputs', ()) if type(generation) is dict else ():
    row = indexed.get(path)
    if row is None or not row.get('role', '').startswith(('required_generation_input_', 'conditional_generation_input_')):
      errors.append('generation input identity missing/mismatched: ' + str(path))
  placeholders = generation.get('optional_usb_gpu_placeholders', ()) if type(generation) is dict else ()
  for row in placeholders:
    if (type(row) is not dict or row.get('default') is not False or row.get('bytes') != 19 or
        not row.get('reason')):
      errors.append('optional big-model placeholder must remain excluded from defaults')
      continue
    file_row = indexed.get(row.get('path'))
    if (file_row is None or file_row.get('role') != 'excluded_usb_gpu_placeholder_not_default' or
        file_row.get('bytes') != row['bytes'] or file_row.get('sha256') != row.get('sha256')):
      errors.append('optional placeholder identity/role mismatch: ' + str(row.get('path')))

  profiles_path = _path_under_root(root, 'selfdrive/experience/perception/profiles.py')
  source_row = indexed.get('selfdrive/experience/perception/profiles.py')
  if source_row is None or source_row.get('role') != 'traffic_profile_contract_source':
    errors.append('traffic profile source identity row missing')
  preprocessing_path = manifest.get('traffic_preprocessing_source')
  preprocessing_row = indexed.get(preprocessing_path)
  if (preprocessing_row is None or
      preprocessing_row.get('role') != 'traffic_observer_preprocessing_source'):
    errors.append('traffic preprocessing source identity row missing')
  try:
    registered = _registered_profiles(profiles_path)
    declared_rows = manifest.get('traffic_profiles')
    declared = {row.get('profile_id'): row for row in declared_rows if type(row) is dict}
    if set(declared) != set(registered):
      errors.append('traffic profile id set differs from source registry')
    for profile_id, expected in registered.items():
      row = declared.get(profile_id)
      if row is None:
        continue
      actual = {key: row.get(key) for key in ('profile_id', 'sha256', 'names', 'input', 'output', 'semantics', 'license')}
      contract = dict(expected)
      contract['input'] = dict(expected['input'], normalization=
                               'RGB channel order, NCHW, float32 divided by 255.0, letterbox fill 114')
      if actual != contract:
        errors.append('traffic profile declaration mismatch: ' + profile_id)
      model_path = row.get('model_path')
      default_resource = row.get('default_resource')
      if default_resource:
        resource = indexed.get(model_path)
        if (model_path is None or resource is None or resource.get('sha256') != row.get('sha256') or
            resource.get('role') != 'default_traffic_observer_model'):
          errors.append('default traffic model resource mismatch: ' + profile_id)
      elif model_path is not None:
        errors.append('external candidate profile must not become a bundled default: ' + profile_id)
  except (OSError, SyntaxError, ValueError, TypeError) as exc:
    errors.append('traffic profile source/manifest invalid: ' + type(exc).__name__)

  required_modules = manifest.get('required_modules')
  if type(required_modules) is not list or not required_modules:
    errors.append('required_modules declaration missing')
  else:
    seen_modules = set()
    for row in required_modules:
      if (type(row) is not dict or type(row.get('name')) is not str or not row['name'] or
          type(row.get('profile')) is not str or not row['profile'] or
          type(row.get('native')) is not bool or type(row.get('owned')) is not bool):
        errors.append('required module row invalid')
        continue
      if row['name'] in seen_modules:
        errors.append('duplicate required module: ' + row['name'])
      seen_modules.add(row['name'])
  native_consumers = manifest.get('native_consumers')
  if type(native_consumers) is not list or not native_consumers:
    errors.append('native_consumers declaration missing')
  else:
    for row in native_consumers:
      if (type(row) is not dict or not all(type(row.get(key)) is str and row[key]
                                           for key in ('name', 'profile', 'artifact')) or
          type(row.get('optional')) is not bool or row.get('artifact') not in groups):
        errors.append('native consumer row invalid')

  return {'ok': not errors, 'root': str(root), 'manifest': str(manifest_path),
          'checked_files': len(indexed), 'traffic_profiles': len(manifest.get('traffic_profiles', ())),
          'errors': errors}


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
  parser.add_argument('--offline', action='store_true', help='assert this check performs no network access')
  parser.add_argument('--check-only', action='store_true', help='read identities and contracts only')
  args = parser.parse_args(argv)
  try:
    result = check_resources(args.root)
  except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
    result = {'ok': False, 'root': str(args.root), 'errors': ['checker input invalid: ' + type(exc).__name__]}
  print(json.dumps(result, ensure_ascii=False, sort_keys=True))
  return 0 if result['ok'] else 2


if __name__ == '__main__':
  raise SystemExit(main())
