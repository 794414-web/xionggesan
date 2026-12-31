"""Offline identity checks for model resources; never loads weights or runtimes."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

from tools import model_resource_check as checker


class ModelResourceManifestTests(unittest.TestCase):
  def test_current_manifest_hashes_and_contracts(self):
    result = checker.check_resources(ROOT)
    self.assertTrue(result['ok'], result['errors'])
    self.assertEqual(result['checked_files'], 17)
    self.assertEqual(result['traffic_profiles'], 3)

  def test_frozen_default_and_conditional_resource_roles(self):
    manifest = json.loads((ROOT / 'selfdrive/modeld/model_resources.json').read_text(encoding='utf-8'))
    groups = {row['id']: row for row in manifest['bundles']}
    self.assertEqual(tuple(groups['driving_default_four']['artifacts']), checker.FROZEN_ORDER)
    self.assertTrue(groups['driving_default_four']['required'])
    self.assertFalse(groups['dmonitoring_conditional_two']['required'])
    roles = {row['path']: row['role'] for row in manifest['files']}
    self.assertEqual(roles['selfdrive/modeld/models/driving_vision_tinygrad.pkl'],
                     'driving_default_runner_vision')
    self.assertEqual(roles['selfdrive/modeld/models/driving_policy_metadata.pkl'],
                     'driving_default_restricted_metadata_policy')
    for placeholder in manifest['generation']['optional_usb_gpu_placeholders']:
      self.assertFalse(placeholder['default'])
      self.assertEqual(placeholder['bytes'], 19)
      self.assertEqual(roles[placeholder['path']], 'excluded_usb_gpu_placeholder_not_default')

  def test_required_module_and_native_consumer_declarations_are_explicit(self):
    manifest = json.loads((ROOT / 'selfdrive/modeld/model_resources.json').read_text(encoding='utf-8'))
    modules = {row['name']: row for row in manifest['required_modules']}
    self.assertEqual(modules['openpilot.selfdrive.experience.perception.vision_state']['profile'],
                     'stdlib_offline')
    self.assertFalse(modules['openpilot.selfdrive.experience.perception.vision_state']['native'])
    consumers = {row['artifact']: row for row in manifest['native_consumers']}
    self.assertFalse(consumers['driving_default_four']['optional'])
    self.assertTrue(consumers['dmonitoring_conditional_two']['optional'])

  def test_profile_source_is_parsed_as_ast_and_matches_manifest(self):
    manifest = json.loads((ROOT / 'selfdrive/modeld/model_resources.json').read_text(encoding='utf-8'))
    parsed = checker._registered_profiles(ROOT / 'selfdrive/experience/perception/profiles.py')
    declared = {row['profile_id']: row for row in manifest['traffic_profiles']}
    self.assertEqual(set(parsed), set(declared))
    for profile_id, actual in parsed.items():
      row = declared[profile_id]
      self.assertEqual(row['names'], actual['names'])
      self.assertEqual(row['input']['shape'], actual['input']['shape'])
      self.assertEqual(row['input']['layout'], actual['input']['layout'])
      self.assertEqual(row['output']['shape'], actual['output']['shape'])
      self.assertEqual(row['semantics'], actual['semantics'])

  def test_hash_mismatch_and_escaping_symlink_are_rejected(self):
    with tempfile.TemporaryDirectory() as temp:
      base = Path(temp).resolve()
      root = base / 'root'
      root.mkdir()
      file = root / 'model.bin'
      file.write_bytes(b'owned fixture')
      row = {'path': 'model.bin', 'bytes': len(b'owned fixture'),
             'sha256': hashlib.sha256(b'wrong').hexdigest(), 'role': 'fixture',
             'source': 'owned test bytes', 'license': 'test fixture'}
      with self.assertRaisesRegex(ValueError, 'identity drift'):
        checker._verify_resource(root, row)
      with self.assertRaises(ValueError):
        checker._path_under_root(root, '../outside')
      outside = base / 'outside'
      outside.write_bytes(b'outside')
      link = root / 'escape'
      try:
        link.symlink_to(outside)
      except (OSError, NotImplementedError):
        self.skipTest('symlink creation is unavailable in this test environment')
      with self.assertRaises(ValueError):
        checker._path_under_root(root, 'escape')


if __name__ == '__main__':
  unittest.main(verbosity=2)
