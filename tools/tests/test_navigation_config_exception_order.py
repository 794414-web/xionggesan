"""Regression for construction-order independent native UnknownKeyName fallback."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest


PRIVATE_SOURCE = Path('/root/op_native_candidate/t31_v1/source')
MODULE_NAME = 'openpilot.selfdrive.experience.navigation_config'


def load_candidate(path: Path):
  sys.path.insert(0, str(PRIVATE_SOURCE))
  parent = importlib.import_module('openpilot.selfdrive.experience')
  spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
  if spec is None or spec.loader is None:
    raise RuntimeError(f'cannot load candidate module: {path}')
  module = importlib.util.module_from_spec(spec)
  sys.modules[MODULE_NAME] = module
  setattr(parent, 'navigation_config', module)
  spec.loader.exec_module(module)
  return module


class NavigationConfigExceptionOrderTests(unittest.TestCase):
  def test_explicit_native_params_reads_json_before_default_adapter_construction(self):
    from common.params import Params

    module = load_candidate(CANDIDATE)
    old_root = os.environ.get('PARAMS_ROOT')
    with tempfile.TemporaryDirectory(prefix='i1-navcfg-order-') as temp:
      owned = Path(temp)
      native_root = owned / 'params-native'
      public_root = owned / 'params-public'
      native_root.mkdir()
      public_root.mkdir()
      config = owned / 'nav.json'
      original_json = b'{"DynamicExperimentalSpeed":37,"DynamicExperimentalEnabled":true,"DynamicExperimentalGain":2.5}\n'
      config.write_bytes(original_json)
      os.environ['PARAMS_ROOT'] = str(native_root)
      opts = dict(nav_json_file=str(config), directories=(str(public_root),), read_only=True)
      try:
        # This is deliberately the first adapter construction in this process.
        injected = module.NavigationParamsAdapter(system_params=Params(str(native_root)), **opts)
        self.assertEqual(injected.nav_data['DynamicExperimentalSpeed'], 37)
        # Native Params has its own UnknownKeyName type (not necessarily KeyError).
        self.assertEqual(injected.get_int('DynamicExperimentalSpeed', -12), 37)
        self.assertTrue(injected.get_bool('DynamicExperimentalEnabled', False))
        self.assertEqual(injected.get_float('DynamicExperimentalGain', -1.0), 2.5)

        # Constructing the default-Params adapter later must not change the first
        # adapter's behavior. Both instances consult the same read-only JSON.
        default = module.NavigationParamsAdapter(**opts)
        self.assertEqual(default.get_int('DynamicExperimentalSpeed', -12), 37)
        self.assertEqual(injected.get_int('DynamicExperimentalSpeed', -12), 37)
        self.assertTrue(injected.get_bool('DynamicExperimentalEnabled', False))
        self.assertEqual(injected.get_float('DynamicExperimentalGain', -1.0), 2.5)
        self.assertEqual(config.read_bytes(), original_json)
        self.assertEqual(list(public_root.iterdir()), [])
      finally:
        if old_root is None:
          os.environ.pop('PARAMS_ROOT', None)
        else:
          os.environ['PARAMS_ROOT'] = old_root

  def test_unrelated_backend_error_is_not_treated_as_an_unregistered_key(self):
    module = load_candidate(CANDIDATE)
    with tempfile.TemporaryDirectory(prefix='i1-navcfg-error-') as temp:
      owned = Path(temp)
      config = owned / 'nav.json'
      config.write_text('{"DynamicExperimentalSpeed":37}\n', encoding='utf-8')

      class BrokenParams:
        def get_int(self, key):
          raise ValueError('backend data corruption')

      adapter = module.NavigationParamsAdapter(
        nav_json_file=str(config), system_params=BrokenParams(),
        directories=(), read_only=True)
      with self.assertRaisesRegex(ValueError, 'backend data corruption'):
        adapter.get_int('DynamicExperimentalSpeed', -12)

  def test_putter_falls_back_after_native_unknown_key(self):
    from common.params import Params

    module = load_candidate(CANDIDATE)
    with tempfile.TemporaryDirectory(prefix='i1-navcfg-put-') as temp:
      owned = Path(temp)
      native_root = owned / 'params'
      native_root.mkdir()
      config = owned / 'nav.json'
      config.write_text('{"DynamicExperimentalSpeed":37}\n', encoding='utf-8')
      adapter = module.NavigationParamsAdapter(
        nav_json_file=str(config), system_params=Params(str(native_root)),
        directories=(), read_only=False)
      adapter.put_int('DynamicExperimentalSpeed', 42)
      self.assertEqual(adapter.get_int('DynamicExperimentalSpeed', -12), 42)
      self.assertEqual(json.loads(config.read_text(encoding='utf-8'))['DynamicExperimentalSpeed'], 42)


def main():
  global CANDIDATE
  parser = argparse.ArgumentParser()
  parser.add_argument('--native-source', type=Path, required=True)
  args = parser.parse_args()
  CANDIDATE = args.native_source
  if not CANDIDATE.is_file() or CANDIDATE.is_symlink():
    raise SystemExit(f'candidate must be an exact regular file: {CANDIDATE}')
  suite = unittest.defaultTestLoader.loadTestsFromTestCase(NavigationConfigExceptionOrderTests)
  result = unittest.TextTestRunner(verbosity=2).run(suite)
  return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
  raise SystemExit(main())
