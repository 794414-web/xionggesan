"""Separate device-free core imports from the Linux native import gate.

Neither gate constructs a CLContext, opens a camera, or runs modeld.main.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.model_state import InputQueues, ModelState
from openpilot.selfdrive.modeld.runners.inference_backend import SessionBundleRunner
from openpilot.selfdrive.modeld.runners.tinygrad_backend import TinygradBackend, ModelRuntime


def import_contract():
  assert modeld.InputQueues is InputQueues
  assert modeld.ModelState is ModelState
  assert SessionBundleRunner.__name__ == 'SessionBundleRunner'
  assert TinygradBackend.__name__ == 'TinygradBackend'
  assert ModelRuntime.__name__ == 'ModelRuntime'
  assert 'tinygrad.tensor' not in sys.modules
  return {'status': 'normal_import_passed', 'module': 'openpilot.selfdrive.modeld.modeld',
          'state_owner': 'openpilot.selfdrive.modeld.model_state',
          'device_runtime_imported': 'tinygrad.tensor' in sys.modules}


def native_import_contract():
  core = import_contract()
  import cereal.messaging as messaging
  from openpilot.common.params import Params
  from msgq.visionipc import VisionIpcClient, VisionStreamType
  from openpilot.selfdrive.modeld.models.commonmodel_pyx import CLContext, DrivingModelFrame

  native_symbols = (Params, VisionIpcClient, VisionStreamType, CLContext, DrivingModelFrame)
  origins = {}
  for symbol in native_symbols:
    module = sys.modules[symbol.__module__]
    origin = getattr(module, '__file__', None)
    if origin is None:
      raise RuntimeError('native import has no source/extension origin: ' + symbol.__module__)
    origins[symbol.__name__] = str(Path(origin).resolve())
  return {**core, 'status': 'native_import_passed', 'native_symbol_origins': origins,
          'messaging_origin': str(Path(messaging.__file__).resolve()),
          'context_constructed': False, 'driver_executed': False}


class ModeldRuntimeIntegrationTests(unittest.TestCase):
  def test_core_module_imports_without_device_or_duplicate_state(self):
    evidence = import_contract()
    self.assertEqual(evidence['status'], 'normal_import_passed')
    self.assertFalse(evidence['device_runtime_imported'])


class ModeldExceptionHandlerTests(unittest.TestCase):
  """Execute exact source handlers with only their reporting import leaf supplied.

  This is an AST handler test, separate from normal/core and native import proof.
  The production main body is never included or called, and sys.modules is untouched.
  """
  def handler_code(self):
    source = Path(modeld.__file__)
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    entrypoint = next(node for node in tree.body if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "__name__ == '__main__'")
    handlers = entrypoint.body[0].handlers
    guarded_raise = ast.Try(body=[ast.Raise(exc=ast.Name(id='primary_error', ctx=ast.Load()))],
                           handlers=handlers, orelse=[], finalbody=[])
    return compile(ast.fix_missing_locations(ast.Module(body=[guarded_raise], type_ignores=[])),
                   str(source), 'exec')

  def execute_handler(self, error, *, reporting_error=None):
    events = []
    def capture_exception():
      events.append(('capture', sys.exception()))
      if reporting_error is not None:
        raise reporting_error
    sentry_leaf = SimpleNamespace(sentry=SimpleNamespace(capture_exception=capture_exception))
    logging_leaf = SimpleNamespace(cloudlog=SimpleNamespace(warning=lambda message: events.append(('warning', message))))
    def import_reporting(name, globals=None, locals=None, fromlist=(), level=0):
      if name == 'openpilot.system':
        return sentry_leaf
      if name == 'openpilot.common.swaglog':
        return logging_leaf
      return builtins.__import__(name, globals, locals, fromlist, level)
    namespace = {'primary_error': error, 'PROCESS_NAME': modeld.PROCESS_NAME,
                 '__builtins__': {**vars(builtins), '__import__': import_reporting}}
    try:
      exec(self.handler_code(), namespace)
    except BaseException as actual:
      return events, actual
    return events, None

  def test_exception_reports_and_reraises_original_without_module_global_reporter(self):
    primary = RuntimeError('original model failure')
    events, actual = self.execute_handler(primary)
    self.assertIs(actual, primary)
    self.assertEqual(events, [('capture', primary)])

  def test_reporting_failure_preserves_original_and_adds_diagnostic_note(self):
    primary = RuntimeError('original model failure')
    events, actual = self.execute_handler(primary, reporting_error=RuntimeError('reporting unavailable'))
    self.assertIs(actual, primary)
    self.assertEqual(events, [('capture', primary)])
    self.assertEqual(primary.__notes__, ['exception reporting: reporting unavailable'])

  def test_keyboard_interrupt_uses_its_lazy_logger(self):
    events, actual = self.execute_handler(KeyboardInterrupt())
    self.assertIsNone(actual)
    self.assertEqual(events, [('warning', 'child selfdrive.modeld.modeld got SIGINT')])


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--core-import-only', action='store_true')
  mode.add_argument('--import-only', action='store_true', help='Require real native Params/IPC/commonmodel imports.')
  args, unittest_args = parser.parse_known_args()
  if args.import_only or args.core_import_only:
    if unittest_args:
      parser.error('unexpected arguments: ' + ' '.join(unittest_args))
    evidence = native_import_contract() if args.import_only else import_contract()
    print('MODELD_INTEGRATION ' + json.dumps(evidence, sort_keys=True))
  else:
    unittest.main(argv=[sys.argv[0], *unittest_args])
