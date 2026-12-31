"""Complete manager process/config modules; real bounded OS children exit 0/7.

No manager main or service launcher runs. OS subprocess creation is the only
process leaf replaced; the production start/ensure/stop methods execute intact.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import importlib
import os
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
from tools.tests.test_assistant_service_integration import native_leaves, MemoryParams


class OSChild:
  created = []
  exit_value = 0
  delay = .02
  def __init__(self, **kwargs):
    self.kwargs = kwargs
    self.child = None
    self.created.append(self)
  def start(self):
    self.child = subprocess.Popen([sys.executable, '-I', '-S', '-B', '-c',
      'import sys,time;time.sleep('+str(self.delay)+');sys.exit('+str(self.exit_value)+')'],
      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  @property
  def pid(self):
    return None if self.child is None else self.child.pid
  @property
  def exitcode(self):
    return None if self.child is None else self.child.poll()
  def is_alive(self):
    return self.child is not None and self.child.poll() is None
  def join(self, timeout=None):
    try:
      self.child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
      pass


class LifecycleTests(unittest.TestCase):
  def setUp(self):
    OSChild.created = []
    OSChild.delay = .02
    self.patcher = patch.object(PROCESS, 'Process', OSChild)
    self.patcher.start()
    self.addCleanup(self.patcher.stop)
    self.addCleanup(self.cleanup_children)

  @staticmethod
  def cleanup_children():
    for child in OSChild.created:
      if child.child is not None:
        if child.child.poll() is None:
          child.child.terminate()
        child.child.wait(timeout=3)

  def test_true_os_exit_zero_and_seven_are_reaped_and_restarted(self):
    for exit_value in (0, 7):
      with self.subTest(exit=exit_value):
        OSChild.exit_value = exit_value
        process = PROCESS.PythonProcess('owned-child', 'unused.test.module', CONFIG.always_run)
        PROCESS.ensure_running([process], False, MemoryParams(), NS())
        first = process.proc
        first.join(timeout=3)
        self.assertEqual(first.exitcode, exit_value)
        PROCESS.ensure_running([process], False, MemoryParams(), NS())
        self.assertIsNot(process.proc, first)
        self.assertNotEqual(process.proc.pid, first.pid)
        process.proc.join(timeout=3)
        process.stop()
        self.assertIsNone(process.proc)
    print('REAL_OS_RESTART exit0=true exit7=true live_children=0')

  def test_alive_is_not_duplicated_disabled_and_not_run_do_not_resurrect(self):
    OSChild.delay = 30
    process = PROCESS.PythonProcess('owned-child', 'unused.test.module', CONFIG.always_run)
    PROCESS.ensure_running([process], False)
    first = process.proc
    for _ in range(3):
      PROCESS.ensure_running([process], False)
    self.assertIs(process.proc, first)
    self.assertEqual(len(OSChild.created), 1)
    first.child.terminate(); first.join(timeout=3)
    process.enabled = False
    with patch.object(process, 'check_watchdog', side_effect=AssertionError('disabled watchdog ran')):
      PROCESS.ensure_running([process], False)
    self.assertIsNone(process.proc)
    self.assertEqual(len(OSChild.created), 1)
    process.enabled = True
    with patch.object(process, 'check_watchdog', side_effect=AssertionError('not_run watchdog ran')):
      PROCESS.ensure_running([process], False, not_run=['owned-child'])
    self.assertEqual(len(OSChild.created), 1)
    process.should_run = lambda *_: False
    PROCESS.ensure_running([process], False)
    self.assertEqual(len(OSChild.created), 1)

  def test_explicit_stop_remains_stopped_and_signal_escalation_is_unchanged(self):
    import signal
    kill_signal = getattr(signal, 'SIGKILL', 9)
    child = NS(exitcode=None, pid=123, join=lambda: None)
    process = PROCESS.PythonProcess('fake-termination', 'unused', lambda *_: False)
    process.proc = child
    sent = []
    def signal_leaf(sig):
      sent.append(sig)
      if sig == signal.SIGKILL:
        child.exitcode = -int(sig)
    # Windows lacks this Unix constant. The OS signal leaf is already replaced;
    # Linux executes with its native constant and the production policy intact.
    with patch.object(signal, 'SIGKILL', kill_signal, create=True), \
         patch.object(process, 'signal', signal_leaf), patch.object(PROCESS, 'join_process', lambda *_: None):
      process.stop(block=False)
      self.assertTrue(process.shutting_down)
      self.assertEqual(sent, [signal.SIGINT])
      process.stop()
    self.assertEqual(sent, [signal.SIGINT, kill_signal])
    self.assertIsNone(process.proc)
    PROCESS.ensure_running([process], False)
    self.assertIsNone(process.proc)
    self.assertEqual(OSChild.created, [])

  def test_actual_config_default_service_registration_is_unchanged(self):
    for name in ('carrot_man', 'cfif', 'nav_route_bridge'):
      process = CONFIG.managed_processes[name]
      self.assertTrue(process.should_run(False, MemoryParams(), NS()))
      self.assertIsNone(process.watchdog_max_dt)

  def test_external_cfif_owner_disables_manager_duplicate(self):
    old = os.environ.get('CFIF_EXTERNAL_SERVICE')
    try:
      os.environ['CFIF_EXTERNAL_SERVICE'] = '1'
      importlib.reload(CONFIG)
      self.assertFalse(CONFIG.managed_processes['cfif'].enabled)
    finally:
      if old is None:
        os.environ.pop('CFIF_EXTERNAL_SERVICE', None)
      else:
        os.environ['CFIF_EXTERNAL_SERVICE'] = old
      importlib.reload(CONFIG)


if __name__ == '__main__':
  with native_leaves():
    PROCESS = importlib.import_module('openpilot.system.manager.process')
    CONFIG = importlib.import_module('openpilot.system.manager.process_config')
    unittest.main()
