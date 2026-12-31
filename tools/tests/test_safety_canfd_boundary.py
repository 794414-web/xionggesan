"""Four real host safety feature boundaries; no manager, device or ARM execution.

Explicit, exclusive output and reviewed capture are required. FD variants reuse
the unchanged historical harness and 27+4 original tests via normal imports.
Classic variants use only timer/fault/log leaves and real current safety headers.
"""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import traceback
import unittest

from tools.verification.capture import capture_command

CAPTURE_SHA = 'abc0cda9656c6ba3dedfeeee2b14799b46eadb07c011f68b5911a83be8230067'
NETA_SHA = '12311469d518481e67dfe84756ced3d7254014b7003bf109cf75dccfdd6c33bd'
BASE_MODES = [0, 1, 2, 3, 4, 6, 8, 9, 11, 13, 14, 15, 19, 20, 23, 27, 33]
DEBUG_MODES = [10, 17, 21, 22]
VARIANTS = {
  'classic-production': (False, False), 'classic-debug': (False, True),
  'FD-production': (True, False), 'FD-debug': (True, True),
}
HOST_FLAGS = ['-std=gnu11', '-O2', '-Werror=implicit-function-declaration',
              '-Werror=incompatible-pointer-types', '-Werror=array-bounds']

CLASSIC_LEAVES = r'''#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#define MIN(a,b) (((a) < (b)) ? (a) : (b))
#define MAX(a,b) (((a) > (b)) ? (a) : (b))
#define CLAMP(x,lo,hi) MIN(MAX((x),(lo)),(hi))
#define ABS(a) (((a) < 0) ? -(a) : (a))
#define UNUSED(x) ((void)(x))
#define print(x) ((void)(x))
#define putui(x) ((void)(x))
#define puth(x) ((void)(x))
#define FAULT_RELAY_MALFUNCTION 1U
static uint32_t boundary_time;
static uint32_t boundary_faults;
uint32_t microsecond_timer_get(void) { return boundary_time; }
uint32_t get_ts_elapsed(uint32_t ts, uint32_t ts_last) { return ts - ts_last; }
void fault_occurred(uint32_t f) { boundary_faults |= f; }
void fault_recovered(uint32_t f) { boundary_faults &= ~f; }
#include "can.h"
#include "safety.h"
'''

BOUNDARY_EXPORTS = r'''
#define BAPI __attribute__((visibility("default")))
BAPI int boundary_capacity(void) { return sizeof(((CANPacket_t *)0)->data); }
BAPI int boundary_canfd(void) {
#ifdef CANFD
  return 1;
#else
  return 0;
#endif
}
BAPI int boundary_mode(void) { return current_safety_mode; }
BAPI int boundary_param(void) { return current_safety_param; }
BAPI uintptr_t boundary_hooks(void) { return (uintptr_t)current_hooks; }
BAPI uintptr_t boundary_nooutput(void) { return (uintptr_t)&nooutput_hooks; }
BAPI int boundary_controls(void) { return controls_allowed; }
BAPI void boundary_set_controls(int value) { controls_allowed = value != 0; }
BAPI int boundary_rx_count(void) { return current_safety_config.rx_checks_len; }
BAPI int boundary_tx_count(void) { return current_safety_config.tx_msgs_len; }
BAPI int boundary_init(int mode, int param) { return set_safety_hooks(mode, param); }
static bool boundary_packet(CANPacket_t *p, int addr, int bus, const uint8_t *data, int len) {
  if ((len < 0) || ((size_t)len > sizeof(p->data)) || (bus < 0) || (bus > 7) || ((len > 0) && (data == NULL))) { return false; }
  int dlc = -1;
  for (int i = 0; i < 16; i++) { if (dlc_to_len[i] == len) { dlc = i; } }
  if (dlc < 0) { return false; }
  *p = (CANPacket_t){0};
  p->addr = addr; p->bus = bus; p->data_len_code = dlc; p->fd = len > 8;
  for (int i = 0; i < len; i++) { p->data[i] = data[i]; }
  return true;
}
BAPI int boundary_rx(int addr, int bus, const uint8_t *data, int len) {
  CANPacket_t p;
  return boundary_packet(&p, addr, bus, data, len) && safety_rx_hook(&p);
}
BAPI int boundary_tx(int addr, int bus, const uint8_t *data, int len) {
  CANPacket_t p;
  return boundary_packet(&p, addr, bus, data, len) && safety_tx_hook(&p);
}
BAPI int boundary_fwd(int bus, int addr) { return safety_fwd_hook(bus, addr); }
'''


def sha(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path: Path) -> dict:
  return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def new_json(path: Path, value):
  with path.open('x', encoding='utf-8') as stream:
    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def load_module(name: str, path: Path):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def expected_modes(fd: bool, debug: bool):
  return sorted(BASE_MODES + (DEBUG_MODES if debug else []) + ([28, 35] if fd else []))


def select_output(args):
  """One explicitly bound retry; never search/increment or alter old evidence."""
  requested = args.output_new
  if not requested.exists():
    assert not requested.is_symlink()
    requested.mkdir(mode=0o700, exist_ok=False)
    return {'requested_root': str(requested), 'actual_output': str(requested), 'prior_failure': None}
  from tools.verification.capture import audit_receipts
  guard_path = Path('/mnt/e/Downloads/OP (1)/OP完整性提升_20261212/implementation/native_current/runs/safety_canfd_boundary.v1.retry2.guard.json')
  assert sha(guard_path) == '44c301c0460d4cfb211fac8aa08b37e34517f6bf3bb6e3ef809361aed9cc7941'
  guard = json.loads(guard_path.read_bytes())
  assert guard['requested_root'] == str(requested) and guard['only_retry_child'] == 'retry-2'
  assert guard['capture_count'] == 18 and len(guard['original_file_inventory']) == 69
  for path in (requested, *requested.parents):
    assert not path.is_symlink()
    if path == args.tree.parent:
      break
  assert {'device': requested.lstat().st_dev, 'inode': requested.lstat().st_ino} == guard['root_lstat']
  actual = requested / 'retry-2'
  assert not os.path.lexists(actual) and not (requested / 'result.json').exists()
  expected_paths = {row['path'] for row in guard['original_file_inventory']}
  actual_paths = set()
  allowed_dirs = {Path('.')}
  for name in expected_paths:
    allowed_dirs.update(Path(name).parents)
  for path in requested.rglob('*'):
    assert not path.is_symlink()
    if path.is_dir():
      assert path.relative_to(requested) in allowed_dirs
    else:
      assert path.is_file()
      actual_paths.add(path.relative_to(requested).as_posix())
  assert actual_paths == expected_paths
  for row in guard['original_file_inventory']:
    path = requested / row['path']
    assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
  records = [json.loads(path.read_bytes()) for path in sorted(requested.rglob('receipt.json'))]
  assert len(records) == 18 and audit_receipts(records)['success']
  assert sum(record['actual_exit_code'] == 0 for record in records) == 17
  for record in records:
    for stream in record['streams'].values():
      path = Path(stream['path'])
      assert path.stat().st_size == stream['bytes'] and sha(path) == stream['sha256']
  failure = json.loads((requested / 'failure.json').read_bytes())
  assert failure['status'] == 'failed' and len(failure['completed_child_receipts']) == 18
  assert json.loads((requested / 'inputs.before.json').read_bytes()) == failure['current_sources']
  for row in failure['current_sources']:
    if row['path'] != str(Path(__file__).resolve()):
      assert identity(Path(row['path'])) == row
  actual.mkdir(mode=0o700, exist_ok=False)
  args.output_new = actual
  return {'requested_root': str(requested), 'actual_output': str(actual), 'guard': identity(guard_path),
          'prior_failure': identity(requested / 'failure.json'), 'original_files_unchanged': 69,
          'retry_policy': 'single retry-2, exclusive; existing retry or another failure stops'}


def check_variant(args):
  """Fresh process per library; subject functions and assertions are unmodified."""
  fd, debug = VARIANTS[args._variant_check]
  directory = args.output_new / args._variant_check
  path = directory / 'real_safety.so'
  lib = ctypes.CDLL(str(path))
  for name in ('boundary_hooks', 'boundary_nooutput'):
    getattr(lib, name).restype = ctypes.c_size_t
  for name in ('boundary_rx', 'boundary_tx'):
    getattr(lib, name).argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.c_int]
  assert lib.boundary_capacity() == (64 if fd else 8)
  assert lib.boundary_canfd() == int(fd)
  cold = {'mode': lib.boundary_mode(), 'hooks_are_nooutput': lib.boundary_hooks() == lib.boundary_nooutput(),
          'controls': bool(lib.boundary_controls())}
  assert cold == {'mode': 0, 'hooks_are_nooutput': True, 'controls': False}
  registered = []
  for mode in range(64):
    assert lib.boundary_init(19, 0) == 0
    result = lib.boundary_init(mode, 0)
    if result == 0:
      registered.append(mode)
    else:
      assert result == -1 and lib.boundary_mode() == 19
  assert registered == expected_modes(fd, debug), registered
  result = {'variant': args._variant_check, 'capacity': lib.boundary_capacity(), 'CANFD': bool(fd),
            'library': identity(path), 'cold': cold, 'actual_registered_modes': registered,
            'native_executed': 'host safety library only, never ARM or hardware'}
  if not fd:
    data = (ctypes.c_uint8 * 8)(*([0] * 8))
    attempts = []
    for param in (0, 1):
      assert lib.boundary_init(19, 0) == 0
      previous_hooks = lib.boundary_hooks()
      lib.boundary_set_controls(1)
      status = lib.boundary_init(35, param)
      assert status == -1 and lib.boundary_mode() == 19 and lib.boundary_param() == 0
      assert lib.boundary_hooks() == previous_hooks == lib.boundary_nooutput()
      assert lib.boundary_controls() == 0 and lib.boundary_rx_count() == lib.boundary_tx_count() == 0
      assert lib.boundary_tx(0x08E, 0, data, 8) == 0
      assert lib.boundary_fwd(0, 0x123) == -1 and lib.boundary_fwd(2, 0x123) == -1
      assert lib.boundary_rx(0x123, 0, data, 8) == 1 and lib.boundary_controls() == 0
      # Must reject before copying: this is NOT the FD legacy len64 harness.
      long_data = (ctypes.c_uint8 * 16)(*([0] * 16))
      assert lib.boundary_rx(0x193, 2, long_data, 16) == 0
      attempts.append({'parameter': param, 'status': status, 'retained_mode': 19, 'retained_nooutput_hooks': True,
                       'controls': False, 'TX': False, 'FWD': -1, 'ordinary_RX_valid_without_authority': True,
                       'oversize_rejected_before_copy': True})
    assert lib.boundary_init(3, 0) == 0
    previous_hooks = lib.boundary_hooks()
    assert lib.boundary_init(35, 1) == -1 and lib.boundary_mode() == 3 and lib.boundary_hooks() == previous_hooks
    result.update(nooutput_then_reject35=attempts, other_prior_mode={'mode': 3, 'retained_hooks': True,
                  'not_automatic_nooutput': lib.boundary_hooks() != lib.boundary_nooutput()})
  else:
    runner = load_module('original_native_runner', args.history_root / 'run_native.py')
    native = runner.NativeSafety(path)  # Never call historical main/output defaults.
    for param in (0, 1):
      assert lib.boundary_init(35, param) == 0 and lib.boundary_mode() == 35
    neta = load_module('current_original_neta_tests', args.tree / 'opendbc_repo/opendbc/safety/tests/test_neta.py')
    authority = load_module('original_public_authority_tests', args.history_root / 'test_public_authority.py')
    modules = [neta, authority]
    suites = []
    for module, count in zip(modules, (27, 4)):
      module.NATIVE_SAFETY = native
      suite = unittest.defaultTestLoader.loadTestsFromModule(module)
      assert suite.countTestCases() == count
      suites.append(suite)
    execution = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(unittest.TestSuite(suites))
    result.update(tests_run=execution.testsRun, failures=[str(test) for test, _ in execution.failures],
                  errors=[str(test) for test, _ in execution.errors], skipped=[str(test) for test, _ in execution.skipped],
                  helper_modes=authority.TESTED_MODES, helper_scope='4 methods enumerate modes x flags; not full per-policy message/CRC qualification')
    assert execution.wasSuccessful() and execution.testsRun == 31 and not execution.skipped
    assert authority.TESTED_MODES == registered
  new_json(directory / 'runtime.json', result)
  print(json.dumps(result, ensure_ascii=False), flush=True)
  return 0


def driver(args):
  from tools import native_candidate as c
  root = args.tree.parent
  c.owner(root, 't69_I0_resume_20261213')
  assert args.tree == Path('/root/op_native_candidate/t31_v1/source')
  assert args.output_new == root / 'output/safety-canfd-boundary-v1'
  assert not args.output_new.is_symlink()
  safety = args.tree / 'opendbc_repo/opendbc/safety'
  assert (safety / 'safety/safety_neta.h').stat().st_size == 16641
  assert sha(safety / 'safety/safety_neta.h') == NETA_SHA
  assert sha(safety / 'safety/neta_forwarding_compat.h') == 'd0f58976c486676392cfe0df85fc906447543a19b1fa0951fa1a2139265800db'
  assert sha(args.tree / 'tools/verification/capture.py') == CAPTURE_SHA
  for field in ('cc', 'nm', 'readelf'):
    original = getattr(args, field)
    assert original.is_absolute() and original.is_file()
  source_paths = sorted(set([*safety.glob('*.h'), *(safety / 'safety').glob('*.h'),
    safety / 'board/can_declarations.h', safety / 'tests/test_neta.py',
    args.tree / 'panda/board/can.h', args.tree / 'panda/board/can_declarations.h',
    args.tree / 'opendbc_repo/opendbc/dbc/neta_s_canfd.dbc', Path(__file__).resolve(),
    args.tree / 'tools/verification/capture.py', args.tree / 'tools/verification/identity.py',
    *(args.history_root / name for name in ('run_native.py', 'native_harness.c', 'test_public_authority.py'))]))
  before = [identity(path) for path in source_paths]
  output_selection = select_output(args)
  new_json(args.output_new / 'output-selection.json', output_selection)
  new_json(args.output_new / 'inputs.before.json', before)
  records = []
  def run(argv, directory, label, extra=(), timeout=180):
    record = capture_command(argv, output_new=directory / 'captures' / label, cwd=args.tree,
      env=os.environ.copy(), inputs=tuple(dict.fromkeys([*source_paths, *extra])), timeout=timeout,
      parent_id=os.getenv('VERIFICATION_EXECUTION_ID'), network='deny', isolation='external',
      external_isolation={'network': 'inherited Linux unshare --net from native_candidate.run_child',
        'write_boundary': str(args.output_new), 'native_scope': 'host clang/readelf/nm or exact host test library, no device/ARM execution',
        'not_OS_filesystem_sandbox': True})
    records.append(record)
    print(json.dumps({'child': label, 'execution_id': record['execution_id'], 'actual_exit_code': record['actual_exit_code'],
                      'status': record['status'], 'receipt': record['output_paths'][-1]}), flush=True)
    if record['status'] != 'passed':
      raise RuntimeError('actual child failed: ' + label + ': ' + str(record['actual_exit_code']))
    return record
  try:
    tools = {name: identity(getattr(args, name).resolve(strict=True)) for name in ('cc', 'nm', 'readelf')}
    for name in tools:
      run([tools[name]['path'], '--version'], args.output_new, name + '-version')
    outcomes = []
    for variant, (fd, debug) in VARIANTS.items():
      directory = args.output_new / variant
      directory.mkdir()
      wrapper = directory / 'boundary.c'
      prefix = '#include ' + json.dumps(str(args.history_root / 'native_harness.c'), ensure_ascii=False) + '\n' if fd else CLASSIC_LEAVES
      with wrapper.open('x', encoding='utf-8') as stream:
        stream.write(prefix + BOUNDARY_EXPORTS)
      flags = [*HOST_FLAGS, *([] if fd else ['-DSTM32F4']), *(['-DALLOW_DEBUG'] if debug else []),
               '-I' + str(safety), '-I' + str(args.tree / 'panda/board')]
      cc = tools['cc']['path']
      run([cc, *flags, '-E', str(wrapper), '-o', str(directory / 'preprocessed.c')], directory, 'preprocess', (wrapper,))
      run([cc, *flags, '-E', '-dM', str(wrapper), '-o', str(directory / 'macros.txt')], directory, 'macros', (wrapper,))
      run([cc, *flags, '-M', str(wrapper), '-MF', str(directory / 'dependencies.d')], directory, 'dependencies', (wrapper,))
      preprocessed = (directory / 'preprocessed.c').read_text(encoding='utf-8')
      macros = (directory / 'macros.txt').read_text(encoding='utf-8')
      dependencies = (directory / 'dependencies.d').read_text(encoding='utf-8')
      has_fd = re.search(r'^#define CANFD(?:\s|$)', macros, flags=re.M) is not None
      assert has_fd == fd
      if fd:
        assert 'safety_neta.h' in dependencies and 'neta_rx_length_valid' in preprocessed
        assert 'valid=(current_safety_mode!=35U)||neta_rx_length_valid(to_push);' in re.sub(r'\s+', '', preprocessed)
      else:
        assert 'safety_neta.h' not in dependencies
        assert re.search(r'\bneta_[A-Za-z_0-9]*', preprocessed) is None
      library = directory / 'real_safety.so'
      run([cc, *flags, '-shared', '-fPIC', str(wrapper), '-o', str(library)], directory, 'compile', (wrapper,))
      raw = library.read_bytes()
      assert raw[:6] == b'\x7fELF\x02\x01' and int.from_bytes(raw[18:20], 'little') == 62
      symbols = run([tools['nm']['path'], '-a', str(library)], directory, 'nm', (wrapper, library))
      import base64
      symbols_text = base64.b64decode(symbols['streams']['stdout']['base64']).decode('utf-8')
      if not fd:
        assert re.search(r'\bneta_[A-Za-z_0-9]*', symbols_text) is None
      run([tools['readelf']['path'], '-h', '-d', str(library)], directory, 'readelf', (wrapper, library))
      argv = ['/usr/bin/env', sys.executable, '-B', '-m', 'tools.tests.test_safety_canfd_boundary',
        '--tree', str(args.tree), '--history-root', str(args.history_root), '--output-new', str(args.output_new),
        '--cc', str(args.cc), '--nm', str(args.nm), '--readelf', str(args.readelf), '--_variant-check', variant]
      run(argv, directory, 'runtime', (wrapper, library), timeout=300)
      runtime = json.loads((directory / 'runtime.json').read_bytes())
      outcomes.append({'name': variant, 'flags': flags, 'runtime': runtime,
        'artifacts': [identity(directory / name) for name in ('boundary.c', 'preprocessed.c', 'macros.txt', 'dependencies.d', 'real_safety.so', 'runtime.json')],
        'noNETA_preprocessor_and_nm': not fd, 'FD_optimized_symbol_absence_not_used_as_failure': fd})
    after = [identity(path) for path in source_paths]
    assert before == after
    new_json(args.output_new / 'inputs.after.json', after)
    new_json(args.output_new / 'result.json', {'status': 'passed', 'variants': outcomes, 'tools': tools,
      'output_selection': output_selection,
      'input_identity_unchanged': True, 'actual_records': records, 'MCU_or_device_qualification': False,
      'FD_tests': {'NETA': 27, 'public_helpers': 4, 'per_variant': 31, 'variants': 2}})
    print(json.dumps({'status': 'passed', 'four_compiled_variants': len(outcomes), 'FD_tests_per_variant': 31,
                      'actual_children': len(records), 'output': str(args.output_new)}, ensure_ascii=False), flush=True)
    return 0
  except BaseException:
    new_json(args.output_new / 'failure.json', {'status': 'failed', 'traceback': traceback.format_exc(),
      'output_selection': output_selection,
      'completed_child_receipts': [record['output_paths'][-1] for record in records],
      'current_sources': [identity(path) for path in source_paths], 'do_not_overwrite_output': True})
    raise


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ('tree', 'history-root', 'output-new', 'cc', 'nm', 'readelf'):
    parser.add_argument('--' + name, type=Path, required=True)
  parser.add_argument('--_variant-check', choices=VARIANTS, help=argparse.SUPPRESS)
  args = parser.parse_args(argv)
  for name in ('tree', 'history_root', 'output_new', 'cc', 'nm', 'readelf'):
    value = getattr(args, name)
    if not value.is_absolute():
      parser.error(name + ' must be absolute')
  return check_variant(args) if args._variant_check else driver(args)


if __name__ == '__main__':
  raise SystemExit(main())
