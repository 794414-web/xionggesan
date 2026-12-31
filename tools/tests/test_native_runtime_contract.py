#!/usr/bin/env python3
"""Native/runtime contracts for an already-built exclusive I0 candidate.

This entry deliberately fails when generated/native/UI artifacts are absent. It
does not create fake modules, patch sys.modules, start manager, contact devices,
or execute SCons itself. Run through I5 capture with external isolation.
"""
from __future__ import annotations

import base64
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import uuid

ROOT = Path(__file__).resolve().parents[2]
PRIVATE_ROOT = Path(os.environ.get('NATIVE_CANDIDATE_ROOT', ROOT.parent))
SOURCE_ROOT = ROOT
OWNED_TMP = Path(os.environ.get('TMPDIR', '/tmp'))


def _sha(path):
  value = hashlib.sha256()
  with Path(path).open('rb') as stream:
    for block in iter(lambda: stream.read(1024*1024), b''):
      value.update(block)
  return value.hexdigest()


def _required_tool(name):
  path = shutil.which(name)
  if path is None:
    raise AssertionError('required private tool absent: '+name)
  return path  # preserve capnpc and clang++ invocation semantics


def _captured(argv, cwd=None, *, expected_exit=0, timeout=90*60):
  from tools.verification.capture import capture_command
  import tools.verification.capture as capture
  expected = os.environ.get('NATIVE_CAPTURE_SHA256')
  if not expected or _sha(capture.__file__) != expected:
    raise AssertionError('native harness needs independently reviewed shared capture SHA')
  output_root = Path(os.environ['NATIVE_CAPTURE_OUTPUT_ROOT']).resolve(strict=True)
  if not output_root.is_relative_to(PRIVATE_ROOT.resolve()/'output'):
    raise AssertionError('native child receipts need persistent private output ownership')
  # A regular env launcher preserves the venv/compiler invocation alias while
  # capture binds its resolved executable identity separately.
  bound = [Path(__file__),Path(argv[0]).resolve(strict=True)]
  for value in argv[1:]:
    path = Path(value)
    if not path.is_absolute():
      path = Path(cwd or ROOT)/path
    if path.is_file():
      bound.append(path.resolve(strict=True))
  for name in ('log','car','legacy','custom'):
    for path in (ROOT/'cereal'/(name+'.capnp'),ROOT/'cereal/gen/cpp'/(name+'.capnp.h'),
                 ROOT/'cereal/gen/cpp'/(name+'.capnp.c++')):
      if path.is_file():bound.append(path)
  result = capture_command(['/usr/bin/env','--',*argv], output_new=output_root/uuid.uuid4().hex, cwd=cwd or ROOT,
                             env=os.environ.copy(), inputs=tuple(dict.fromkeys(bound)), timeout=timeout,
                           expected_exit=expected_exit, parent_id=os.environ.get('VERIFICATION_EXECUTION_ID'),
                           network='deny', isolation='external',
                           external_isolation={'network':'inherited parent Linux unshare --net',
                                               'filesystem':'exact owned candidate inputs and parent owned scratch; no OS filesystem sandbox',
                                               'root':str(PRIVATE_ROOT)})
  print(json.dumps({'native_child_execution_id':result['execution_id'],'requested_argv':result['requested_argv'],
                    'actual_exit_code':result['actual_exit_code'],'expected_exit_code':result['expected_exit_code'],
                    'timeout':result['timeout'],'status':result['status'],'output_paths':result['output_paths']},ensure_ascii=False),flush=True)
  return result


def _command(argv, cwd=None):
  result = _captured(argv,cwd)
  if result['status'] != 'passed':
    raise AssertionError('native child did not pass; complete raw/receipt: '+str(result['output_paths']))
  return tuple(base64.b64decode(result['streams'][role]['base64']) for role in ('stdout','stderr'))


def _legacy_sources(directory):
  """Minimal independent wire fixture. Only the C++ namespace annotation is shared."""
  cereal = directory/'cereal'
  (cereal/'include').mkdir(parents=True)
  shutil.copyfile(ROOT/'cereal/include/c++.capnp', cereal/'include/c++.capnp')
  # Keep the old ordinal layout fixed. Enum slots occupy 16 bits. Unused
  # pointer arms share the union pointer, except valid @67 outside the union.
  hud_types = (['Bool', 'Float32', 'Bool', 'Bool', 'UInt16', 'UInt16'] + ['Bool']*4 +
               ['Int8', 'Int16'] + ['Float32']*3 + ['Int16']*2 + ['Float32']*9 +
               ['Int8']*14 + ['Float32']*2 + ['UInt16']*4 + ['UInt8', 'Bool', 'UInt64'])
  lines = ['@0xe2b43da5ec1aa327;', 'using Cxx = import "./include/c++.capnp";', '$Cxx.namespace("cereal");',
           'struct Empty {}', 'struct CarControl {', '  enabled @0 :Bool;', '  gas @1 :Float32;',
           '  brake @2 :Float32;', '  torque @3 :Float32;', '  cruiseControl @4 :Empty;',
           '  hudControl @5 :HUDControl;', '  struct HUDControl {']
  lines.extend(f'    slot{i} @{i} :{kind};' for i, kind in enumerate(hud_types))
  lines.extend(['  }', '}', 'struct Event {', '  logMonoTime @0 :UInt64;', '  valid @67 :Bool = true;', '  union {'])
  for i in range(1, 108):
    if i != 67:
      lines.append('    carControl @23 :CarControl;' if i == 23 else f'    reserved{i} @{i} :Empty;')
  lines.extend(['    customReserved1 @108 :Empty;', '  }', '}', ''])
  (cereal/'log.capnp').write_text('\n'.join(lines), encoding='utf-8')
  return cereal


class EnvironmentApiTests(unittest.TestCase):
  """Normal locked CPU imports and finite offline APIs before subject builds."""

  def test_locked_onnx_cpu_ort_and_cv2_execute(self):
    import importlib.metadata
    import cv2
    import numpy as np
    import onnx
    import onnxruntime as ort
    for name, version in (('numpy','2.1.3'),('onnx','1.17.0'),('onnxruntime','1.20.1'),('opencv-python-headless','4.11.0.86')):
      self.assertEqual(importlib.metadata.version(name), version)
    self.assertEqual(cv2.__version__, '4.11.0')
    model = onnx.helper.make_model(onnx.helper.make_graph(
      [onnx.helper.make_node('Identity',['x'],['y'])], 'i0-cpu-api',
      [onnx.helper.make_tensor_value_info('x',onnx.TensorProto.FLOAT,[1,2])],
      [onnx.helper.make_tensor_value_info('y',onnx.TensorProto.FLOAT,[1,2])]),
      opset_imports=[onnx.helper.make_opsetid('',17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    np.testing.assert_equal(session.run(None,{'x':np.asarray([[1,2]],dtype=np.float32)})[0], [[1,2]])
    with tempfile.TemporaryDirectory(dir=OWNED_TMP) as temporary:
      video = Path(temporary)/'api.avi'
      writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),5,(32,32))
      self.assertTrue(writer.isOpened())
      frame = np.zeros((32,32,3),dtype=np.uint8)
      frame[:,:,2] = 255
      writer.write(frame);writer.release()
      reader = cv2.VideoCapture(str(video))
      self.assertTrue(reader.isOpened())
      ok, decoded = reader.read();reader.release()
      self.assertTrue(ok)
      hsv = cv2.cvtColor(decoded, cv2.COLOR_BGR2HSV)
      self.assertGreater(int(cv2.inRange(hsv,np.array([0,100,100]),np.array([10,255,255])).sum()),0)
    self.assertEqual(session.get_providers(), ['CPUExecutionProvider'])


class SchemaWireTests(unittest.TestCase):
  """Current and independent reference C++ readers/writers in both directions."""

  @classmethod
  def setUpClass(cls):
    cls.work = Path(tempfile.mkdtemp(prefix='i0-schema-wire-', dir=OWNED_TMP))
    cls.legacy = _legacy_sources(cls.work/'legacy')
    cls.current_exe = cls.work/'schema-wire-current'
    cls.legacy_exe = cls.work/'schema-wire-legacy'
    capnpc = _required_tool('capnpc')
    (cls.legacy/'gen/cpp').mkdir(parents=True, exist_ok=False)
    _command([capnpc, '--src-prefix=.', 'log.capnp',
              '-o', 'c++:gen/cpp/'], cwd=cls.legacy)
    cxx = _required_tool('clang++')
    pkg_config = _required_tool('pkg-config')
    flags = shlex.split(_command([pkg_config, '--cflags', '--libs', 'capnp'])[0].decode('utf-8'))
    current_gen = SOURCE_ROOT/'cereal/gen/cpp'
    schema_sources = [current_gen/(name+'.capnp.c++') for name in ('log','car','legacy','custom')]
    if any(not path.is_file() for path in schema_sources):
      raise AssertionError('SCons did not create all four current Capnp C++ sources')
    common = [cxx, '-std=c++17', '-O0', '-fno-omit-frame-pointer']
    _command([*common, '-I', str(SOURCE_ROOT), str(SOURCE_ROOT/'tools/tests/native/schema_wire_current.cc'),
              *(str(path) for path in schema_sources), *flags, '-o', str(cls.current_exe)])
    legacy_gen = cls.legacy/'gen/cpp'
    old_sources = [legacy_gen/'log.capnp.c++']
    if not old_sources[0].is_file():
      raise AssertionError('reference schema did not generate Capnp C++ source')
    _command([*common, '-I', str(cls.work/'legacy'), str(SOURCE_ROOT/'tools/tests/native/schema_wire_legacy.cc'),
              *(str(path) for path in old_sources), *flags, '-o', str(cls.legacy_exe)])

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.work)

  def test_event108_and_all_23_hud_fields_read_both_ways(self):
    old_to_current = self.work/'old-to-current.bin'
    new_to_old = self.work/'new-to-old.bin'
    _command([str(self.legacy_exe), 'write-nav', str(old_to_current)])
    _command([str(self.current_exe), 'read-empty-nav', str(old_to_current)])
    _command([str(self.current_exe), 'write-nav', str(new_to_old)])
    _command([str(self.legacy_exe), 'read-nav', str(new_to_old)])
    relayed = self.work/'new-via-old-to-new.bin'
    _command([str(self.legacy_exe), 'relay-nav', str(new_to_old), str(relayed)])
    _command([str(self.current_exe), 'read-nav', str(relayed)])
    legacy_hud = self.work/'legacy-hud-to-current.bin'
    current_hud = self.work/'current-hud-to-legacy.bin'
    _command([str(self.legacy_exe), 'write-hud', str(legacy_hud)])
    _command([str(self.current_exe), 'read-hud', str(legacy_hud)])
    _command([str(self.current_exe), 'write-hud', str(current_hud)])
    _command([str(self.legacy_exe), 'read-hud', str(current_hud)])


class NativeParamsTests(unittest.TestCase):
  """Real C++ Params and whole manager/consumer boundaries."""
  SIX = {'DbcDebugEnabled':'INT','DbcDebugSignalFilter':'STRING',
         'TrafficLightFusionMode':'INT','TrafficLightVisionEnabled':'INT',
         'TrafficLightVisionFrequencyHz':'FLOAT','TrafficLightVisionModelPath':'STRING'}

  def setUp(self):
    from openpilot.common.params import Params
    self.temp = tempfile.TemporaryDirectory(prefix='i0-params-', dir=OWNED_TMP)
    self.root = Path(self.temp.name)
    self.params = Params(str(self.root/'native'))
    self.data = Path(self.params.get_param_path()).resolve(strict=True)

  def tearDown(self):
    del self.params
    self.temp.cleanup()

  def raw(self):
    return {p.name:p.read_bytes() for p in self.data.iterdir() if p.is_file()}

  def test_native_registry43_types_flags_defaults_and_unknown(self):
    from openpilot.common.params import ParamKeyType, UnknownKeyName
    from opendbc.feature_compat import PUBLIC_PARAM_KEYS
    names = {k.decode() if isinstance(k,bytes) else k for k in self.params.all_keys()}
    vocabulary = set(PUBLIC_PARAM_KEYS)
    self.assertEqual(len(vocabulary),44)
    self.assertEqual(vocabulary & names, vocabulary-{'Neta08EUseStockTemplate'})
    for key,kind in self.SIX.items():
      self.assertEqual(self.params.get_type(key),getattr(ParamKeyType,kind))
      self.assertIsNone(self.params.get_default_value(key))
      self.assertIsNone(self.params.get(key))
      self.assertFalse((self.data/key).exists())
    for key in ('Neta08EUseStockTemplate','I0DefinitelyNotARegisteredParam'):
      for operation in (self.params.check_key,self.params.get,self.params.get_type,lambda k:self.params.put(k,0)):
        with self.assertRaises(UnknownKeyName):operation(key)
    # Query the actual C++ table independently of the Python bindings.
    vocabulary_cpp = ','.join(json.dumps(name) for name in sorted(vocabulary))
    body = '#include "common/params.h"\n#include HEADER\n#include <iostream>\nint main(){for(const char* name:{'+vocabulary_cpp+'}){auto it=keys.find(name);if(it!=keys.end()){auto a=it->second;std::cout<<name<<"|"<<a.flags<<"|"<<int(a.type)<<"|"<<(a.default_value.has_value()?*a.default_value:"<null>")<<"\\n";}}}\n'
    cc=self.root/'registry.cc';cc.write_text(body)
    exe = self.root/'registry'
    _command([_required_tool('clang++'), '-std=c++17', '-I', str(ROOT), '-DHEADER="common/params_keys.h"', str(cc), '-o', str(exe)])
    text = _command([str(exe)])[0].decode()
    after = dict(line.split('|', 1) for line in text.splitlines())
    self.assertEqual(set(after), vocabulary-{'Neta08EUseStockTemplate'})
    for key, row in after.items():
      self.assertEqual(int(row.split('|')[1]), int(self.params.get_type(key)))
    for key,kind in self.SIX.items():
      self.assertEqual(after[key],'2|'+str(int(getattr(ParamKeyType,kind)))+'|<null>')
    self.assertEqual(self.params.get_default_value('NetaCruiseTargetKph'), 50)

  def manager_call(self):
    from openpilot.system.manager import manager
    calls = []
    native = self.params

    class ObservedParams:
      def __getattr__(self, name):
        return getattr(native, name)

      def clear_all(self, flag):
        calls.append(int(flag))
        return native.clear_all(flag)

    metadata=NS(release_channel=True,tested_channel=False,channel='isolated',openpilot=NS(
      version='t72-fixture',git_commit='fixture',git_commit_date='fixture',git_origin='fixture',
      git_normalized_origin='fixture',is_dirty=True))
    with ExitStack() as stack:
      for name,value in (('Params',ObservedParams),('save_bootlog',lambda:None),('get_build_metadata',lambda:metadata),
                         ('register',lambda **_: 't72-isolated')):
        stack.enter_context(patch.object(manager,name,value))
      stack.enter_context(patch.object(manager.HARDWARE,'get_serial',return_value='isolated'))
      stack.enter_context(patch.object(manager.HARDWARE,'get_device_type',return_value='pc'))
      stack.enter_context(patch.object(manager.Paths,'shm_path',return_value=str(self.root)))
      stack.enter_context(patch.object(manager.sentry,'init',return_value=None))
      stack.enter_context(patch.object(manager.cloudlog,'bind_global',return_value=None))
      for process in manager.managed_processes.values():stack.enter_context(patch.object(process,'prepare',return_value=None))
      stack.enter_context(patch.dict(os.environ,{},clear=False))
      manager.manager_init()
    return calls

  def test_manager_clears_transient_keys_sets_defaults_and_preserves_public_values_on_restart(self):
    from openpilot.common.params import ParamKeyFlag
    self.params.put('CameraDebugExpGain', 'temporary')
    self.params.put('DbcDebugSignalFilter', '  A,B  ')
    self.params.put('TrafficLightVisionEnabled', 0)
    expected = [int(getattr(ParamKeyFlag, name)) for name in (
      'CLEAR_ON_MANAGER_START', 'CLEAR_ON_ONROAD_TRANSITION', 'CLEAR_ON_OFFROAD_TRANSITION',
      'CLEAR_ON_IGNITION_ON', 'DEVELOPMENT_ONLY')]
    for _ in range(2):
      self.assertEqual(self.manager_call(), expected)
      self.assertFalse((self.data/'CameraDebugExpGain').exists())
      self.assertEqual((self.data/'DbcDebugSignalFilter').read_bytes(), b'  A,B  ')
      self.assertEqual((self.data/'TrafficLightVisionEnabled').read_bytes(), b'0')
      self.assertEqual((self.data/'NetaCruiseTargetKph').read_bytes(), b'50')
      self.assertFalse((self.data/'TrafficLightVisionModelPath').exists())

  def test_d68_04_raw_missing_empty_zero_valid_invalid_native_get_and_clear(self):
    from openpilot.common.params import ParamKeyFlag
    for key,kind in self.SIX.items():
      for label,raw in (('missing',None),('empty',b''),('zero',b'0'),('valid',b'3.0' if kind=='FLOAT' else b'2' if kind=='INT' else b'filter'),
                        ('invalid',b'not-a-number' if kind!='STRING' else b'\xff')):
        with self.subTest(key=key,state=label):
          path=self.data/key
          if path.exists():path.unlink()
          if raw is not None:path.write_bytes(raw)
          before=self.raw()
          value=self.params.get(key)
          expected=(None if raw in (None,b'') or label=='invalid' else float(raw) if kind=='FLOAT' else int(raw) if kind=='INT' else raw.decode())
          self.assertEqual(value,expected)
          self.assertEqual(self.raw(),before)
          for flag in (ParamKeyFlag.CLEAR_ON_MANAGER_START,ParamKeyFlag.CLEAR_ON_ONROAD_TRANSITION,
                       ParamKeyFlag.CLEAR_ON_OFFROAD_TRANSITION,ParamKeyFlag.CLEAR_ON_IGNITION_ON,ParamKeyFlag.DEVELOPMENT_ONLY):
            self.params.clear_all(flag)
            self.assertEqual(path.exists(),raw is not None)
            if raw is not None:self.assertEqual(path.read_bytes(),raw)
    invalid={key:(self.data/key).read_bytes() for key in self.SIX}
    self.manager_call()
    self.assertEqual({key:(self.data/key).read_bytes() for key in self.SIX},invalid)
    for key in self.SIX:(self.data/key).write_bytes(b'')
    self.manager_call()
    self.assertEqual({key:(self.data/key).read_bytes() for key in self.SIX},{key:b'' for key in self.SIX})
    # Actual manager default loop leaves all six missing; explicit ALL is unchanged.
    for key in self.SIX:
      path=self.data/key
      if path.exists():path.unlink()
    self.manager_call()
    self.assertTrue(all(not (self.data/key).exists() for key in self.SIX))
    for key in self.SIX:(self.data/key).write_bytes(b'0')
    self.params.clear_all(ParamKeyFlag.ALL)
    self.assertTrue(all(not (self.data/key).exists() for key in self.SIX))

  def test_d68_05_complete_CarState_native_typed_and_bytes_compat_independently(self):
    from cereal import car
    from opendbc.car.neta import carstate
    from opendbc.car.neta import values
    cp=car.CarParams.new_message();cp.carFingerprint=str(values.CAR.NETA_L_ARS513)
    bus_offset=self.root/'bus-offset';bus_offset.write_bytes(b'0')
    with patch.object(carstate,'Params',return_value=self.params),patch.object(values,'BUS_OFFSET_FILE',str(bus_offset)):
      subject=carstate.CarState(cp)
      for enabled in (0,1,2):
        self.params.put('DbcDebugEnabled',enabled);self.params.put('DbcDebugSignalFilter','  A,B  ')
        before=self.raw();subject._read_debug_params()
        self.assertEqual((subject.lookdbc,subject.lookdbctxt),(enabled,'A,B'));self.assertEqual(self.raw(),before)
      for raw,expected in ((b'', 'ADCS8_ACCState'),(None,'ADCS8_ACCState'),(b'\xff','ADCS8_ACCState'),(b'  ','') ,(b"b'A,B'",'A,B')):
        path=self.data/'DbcDebugSignalFilter'
        if path.exists():path.unlink()
        if raw is not None:path.write_bytes(raw)
        before=self.raw();subject._read_debug_params();self.assertEqual(subject.lookdbctxt,expected);self.assertEqual(self.raw(),before)
    # Compatibility leaves change representation only; subject is real constructed CarState.
    class BytesLeaf:
      def get(self,key):
        if key=='DbcDebugEnabled':raise ValueError('independent enable failure')
        return b'  b"A,B"  '
    with patch.object(carstate,'Params',BytesLeaf):subject._read_debug_params()
    self.assertEqual((subject.lookdbc,subject.lookdbctxt),(0,'A,B'))

  def test_d68_06_actual_traffic_helpers_and_CLI_public_presence_first(self):
    from openpilot.selfdrive.carrot import trafficlight_vision as vision,carrot_functions
    from tools import experience_params as cli
    with patch.dict(os.environ,{'OP_PARAM_DIR':str(self.data)}),patch.object(cli,'Params',return_value=self.params):
      for key in self.SIX:
        for raw in (b'',b'\xff'):
          (self.data/key).write_bytes(raw);before=self.raw()
          self.assertEqual(cli.file_get(key),'');self.assertEqual(self.raw(),before)
      consumers = {
        'TrafficLightFusionMode': (lambda:carrot_functions._param_file_int('TrafficLightFusionMode',1),1,b'2',2),
        'TrafficLightVisionEnabled': (lambda:vision.param_num('TrafficLightVisionEnabled',0),0,b'1',1),
        'TrafficLightVisionFrequencyHz': (lambda:vision.param_num('TrafficLightVisionFrequencyHz',3),3,b'3.0',3),
        'TrafficLightVisionModelPath': (lambda:vision.param_str('TrafficLightVisionModelPath',vision.MODEL_DEFAULT),
                                       vision.MODEL_DEFAULT,b'/owned/model.onnx','/owned/model.onnx'),
      }
      for key,(reader,default,valid,expected) in consumers.items():
        public=self.data/key
        public.unlink()
        before=self.raw();self.assertEqual(reader(),default);self.assertEqual(self.raw(),before)
        for raw in (b'',b'\xff'):
          public.write_bytes(raw);before=self.raw()
          self.assertEqual(reader(),default);self.assertEqual(self.raw(),before)
        public.write_bytes(valid);before=self.raw()
        self.assertEqual(reader(),expected);self.assertEqual(self.raw(),before)
      for key in ('TrafficLightFusionMode','TrafficLightVisionEnabled','TrafficLightVisionFrequencyHz'):(self.data/key).write_bytes(b'0')
      self.assertEqual(carrot_functions._param_file_int('TrafficLightFusionMode',1),0)
      self.assertEqual(vision.param_num('TrafficLightVisionEnabled',0),0)
      self.assertEqual(vision.param_num('TrafficLightVisionFrequencyHz',3),0)
      (self.data/'TrafficLightVisionModelPath').write_bytes(b'')
      self.assertEqual(vision.param_str('TrafficLightVisionModelPath',vision.MODEL_DEFAULT),vision.MODEL_DEFAULT)
      for key in self.SIX:
        valid = '3.0' if self.SIX[key]=='FLOAT' else '2' if self.SIX[key]=='INT' else 'custom-filter'
        for value in ('0','',valid):
          with patch.object(sys,'argv',['experience_params','--set',key,value]),redirect_stdout(io.StringIO()):self.assertEqual(cli.main(),0)
          self.assertEqual((self.data/key).read_bytes(),value.encode())
          self.assertEqual(cli.safe_get(self.params,key),value)
          self.assertEqual(self.params.get(key),None if value=='' else float(value) if self.SIX[key]=='FLOAT' else int(value) if self.SIX[key]=='INT' else value)
      with patch.object(sys,'argv',['experience_params','--list']),redirect_stdout(io.StringIO()) as stream:self.assertEqual(cli.main(),0)
      unregistered=stream.getvalue().split('未注册键（直读参数文件）：',1)[1]
      self.assertTrue(all(key not in unregistered for key in self.SIX))
      with patch.object(sys,'argv',['experience_params','--del','DbcDebugEnabled']),redirect_stdout(io.StringIO()):self.assertEqual(cli.main(),0)
      self.assertFalse((self.data/'DbcDebugEnabled').exists())



class NativeImportsTests(unittest.TestCase):
  """Normal production module imports after compatible native artifacts exist."""

  def test_actual_complete_native_consumers_import_from_candidate(self):
    modules = (
      'openpilot.common.params_pyx',
      'openpilot.common.transformations.transformations',
      'msgq.ipc_pyx',
      'msgq.visionipc.visionipc_pyx',
      'openpilot.selfdrive.modeld.models.commonmodel_pyx',
      'openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.c_generated_code.acados_ocp_solver_pyx',
      'openpilot.system.manager.process',
      'openpilot.system.manager.process_config',
      'openpilot.system.manager.manager',
      'openpilot.selfdrive.modeld.model_artifacts',
      'openpilot.selfdrive.modeld.model_state',
      'openpilot.selfdrive.modeld.modeld',
      'openpilot.selfdrive.controls.lib.longitudinal_planner',
      'openpilot.selfdrive.experience.perception.vision_state',
    )
    for name in modules:
      with self.subTest(module=name):
        module = importlib.import_module(name)
        origin = Path(module.__file__).resolve()
        self.assertTrue(origin.is_file(), str(origin))
        self.assertTrue(origin.is_relative_to(SOURCE_ROOT.resolve()), str(origin))
        if origin.suffix in ('.so', '.pyd'):
          from importlib.util import spec_from_file_location
          check_spec = spec_from_file_location('i0_preflight_for_native_import', SOURCE_ROOT/'tools/runtime_preflight.py')
          checker = importlib.util.module_from_spec(check_spec)
          check_spec.loader.exec_module(checker)
          identity = checker.elf_metadata(origin)
          self.assertEqual(identity['machine_name'], 'x86_64')
          self.assertEqual(identity['class'], 64)


def _ui_offscreen_fixture():
  """Real msgq endpoint ownership and real UI share one capture-assigned prefix.

  No messages are published. The native UI remains unchanged, including all of
  its readers/assertions. Its finite supervisor inherits the already-open I5
  raw streams, and the exact inner argv/exit and cleanup are recorded there.
  """
  import gc
  import re
  import stat
  prefix = os.environ.get('OPENPILOT_PREFIX', '')
  if not re.fullmatch(r'verify_[0-9a-f]{12}', prefix):
    raise AssertionError('UI fixture needs its own capture-assigned prefix')
  if any(name in os.environ for name in ('ZMQ', 'CEREAL_FAKE', 'SIMULATION')):
    raise AssertionError('UI smoke requires normal native msgq without fake events')
  shm = Path('/dev/shm')/prefix
  if shm.parent.is_symlink() or os.path.lexists(shm):
    raise AssertionError('UI fixture refuses existing/aliased shared-memory owner')
  source = SOURCE_ROOT/'selfdrive/ui/ui.cc'
  text = source.read_text(encoding='utf-8')
  head, tail = text.index('sm = std::make_unique<SubMaster>'), text.index('prime_state = new PrimeState')
  topics = list(dict.fromkeys(re.findall(r'"([A-Za-z0-9]+)"', text[head:tail])))
  from openpilot.common.params import Params
  gps = 'gpsLocationExternal' if Params().get_bool('UbloxAvailable') else 'gpsLocation'
  topics.insert(topics.index('liveDelay'), gps)
  from cereal.services import SERVICE_LIST
  if not topics or any(topic not in SERVICE_LIST for topic in topics):
    raise AssertionError('UI subscriptions must be real current service names')
  shm.mkdir(mode=0o700)
  owner = shm.lstat()
  pm = None
  proc = None
  created = []
  code = None
  argv = ['/usr/bin/timeout','--signal=TERM','--kill-after=5','2',str(SOURCE_ROOT/'selfdrive/ui/ui')]
  try:
    import cereal.messaging as messaging
    pm = messaging.PubMaster(topics)
    print(json.dumps({'UI_fixture':'normal_native_msgq_endpoints_only','source':str(source),'source_sha256':_sha(source),
                      'topics':topics,'messages_published':0,'OPENPILOT_PREFIX':prefix,
                      'UI_supervisor_argv':argv,'native_msgq_module':messaging.PubSocket.__module__}),flush=True)
    # Inherit this capture's already-open raw handles; a second capture would
    # assign a different prefix and detach UI from the fixture endpoints.
    proc = subprocess.Popen(argv, cwd=SOURCE_ROOT, env=os.environ.copy())
    try:
      code = proc.wait(timeout=12)
    finally:
      if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5)
  finally:
    if pm is not None:
      pm.sock.clear()
      del pm
    gc.collect()
    current = shm.lstat()
    if (current.st_dev,current.st_ino) != (owner.st_dev,owner.st_ino) or not stat.S_ISDIR(current.st_mode):
      raise AssertionError('UI shared-memory owner changed')
    # Only regular queue files in this exclusive prefix are owned by this run.
    # UI may create its real userFlag/uiDebug outputs; never follow any alias.
    for entry in shm.iterdir():
      info = entry.lstat()
      if not stat.S_ISREG(info.st_mode):
        raise AssertionError('unexpected shared-memory object; preserve instead of delete: '+str(entry))
      created.append({'name':entry.name,'bytes':info.st_size})
    for entry in shm.iterdir():
      entry.unlink()
    shm.rmdir()
    print(json.dumps({'UI_supervisor_exit':code,'UI_process_reaped':proc is None or proc.poll() is not None,
                      'UI_fixture_removed':not os.path.lexists(shm),'queue_files':created,'messages_published':0}),flush=True)
  return code


class UiOffscreenTests(unittest.TestCase):
  """Launch the real candidate UI offscreen and observe its event loop."""

  def test_real_ui_starts_offscreen_and_reaches_event_loop(self):
    executable = SOURCE_ROOT/'selfdrive/ui/ui'
    self.assertTrue(executable.is_file(), 'actual SCons UI output missing')
    self.assertTrue(os.access(executable, os.X_OK), 'UI output is not executable')
    from importlib.util import spec_from_file_location
    check_spec = spec_from_file_location('i0_preflight_for_ui', SOURCE_ROOT/'tools/runtime_preflight.py')
    checker = importlib.util.module_from_spec(check_spec)
    check_spec.loader.exec_module(checker)
    elf = checker.elf_metadata(executable)
    self.assertEqual(elf['machine_name'], 'x86_64')
    self.assertTrue(elf['needed'], 'dynamic dependencies must be recorded')
    assets = SOURCE_ROOT/'selfdrive/assets/assets.qrc'
    translations = SOURCE_ROOT/'selfdrive/assets/translations_assets.qrc'
    issues = []
    checker.resource_references(SOURCE_ROOT, [str(assets.relative_to(SOURCE_ROOT)), str(translations.relative_to(SOURCE_ROOT))],
                                'selfdrive/ui/translations/languages.json', issues)
    self.assertFalse(issues, issues)
    # The captured Python fixture creates the same-prefix real msgq endpoints
    # before Popen of the unchanged UI. No synthetic model/vehicle data is sent.
    result = _captured([sys.executable,'-B','-m','tools.tests.test_native_runtime_contract', '--ui-offscreen-fixture',str(executable)],
                       expected_exit=124,timeout=15)
    self.assertEqual(result['status'],'passed',result['output_paths'])
    stdout = base64.b64decode(result['streams']['stdout']['base64'])
    stderr_text = base64.b64decode(result['streams']['stderr']['base64']).decode('utf-8','replace')
    self.assertNotIn('Failed to load translation file', stderr_text)
    self.assertNotIn('could not connect to display',stderr_text)
    self.assertNotIn('Could not load the Qt platform plugin',stderr_text)
    self.assertNotIn('Assertion', stderr_text)
    self.assertNotIn('dumped core', stderr_text)
    self.assertNotIn('failed to connect SubSocket', stderr_text)
    fixture = [json.loads(line) for line in stdout.decode('utf-8','replace').splitlines() if line.startswith('{')]
    cleanup = next(row for row in fixture if 'UI_supervisor_exit' in row)
    self.assertEqual(cleanup['UI_supervisor_exit'],124)
    self.assertTrue(cleanup['UI_process_reaped'])
    self.assertTrue(cleanup['UI_fixture_removed'])
    self.assertEqual(cleanup['messages_published'],0)
    print(json.dumps({'UI_offscreen_bounded_seconds':2,'supervisor_exit':124,'stdout_bytes':len(stdout),
                      'stderr_bytes':len(stderr_text.encode()),'scope':'process stayed alive through finite offscreen smoke; no device/map authentication claim'}),flush=True)


if __name__ == '__main__':
  if len(sys.argv)>1 and sys.argv[1]=='--ui-offscreen-fixture':
    raise SystemExit(_ui_offscreen_fixture())
  unittest.main()
