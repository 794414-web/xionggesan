"""Selection and state regressions; legacy AST extraction now follows model_state.py."""
import ast
import __future__
import io
import importlib.util
import contextlib
import inspect
import os
import pickle
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'selfdrive/modeld/modeld.py'
STATE_SOURCE = ROOT/'selfdrive/modeld/model_state.py'

def model_state_namespace(extra=None):
  tree = ast.parse(STATE_SOURCE.read_bytes())
  names = {'InputQueues', 'ModelState'}
  nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in names]
  ns = {'np': np, 'Path': Path, 'os': os}
  ns.update(extra or {})
  exec(compile(ast.Module(body=nodes, type_ignores=[]), str(STATE_SOURCE), 'exec', flags=__future__.annotations.compiler_flag), ns)
  return ns

class ModelSelectionTests(unittest.TestCase):
  @staticmethod
  def artifacts():
    spec=importlib.util.spec_from_file_location('model_selection_artifacts', ROOT/'selfdrive/modeld/model_artifacts.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

  def test_main_passes_selected_artifacts_to_real_model_constructor(self):
    tree = ast.parse(SOURCE.read_bytes())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    selected = next(node for node in main.body if isinstance(node, ast.Assign) and
                    any(isinstance(target, ast.Name) and target.id == 'model_paths' for target in node.targets))
    self.assertIsInstance(selected.value, ast.Call)
    self.assertEqual(ast.unparse(selected.value.func), 'get_model_paths')
    constructor = next(node for node in ast.walk(main) if isinstance(node, ast.Call) and
                       isinstance(node.func, ast.Name) and node.func.id == 'ModelState')
    self.assertEqual(ast.unparse(constructor.args[1]), 'model_paths')
    first_stream = min(node.lineno for node in ast.walk(main) if isinstance(node, ast.Call) and
                       isinstance(node.func, ast.Attribute) and node.func.attr == 'available_streams')
    self.assertLess(selected.lineno, constructor.lineno)
    self.assertLess(constructor.lineno, first_stream,
                    'selected artifact paths reach the real constructor before camera streams')

  def test_constructor_opens_one_complete_selected_model_set(self):
    artifact = self.artifacts()
    chosen = tuple(Path('selected')/name for name in artifact.MODEL_FILES)
    metadata_inputs = {'vision': {'img': (1, 12, 128, 256)},
                       'policy': {'desire_pulse': (1, 25, 8), 'features_buffer': (1, 25, 512),
                                  'traffic_convention': (1, 2)}}
    metadata_reads, runners = [], []
    def metadata_contract(path):
      metadata_reads.append(Path(path))
      is_vision = Path(path).name == artifact.MODEL_FILES[2]
      inputs = metadata_inputs['vision' if is_vision else 'policy']
      length = 4 if is_vision else 5
      return inputs, {'outputs': (1, length)}, {'outputs': slice(0, length)}
    runtime = NS(create_frame=lambda *args: object(), tensor_from_numpy=lambda value, **kwargs: value,
                 load_runner=lambda path: (runners.append(Path(path)) or Path(path).name),
                 close=lambda: None)
    extras = {'MODEL_FILES': artifact.MODEL_FILES,
              'bundle_preflight': lambda *args, **kwargs: NS(profile=NS(device='GPU'), reasons=()),
              'metadata_contract': metadata_contract, 'ModelArtifactError': artifact.ModelArtifactError,
              'ModelConstants': NS(MODEL_RUN_FREQ=20, MODEL_CONTEXT_FREQ=5, N_FRAMES=2, DESIRE_LEN=8),
              'Parser': lambda: object()}
    ns = model_state_namespace(extras)
    model = ns['ModelState'](object(), chosen, runtime=runtime)
    self.assertEqual(metadata_reads, [chosen[2], chosen[3]])
    self.assertEqual(runners, [chosen[0], chosen[1]])
    model.close()

  def test_context_queue_preserves_latest_downsampled_non_image_values(self):
    ns=model_state_namespace()
    q=ns['InputQueues'](5,20,2)
    q.update_dtypes_and_shapes({'features_buffer':np.dtype('float32')},{'features_buffer':(1,3,1)})
    q.reset()
    for value in range(12): q.enqueue({'features_buffer':np.array([[[value]]],dtype=np.float32)})
    np.testing.assert_array_equal(q.get('features_buffer')['features_buffer'],np.array([[[3],[7],[11]]],dtype=np.float32))

  def test_cached_queue_selection_matches_reference_for_image_and_pulse_inputs(self):
    ns=model_state_namespace()
    for env_fps in (5,20):
      q=ns['InputQueues'](5,env_fps,2)
      shapes={'img':(1,12,2),'desire_pulse':(1,3,2),'features_buffer':(1,3,2)}
      q.update_dtypes_and_shapes({k:np.dtype('float32') for k in shapes},shapes)
      q.reset()
      rng=np.random.default_rng(42)
      for k in shapes:q.q[k][:]=rng.standard_normal(q.q[k].shape)
      got=q.get(*shapes)
      for k in shapes:
        a=q.q[k]; shape=a.shape
        if env_fps==5:expected=a
        elif k=='img':
          channels=shape[1]//(env_fps//5+1)
          expected=np.concatenate([a[:,i:i+channels] for i in np.linspace(0,shape[1]-channels,2,dtype=int)],axis=1)
        elif k=='desire_pulse':expected=a.reshape((shape[0],shape[1]*5//env_fps,env_fps//5,-1)).max(axis=2)
        else:expected=a[:,np.arange(-1,-shape[1],-env_fps//5)[::-1]]
        np.testing.assert_array_equal(got[k],expected)

  def test_artifact_header_does_not_unpickle_or_accept_an_unknown_backend(self):
    path=ROOT/'selfdrive/modeld/model_artifacts.py'
    spec=importlib.util.spec_from_file_location('artifact_subject',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    for backend in ('GPU','QCOM','DSP','AMD'):
      fake=NS(open=lambda mode,b=backend:io.BytesIO(pickle.dumps([b])))
      self.assertEqual(module.compiled_device(fake),backend)
    fake=NS(open=lambda mode:io.BytesIO(pickle.dumps(['unrecognized'])))
    self.assertIsNone(module.compiled_device(fake))

  def test_same_backend_but_incompatible_metadata_falls_back(self):
    path=ROOT/'selfdrive/modeld/model_artifacts.py'
    spec=importlib.util.spec_from_file_location('artifact_metadata_subject',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    metadata={'input_shapes':{'desire_pulse':(1,25,8)},'output_shapes':{'outputs':(1,1000)},'output_slices':{'plan':slice(0,999)}}
    with tempfile.TemporaryDirectory() as tmp:
      reference=Path(tmp)/'reference';candidate=Path(tmp)/'candidate'
      for directory in (reference,candidate):
        directory.mkdir()
        for name in module.MODEL_FILES[:2]:(directory/name).write_bytes(pickle.dumps(['QCOM']))
        for name in module.MODEL_FILES[2:]:(directory/name).write_bytes(pickle.dumps(metadata))
      self.assertTrue(module.compatible_bundle(candidate,'QCOM',reference))
      incompatible=dict(metadata,input_shapes={'desire':(1,100,8)})
      (candidate/module.MODEL_FILES[3]).write_bytes(pickle.dumps(incompatible))
      self.assertFalse(module.compatible_bundle(candidate,'QCOM',reference))

  def test_metadata_reader_rejects_executable_globals(self):
    path=ROOT/'selfdrive/modeld/model_artifacts.py'
    spec=importlib.util.spec_from_file_location('artifact_restricted_subject',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
      p=Path(tmp)/'unsafe.pkl';p.write_bytes(pickle.dumps(eval))
      self.assertIsNone(module.metadata_contract(p))

class ActualSelectionAndProfileTests(unittest.TestCase):
  @staticmethod
  def artifacts():
    spec=importlib.util.spec_from_file_location('selection_profile_subject', ROOT/'selfdrive/modeld/model_artifacts.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

  @staticmethod
  def metadata():
    return {'input_shapes':{'desire_pulse':(1,25,8)},'output_shapes':{'outputs':(1,1000)},
            'output_slices':{'plan':slice(0,999)}}

  def make_bundle(self,directory,device='GPU'):
    m=self.artifacts(); directory.mkdir(parents=True,exist_ok=True)
    for name in m.MODEL_FILES[:2]:(directory/name).write_bytes(pickle.dumps([device]))
    for name in m.MODEL_FILES[2:]:(directory/name).write_bytes(pickle.dumps(self.metadata()))
    return m

  def test_frozen_artifact_api_normal_import_and_reference_free_structure(self):
    # This is a normal package import, not a module stub or subject-method shim.
    from openpilot.selfdrive.modeld import model_artifacts as module
    self.assertTrue(issubclass(module.ModelArtifactError, ValueError))
    self.assertEqual(module.BundlePreflight._fields, ('profile', 'reasons'))
    self.assertEqual(tuple(inspect.signature(module.compiled_device).parameters), ('path',))
    self.assertEqual(tuple(inspect.signature(module.metadata_contract).parameters), ('path',))
    self.assertEqual(tuple(inspect.signature(module.compatible_bundle).parameters),
                     ('directory', 'device', 'reference'))
    self.assertEqual(tuple(inspect.signature(module.describe_bundle).parameters),
                     ('directory', 'device', 'reference', 'profile_id'))
    self.assertEqual(tuple(inspect.signature(module.validate_profile).parameters),
                     ('directory', 'profile', 'reference'))
    self.assertEqual(tuple(inspect.signature(module.bundle_preflight).parameters),
                     ('directory', 'device', 'reference', 'profile_id'))
    with tempfile.TemporaryDirectory() as temp:
      directory = Path(temp)
      self.make_bundle(directory)
      result = module.bundle_preflight(directory, 'GPU', reference=None)
      self.assertIsInstance(result, module.BundlePreflight)
      self.assertIsNotNone(result.profile)
      self.assertEqual(result.reasons, ())
      for metadata in (
        dict(self.metadata(), input_shapes={'bad': (1, 0)}),
        dict(self.metadata(), input_shapes={'bad': (1, True)}),
        dict(self.metadata(), output_slices={'plan': slice(0, 1001)}),
        dict(self.metadata(), output_slices={'plan': slice(-1001, None)}),
        dict(self.metadata(), output_slices={'plan': slice(0, 999, 2)}),
        dict(self.metadata(), output_slices={'plan': slice(10, 5)}),
      ):
        path = directory / module.MODEL_FILES[2]
        path.write_bytes(pickle.dumps(metadata))
        self.assertIsNone(module.metadata_contract(path), repr(metadata))
        rejected = module.bundle_preflight(directory, 'GPU', reference=None)
        self.assertIsNone(rejected.profile)
        self.assertTrue(any('metadata_invalid' in reason for reason in rejected.reasons))

  def test_current_default_metadata_with_real_open_slices_remains_compatible(self):
    module = self.artifacts()
    vision = module.metadata_contract(ROOT / 'selfdrive/modeld/models/driving_vision_metadata.pkl')
    policy = module.metadata_contract(ROOT / 'selfdrive/modeld/models/driving_policy_metadata.pkl')
    self.assertIsNotNone(vision)
    self.assertIsNotNone(policy)
    self.assertEqual(vision[2]['pad'], slice(0, None))
    self.assertEqual(policy[2]['pad'], slice(-2, None))

  def selected(self,tmp,raw,*,tici=False,usb=False,mutate=False):
    tree=ast.parse(SOURCE.read_bytes())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_model_paths')
    if mutate:
      guard=next(n for n in ast.walk(function) if isinstance(n,ast.If) and
                 ast.unparse(n.test) == 'candidate.profile is None and candidate_base != default_base')
      guard.test=ast.Constant(False);ast.fix_missing_locations(function)
    m=self.artifacts()
    function.body=[node for node in function.body if not (
      isinstance(node,ast.ImportFrom) and node.module == 'openpilot.selfdrive.modeld.model_artifacts')]
    os_leaf=NS(environ={'USBGPU':'1'} if usb else {},
               path=NS(isfile=lambda path: tici if path == '/TICI' else Path(path).is_file()))
    ns={'np':np,'Path':Path,'os':os_leaf,'__file__':str(tmp/'modeld.py'),
        'MODEL_NAMES':['0-tr16','1-dtr','2-firehose','3-gwm','4-pp','5-ds','6-dsv2','7-wmi','8-cd210'],
        'bundle_preflight':m.bundle_preflight,'ModelArtifactError':m.ModelArtifactError}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(SOURCE),'exec'),ns)
    try:
      with contextlib.redirect_stdout(io.StringIO()):
        return ns['get_model_paths'](params=NS(get=lambda key:raw))
    except m.ModelArtifactError:
      return None

  def test_actual_selection_raw_id_matrix_and_fixed_four_file_order(self):
    with tempfile.TemporaryDirectory() as temp:
      tmp=Path(temp); m=self.make_bundle(tmp/'models'); self.make_bundle(tmp/'models/0-tr16')
      for raw in (b'0','0',' 0 ',0):
        with self.subTest(raw=raw):
          self.assertEqual(self.selected(tmp,raw),tuple(tmp/'models/0-tr16'/n for n in m.MODEL_FILES))
      for raw in (None,b'','',b'bad','n/a',-1,9,'9999999'):
        with self.subTest(raw=raw):
          self.assertEqual(self.selected(tmp,raw),tuple(tmp/'models'/n for n in m.MODEL_FILES))

  def test_actual_selection_incomplete_wrong_device_and_metadata_reject(self):
    with tempfile.TemporaryDirectory() as temp:
      tmp=Path(temp);m=self.make_bundle(tmp/'models'); candidate=tmp/'models/0-tr16'
      expected=tuple(tmp/'models'/n for n in m.MODEL_FILES)
      for missing in m.MODEL_FILES:
        self.make_bundle(candidate);(candidate/missing).unlink()
        self.assertEqual(self.selected(tmp,b'0'),expected)
      for device in ('QCOM','DSP','AMD','CPU'):
        self.make_bundle(candidate,device);self.assertEqual(self.selected(tmp,b'0'),expected)
      self.make_bundle(candidate)
      bad=dict(self.metadata(),input_shapes={'wrong':(1,25,8)})
      (candidate/m.MODEL_FILES[3]).write_bytes(pickle.dumps(bad))
      self.assertEqual(self.selected(tmp,b'0'),expected)

  def test_actual_device_priority_for_tici_and_usbgpu(self):
    with tempfile.TemporaryDirectory() as temp:
      tmp=Path(temp);m=self.make_bundle(tmp/'models'); candidate=tmp/'models/0-tr16'
      chosen=tuple(candidate/n for n in m.MODEL_FILES)
      for tici,usb,backend in ((False,False,'GPU'),(True,False,'QCOM'),(False,True,'AMD'),(True,True,'AMD')):
        self.make_bundle(candidate,backend)
        self.assertEqual(self.selected(tmp,'0',tici=tici,usb=usb),chosen)

  def test_disabled_production_guard_is_killed_by_actual_selection_oracle(self):
    with tempfile.TemporaryDirectory() as temp:
      tmp=Path(temp);m=self.make_bundle(tmp/'models');self.make_bundle(tmp/'models/0-tr16','DSP')
      expected=tuple(tmp/'models'/n for n in m.MODEL_FILES)
      self.assertEqual(self.selected(tmp,'0'),expected)
      self.assertNotEqual(self.selected(tmp,'0',mutate=True),expected,
                          'mutation must demonstrably change the selection/fallback outcome, not just compile')

  def test_bundle_description_is_immutable_and_identity_drift_is_rejected(self):
    with tempfile.TemporaryDirectory() as temp:
      directory=Path(temp);m=self.make_bundle(directory)
      profile=m.describe_bundle(directory,'GPU')
      self.assertEqual(tuple(x.filename for x in profile.artifacts),m.MODEL_FILES)
      self.assertTrue(m.validate_profile(directory,profile))
      with self.assertRaises(AttributeError):profile.device='DSP'
      (directory/m.MODEL_FILES[0]).write_bytes(pickle.dumps(['GPU','changed']))
      self.assertFalse(m.validate_profile(directory,profile))
      self.assertFalse(m.validate_profile(directory,profile._replace(artifacts=profile.artifacts[::-1])))
      self.assertFalse(m.validate_profile(directory,profile._replace(artifacts=profile.artifacts[:3])))
      self.assertFalse(m.validate_profile(directory,profile._replace(device='DSP')))
      self.assertFalse(m.validate_profile(directory,profile._replace(profile_id='')))

  def test_bundle_profile_refuses_malformed_sha_missing_reference_and_unsafe_metadata(self):
    with tempfile.TemporaryDirectory() as temp:
      directory=Path(temp);m=self.make_bundle(directory)
      profile=m.describe_bundle(directory,'GPU')
      first=profile.artifacts[0]
      for digest in ('a'*63,'G'*64,None):
        broken=profile._replace(artifacts=(first._replace(sha256=digest),)+profile.artifacts[1:])
        self.assertFalse(m.validate_profile(directory,broken))
      for device in ('arbitrary',None,[],True):
        self.assertIsNone(m.describe_bundle(directory,device))
        self.assertFalse(m.validate_profile(directory,profile._replace(device=device)))
      self.assertIsNone(m.describe_bundle(directory,'GPU',directory/'missing-reference'))
      (directory/m.MODEL_FILES[3]).write_bytes(pickle.dumps(eval))
      self.assertIsNone(m.describe_bundle(directory,'GPU',directory))
      self.assertFalse(m.validate_profile(directory,profile,directory))


if __name__=='__main__': unittest.main()
