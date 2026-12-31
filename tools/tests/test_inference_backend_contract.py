"""Real numerical and lifecycle contracts; no device/network/native QNN execution.

The bundled test interpreter need not carry ORT: the numerical case runs in an
explicit installed ORT interpreter when necessary and must return real outputs.
Unavailable numerical runtime is a failure, never a printed PASS or skipped test.
"""
import __future__
import ast
import copy
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STATE_SOURCE = ROOT/'selfdrive/modeld/model_state.py'
WORKSPACE = ROOT.parents[1]
from openpilot.selfdrive.experience import compute
from openpilot.selfdrive.experience.compute.contracts import file_sha256


def fixture_spec(directory, backend='CPU', two=False):
  path = Path(directory)/'arithmetic.contract'
  path.write_bytes(b'public-contract-arithmetic-v1')
  tensor = compute.TensorSpec('x', (1, 4), 'float32')
  graph = compute.GraphSpec('vision', path, file_sha256(path), (tensor,), (compute.TensorSpec('y', (1, 4), 'float32'),))
  graphs = (graph, compute.GraphSpec('policy', path, graph.sha256, graph.inputs, graph.outputs)) if two else (graph,)
  return compute.BackendSpec(backend, graphs)


class ArithmeticDriver:
  """Actual NumPy arithmetic for IO isolation tests, not DSP parity evidence."""
  def __init__(self, spec):
    self.close_count = 0
    self.calls = []
    self.outputs = {'y': np.empty((1,4), np.float32)}
  def execute(self, name, inputs):
    self.calls.append(name)
    np.add(inputs['x'] * np.float32(2), np.float32(1), out=self.outputs['y'])
    return self.outputs
  def close(self):
    self.close_count += 1


class SessionContractTests(unittest.TestCase):
  def test_real_array_arithmetic_context_reuse_and_owned_results(self):
    with tempfile.TemporaryDirectory() as tmp:
      spec=fixture_spec(tmp, two=True)
      made=[]
      def factory(s):
        made.append(ArithmeticDriver(s)); return made[-1]
      session=compute.InferenceSession(factory).open(spec)
      x=np.array([[-2,0,1,3]],np.float32)
      first=session.run({'x':x}, 'frame-1', graph='vision')
      second=session.run({'x':x+3}, 'frame-2', graph='policy')
      np.testing.assert_array_equal(first.outputs['y'],np.array([[-3,1,3,7]],np.float32))
      np.testing.assert_array_equal(second.outputs['y'],np.array([[3,7,9,13]],np.float32))
      self.assertFalse(first.outputs['y'].flags.writeable)
      self.assertEqual(first.stamp, 'frame-1')
      self.assertEqual(session.context_count,2)
      self.assertEqual(len(made),1)
      self.assertEqual(session.run_count,2)
      for result in (first,second):
        self.assertGreater(result.load_ns,0)
        self.assertGreaterEqual(result.total_ns,result.execute_ns+result.input_copy_ns+result.output_copy_ns)
      session.close(); session.close()
      self.assertEqual(made[0].close_count,1)
      self.assertEqual(session.context_count,0)
      with self.assertRaises(compute.BackendError): session.open(spec)
      with self.assertRaises(compute.BackendError): session.run({'x':x},None,graph='vision')

  def test_input_mismatch_finite_and_layout_fail_before_execute_and_latch(self):
    bad=[{}, {'other':np.zeros((1,4),np.float32)}, {'x':np.zeros((1,4),np.float16)},
         {'x':np.zeros((4,),np.float32)}, {'x':np.zeros((1,8),np.float32)[:,::2]},
         {'x':np.array([[0,np.nan,0,0]],np.float32)}, {'x':np.array([[0,np.inf,0,0]],np.float32)}]
    with tempfile.TemporaryDirectory() as tmp:
      for feed in bad:
        driver=ArithmeticDriver(None)
        session=compute.InferenceSession(lambda _:driver).open(fixture_spec(tmp))
        with self.assertRaises(compute.BackendError):session.run(feed,None)
        self.assertEqual(driver.calls,[])
        self.assertEqual(driver.close_count,1)
        with self.assertRaises(compute.BackendError):session.run({'x':np.ones((1,4),np.float32)},None)

  def test_nonfinite_wrong_names_and_dtype_output_never_become_results(self):
    outputs=[{'y':np.full((1,4),np.nan,np.float32)}, {'y':np.zeros((1,4),np.float16)},
             {'y':np.zeros((4,),np.float32)}, {'wrong':np.zeros((1,4),np.float32)}]
    with tempfile.TemporaryDirectory() as tmp:
      for output in outputs:
        driver=ArithmeticDriver(None)
        driver.execute=lambda *args, output=output:output
        session=compute.InferenceSession(lambda _:driver).open(fixture_spec(tmp))
        with self.assertRaises(compute.BackendError):session.run({'x':np.zeros((1,4),np.float32)},None)
        self.assertEqual(session.run_count,0)
        self.assertEqual(driver.close_count,1)

  def test_open_sha_failure_and_dsp_unavailability_never_create_fake_results(self):
    with tempfile.TemporaryDirectory() as tmp:
      spec=fixture_spec(tmp)
      spec.graphs[0].artifact.write_bytes(b'wrong bytes')
      made=[]
      session=compute.InferenceSession(lambda s:made.append(s))
      with self.assertRaises(compute.BackendError):session.open(spec)
      self.assertEqual(made,[])
      with self.assertRaises(compute.BackendError):session.open(spec)
      dsp=compute.InferenceSession()
      with self.assertRaises(compute.BackendError):dsp.open(fixture_spec(tmp,'DSP'))
      self.assertIn('explicit reviewed driver',dsp.failure)

  def test_input_snapshot_rejects_driver_mutation_and_preserves_fallback_frame(self):
    with tempfile.TemporaryDirectory() as tmp:
      driver=ArithmeticDriver(None)
      def mutate(name, feed):
        feed['x'][:]=99
        return {'y':feed['x']}
      driver.execute=mutate
      session=compute.InferenceSession(lambda _:driver).open(fixture_spec(tmp))
      x=np.arange(4,dtype=np.float32).reshape(1,4)
      before=x.copy()
      with self.assertRaises(compute.BackendError):session.run({'x':x},None)
      np.testing.assert_array_equal(x,before)


class TransactionTests(unittest.TestCase):
  @staticmethod
  def validate(result,state):
    if not np.isfinite(result).all() or not np.isfinite(state['history']).all():raise ValueError('nonfinite')

  def test_policy_failure_replays_both_gpu_graphs_same_frame_and_state_then_latches(self):
    events=[]; commits=[]; closed=[]
    state={'history':np.array([1.],np.float32),'desire':np.array([0.],np.float32)}
    frame=np.array([5.],np.float32)
    def candidate(frame,s):
      events.append(('DSP-vision',float(s['history'][0])))
      s['history'][:]=99
      events.append(('DSP-policy',float(frame[0])))
      raise RuntimeError('policy NaN')
    def gpu(frame,s):
      events.append(('GPU-vision',float(s['history'][0])))
      result=(frame+s['history'])*2
      events.append(('GPU-policy',float(frame[0])))
      s['history'][:]=frame
      return result,s
    bundle=compute.TransactionalBundle(gpu,copy.deepcopy,self.validate,candidate,candidate_close=lambda:closed.append(True))
    out=bundle.run(frame,state,lambda new,result:commits.append(copy.deepcopy(new)))
    np.testing.assert_array_equal(out,np.array([12.],np.float32))
    np.testing.assert_array_equal(state['history'],np.array([1.],np.float32))
    self.assertEqual(events,[('DSP-vision',1.),('DSP-policy',5.),('GPU-vision',1.),('GPU-policy',5.)])
    self.assertEqual(len(commits),1);self.assertEqual(closed,[True]);self.assertEqual(bundle.commit_count,1)
    bundle.run(frame,state,lambda *args:None)
    self.assertEqual(sum(key.startswith('DSP') for key,_ in events),2)
    self.assertEqual(bundle.last_backend,'GPU');self.assertIn('policy NaN',bundle.failure)
    bundle.close();bundle.close();self.assertEqual(closed,[True])

  def test_both_backends_fail_commit_nothing_and_propagate(self):
    commits=[]
    def fail(frame,state):
      state['history'][:]=100
      raise ValueError('failed')
    bundle=compute.TransactionalBundle(fail,copy.deepcopy,self.validate,fail)
    state={'history':np.zeros(1,np.float32)}
    with self.assertRaises(compute.BackendError):bundle.run(None,state,lambda *args:commits.append(args))
    self.assertEqual(commits,[]);self.assertEqual(bundle.commit_count,0)
    np.testing.assert_array_equal(state['history'],[0])

  def test_commit_exception_is_never_replayed(self):
    calls=[]
    def valid(f,s):calls.append(1);return np.ones(1),s
    def commit(*args):raise RuntimeError('external commit')
    bundle=compute.TransactionalBundle(valid,copy.deepcopy,self.validate,valid)
    with self.assertRaisesRegex(RuntimeError,'external commit'):bundle.run(None,{'history':np.zeros(1)},commit)
    self.assertEqual(calls,[1]);self.assertEqual(bundle.commit_count,0)

  def test_default_and_qualification_gate_include_sequence_io_and_cost(self):
    from dataclasses import replace
    artifacts=('a'*64,'b'*64)
    qualified=compute.BackendQualification('DSP',artifacts,'c'*64,True,True,True,True,True,100,90,110,100)
    self.assertEqual(compute.select_backend(),'GPU')
    self.assertEqual(compute.select_backend('DSP'),'GPU')
    self.assertEqual(compute.select_backend('DSP',qualified,artifacts),'DSP')
    for change in ({'numeric_passed':False},{'finite_passed':False},{'sequence_passed':False},
                   {'same_host':False},{'total_cost_includes_io':False},{'input_identity':''},
                   {'candidate_median_ns':96},{'candidate_p95_ns':111},{'candidate_median_ns':float('nan')}):
      self.assertEqual(compute.select_backend('DSP',replace(qualified,**change),artifacts),'GPU')
    self.assertEqual(compute.select_backend('DSP',qualified,('d'*64,)),'GPU')


def slice_child_checks():
  """Run with an interpreter that has real onnx+onnxruntime installed."""
  import onnx
  import onnxruntime as ort
  from onnx import helper, numpy_helper, TensorProto
  from openpilot.selfdrive.experience.compute import onnx_compat as compat
  def make_model(indices, shape=(1,25,4), dynamic=False, name='candidate'):
    input_shape=['batch','history',4] if dynamic else list(shape)
    input_info=helper.make_tensor_value_info('features',TensorProto.FLOAT16,input_shape)
    trans_shape=['batch',1,4] if dynamic else [25,1,4]
    output_info=helper.make_tensor_value_info('out',TensorProto.FLOAT16,[len(indices),1,4] if not dynamic else ['n',1,4])
    graph=helper.make_graph([helper.make_node('Transpose',['features'],['transposed'],perm=[1,0,2],name='transpose'),
                             helper.make_node('GatherND',['transposed','indices'],['out'],batch_dims=0,name='node_GatherND_7')],
                            name,[input_info],[output_info],[numpy_helper.from_array(np.asarray(indices,np.int64),'indices')])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)]);model.ir_version=8
    return model
  with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    valid=make_model([[-9],[-8],[-7],[-6],[-5],[-4],[-3],[-2],[-1]])
    candidate,ledger=compat.contiguous_gather_to_slice(valid)
    assert ledger[0]['normalized_indices']==list(range(16,25))
    src=root/'valid.onnx';dst=root/'valid_slice.onnx';onnx.save(valid,src);onnx.save(candidate,dst)
    source_session=ort.InferenceSession(str(src),providers=['CPUExecutionProvider'])
    candidate_session=ort.InferenceSession(str(dst),providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(42);feed={'features':rng.standard_normal((1,25,4)).astype(np.float16)}
    np.testing.assert_array_equal(source_session.run(None,feed)[0],candidate_session.run(None,feed)[0])
    np.testing.assert_array_equal(feed['features'][0,16:25],source_session.run(None,feed)[0][:,0])
    assert all(node.op_type!='GatherND' for node in candidate.graph.node)
    assert any(node.op_type=='Slice' for node in candidate.graph.node)
    assert valid.graph.node[1].op_type=='GatherND'
    assert [node.op_type for node in candidate.graph.node]==['Transpose','Slice']
    # Non-contiguous indices are left untouched, so a caller can reject/handle
    # them through the normal backend compatibility gate.
    noncontiguous=make_model([[-9],[-7],[-8]])
    untouched,ledger_none=compat.contiguous_gather_to_slice(noncontiguous)
    assert ledger_none==() and untouched.graph.node[1].op_type=='GatherND'
    # Out-of-range indices are an invalid model, never normalized silently.
    with np.testing.assert_raises(ValueError):compat.contiguous_gather_to_slice(make_model([[-26],[-1]]))
    # Dynamic axis-zero dimension is not provably bounded and stays unchanged.
    dynamic=make_model([[-9],[-8]],dynamic=True)
    dynamic_candidate,dynamic_ledger=compat.contiguous_gather_to_slice(dynamic)
    assert dynamic_ledger==() and dynamic_candidate.graph.node[1].op_type=='GatherND'
    # A non-axis-zero index vector is not a contiguous axis-zero selection.
    rank2=helper.make_tensor_value_info('features',TensorProto.FLOAT16,[1,25,4])
    rank2out=helper.make_tensor_value_info('out',TensorProto.FLOAT16,[1,25,4])
    rank2graph=helper.make_graph([helper.make_node('GatherND',['features','indices'],['out'],batch_dims=0,name='node_GatherND_7')],
                                 'rank2',[rank2],[rank2out],[numpy_helper.from_array(np.asarray([[0,0],[1,1]],np.int64),'indices')])
    rank2model=helper.make_model(rank2graph,opset_imports=[helper.make_opsetid('',13)]);rank2model.ir_version=8
    rank2_candidate,rank2_ledger=compat.contiguous_gather_to_slice(rank2model)
    assert rank2_ledger==() and rank2_candidate.graph.node[0].op_type=='GatherND'
  print(json.dumps({'slice_child':'passed','valid_cases':1,'boundary_cases':4,'provider':'CPUExecutionProvider'}))


def real_model_namespace():
  source=STATE_SOURCE
  tree=ast.parse(source.read_bytes())
  nodes=[node for node in tree.body if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and node.name in ('InputQueues','ModelState')]
  ns={'np':np,'Path':Path,'SEND_RAW_PRED':True,'TransactionalBundle':compute.TransactionalBundle,
      'ModelConstants':NS(MODEL_RUN_FREQ=20,MODEL_CONTEXT_FREQ=5,N_FRAMES=2,DESIRE_LEN=8)}
  exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec',flags=__future__.annotations.compiler_flag),ns)
  return ns


class ModelTransactionTests(unittest.TestCase):
  def make_model(self):
    ns=real_model_namespace();model=ns['ModelState'].__new__(ns['ModelState'])
    model.prev_desire=np.zeros(8,np.float32)
    model.numpy_inputs={'features_buffer':np.zeros((1,3,2),np.float32),'desire_pulse':np.zeros((1,3,8),np.float32),'traffic_convention':np.zeros((1,2),np.float32)}
    for name in ('full_input_queues','_staging_queues'):
      q=ns['InputQueues'](5,20,2)
      for key in ('features_buffer','desire_pulse'):q.update_dtypes_and_shapes({key:np.dtype('float32')},{key:model.numpy_inputs[key].shape})
      q.reset();setattr(model,name,q)
    model._staged_policy_inputs={k:v.copy() for k,v in model.numpy_inputs.items()}
    model.policy_inputs=model._staged_policy_inputs
    model.frames={}
    model.vision_inputs={'img':np.array([1.],np.float32)}
    model.vision_output=np.zeros(2,np.float32);model.policy_output=np.zeros(4,np.float32)
    model.vision_output_slices={'hidden_state':slice(0,2)}
    model.policy_output_slices={'plan':slice(0,4)}
    model.parser=NS(parse_vision_outputs=lambda v:v,parse_policy_outputs=lambda v:v)
    model._bundle=None;model._candidate_runner=None;model._backend_attempted=False;model._closed=False
    class TensorResult:
      def __init__(self,a):self.a=a;self.uop=NS(base=NS(buffer=NS(numpy=lambda:self.a)))
      def contiguous(self):return self
      def realize(self):return self
    calls=[]
    def vision(**inputs):calls.append('GPU-vision');return TensorResult(np.array([2.,3.],np.float32))
    def policy(**inputs):calls.append('GPU-policy');return TensorResult(np.repeat(inputs['features_buffer'][0,-1],2).astype(np.float32))
    model.vision_run=vision;model.policy_run=policy
    class Runtime:
      def run_graph(self,runner,inputs):return runner(**inputs).contiguous().realize().uop.base.buffer.numpy()
      def close(self):pass
    model._runtime=Runtime()
    return model,calls,ns

  def test_real_model_methods_do_not_commit_dsp_vision_on_policy_failure(self):
    model,calls,ns=self.make_model()
    class Candidate:
      closed=0
      def run_graph(self,name,inputs):
        calls.append('DSP-'+name)
        if name=='policy':raise RuntimeError('nonfinite policy')
        return np.array([20.,30.],np.float32)
      def close(self):self.closed+=1
    candidate=Candidate();model._candidate_runner=candidate
    # Run actual ModelState methods with native dependencies excluded. This is
    # lifecycle wiring evidence, separate from real ORT numerical tests below.
    desire=np.zeros(8,np.float32);desire[3]=1
    inputs={'desire_pulse':desire,'traffic_convention':np.array([1.,0.],np.float32)}
    result=model._run_transaction(inputs)
    model._run_transaction(inputs)
    model.close();model.close()
    self.assertEqual(calls,['DSP-vision','DSP-policy','GPU-vision','GPU-policy','GPU-vision','GPU-policy'])
    self.assertEqual(candidate.closed,1)
    np.testing.assert_array_equal(result['hidden_state'],[[2.,3.]])
    np.testing.assert_array_equal(model.full_input_queues.q['features_buffer'][0,-1],[2.,3.])
    np.testing.assert_array_equal(model.prev_desire,desire)
    self.assertEqual(model._bundle.commit_count,2)
    self.assertEqual(inputs['desire_pulse'][3],1)

  def test_prepare_only_preserves_desire_history_and_caller_inputs(self):
    model,_,ns=self.make_model()
    class Frame:
      def prepare(self,*args):return NS(mem_address=1)
    model.frames={'img':Frame()};model.vision_input_names=['img'];model.vision_input_shapes={'img':(1,)}
    class Runtime:
      def prepare_inputs(self,frames,bufs,transforms,shapes):return {'img':np.zeros((1,),np.uint8)}
      def close(self):pass
    model._runtime=Runtime()
    ns.update(TICI=True,USBGPU=False)
    old=model._snapshot_state();desired=np.ones(8,np.float32)
    result=model.run({'img':object()},{'img':np.eye(3)}, {'desire_pulse':desired,'traffic_convention':np.array([1,0],np.float32)},True)
    self.assertIsNone(result)
    np.testing.assert_array_equal(desired,np.ones(8,np.float32))
    np.testing.assert_array_equal(model.prev_desire,old['desire'])
    for k,v in old['queues'].items():np.testing.assert_array_equal(model.full_input_queues.q[k],v)

  def test_bad_desire_and_real_main_traffic_dtype_contract(self):
    model,_,_=self.make_model()
    desired=np.zeros(8,np.float32);desired[0]=np.nan
    with self.assertRaisesRegex(ValueError,'nonfinite desire'):
      model._execute_bundle((model.vision_inputs,{'desire_pulse':desired,'traffic_convention':np.array([1,0],np.float32)}),model._snapshot_state())
    tree=ast.parse((ROOT/'selfdrive/modeld/modeld.py').read_bytes())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    assignments=[n for n in ast.walk(main) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='traffic_convention' for t in n.targets)]
    self.assertEqual(len(assignments),1)
    dtype=next(k.value for k in assignments[0].value.keywords if k.arg=='dtype')
    self.assertEqual(ast.unparse(dtype),'np.float32')

  def test_actual_model_policy_failure_keeps_entire_committed_state(self):
    model,_,_=self.make_model()
    before=model._snapshot_state();old_vision=model.vision_output.copy()
    model.policy_run=lambda **kw:(_ for _ in ()).throw(RuntimeError('GPU failed'))
    with self.assertRaises(RuntimeError):model._execute_bundle((model.vision_inputs,{'desire_pulse':np.ones(8,np.float32),'traffic_convention':np.array([1,0],np.float32)}),model._clone_state(before))
    np.testing.assert_array_equal(model.prev_desire,before['desire'])
    np.testing.assert_array_equal(model.vision_output,old_vision)
    for key,value in before['queues'].items():np.testing.assert_array_equal(model.full_input_queues.q[key],value)


class NativeAdapterTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    from openpilot.selfdrive.modeld import model_artifacts
    from openpilot.selfdrive.modeld.runners import qnn_runner
    cls.artifacts = model_artifacts
    cls.qnn = qnn_runner

  def test_injected_runtime_reuse_close_and_partial_output_capture_is_not_numerical_dsp_pass(self):
    events=[]
    class Runtime:
      def load(self,graph):events.append('load-'+graph.name);return graph.name
      def execute(self,handle,graph,inputs,outputs):
        events.append('execute-'+handle)
        outputs['y'][:]=inputs['x']*2+1
        if handle=='policy':outputs['y'][0,2]=np.nan;raise RuntimeError('native finite rejection')
        return 100
      def free_graph(self,handle):events.append('free-'+handle)
      def close(self):events.append('close-runtime')
    with tempfile.TemporaryDirectory() as tmp:
      spec=fixture_spec(tmp,'DSP',two=True)
      driver=self.qnn.QnnDriver(spec,runtime_factory=Runtime)
      feed={'x':np.arange(4,dtype=np.float32).reshape(1,4)}
      output=driver.execute('vision',feed)
      self.assertEqual(driver.last_native_ns,100)
      np.testing.assert_array_equal(output['y'],feed['x']*2+1)
      with self.assertRaisesRegex(compute.BackendError,'native finite rejection'):driver.execute('policy',feed)
      raw=driver.failure_raw['y'];self.assertEqual(len(raw),16)
      self.assertTrue(np.isnan(np.frombuffer(raw,np.float32)[2]))
      with self.assertRaises(compute.BackendError):driver.execute('vision',feed)
      driver.close()
      self.assertEqual(events,['load-vision','load-policy','execute-vision','execute-policy','free-policy','free-vision','close-runtime'])

  def test_session_preserves_native_failure_raw_after_contexts_close(self):
    events=[]
    class Runtime:
      runtime_identity=('d'*64,)
      def load(self,graph):return graph.name
      def execute(self,handle,graph,inputs,outputs):
        outputs['y'][:]=inputs['x']
        outputs['y'][0,1]=np.nan
        raise RuntimeError('SDK output rejected')
      def free_graph(self,handle):events.append('free')
      def close(self):events.append('close')
    with tempfile.TemporaryDirectory() as tmp:
      spec=fixture_spec(tmp,'DSP')
      session=compute.InferenceSession(lambda s:self.qnn.QnnDriver(s,runtime_factory=Runtime)).open(spec)
      self.assertEqual(session.runtime_identity,('d'*64,))
      with self.assertRaises(compute.BackendError):session.run({'x':np.ones((1,4),np.float32)},None)
      captured=session.failure_raw['y']
      self.assertEqual(len(captured),16);self.assertTrue(np.isnan(np.frombuffer(captured,np.float32)[1]))
      self.assertEqual(session.context_count,0);session.close()
      self.assertEqual(session.failure_raw['y'],captured);self.assertEqual(events,['free','close'])

  def test_bridge_exact_io_rounding_cost_and_lifetime(self):
    from openpilot.selfdrive.modeld.runners import inference_backend as bridge
    with tempfile.TemporaryDirectory() as tmp:
      root=Path(tmp)
      metadata={'input_shapes':{'x':(1,4)},'output_shapes':{'outputs':(1,4)},'output_slices':{'value':slice(0,4)}}
      for name in self.artifacts.MODEL_FILES[:2]:(root/name).write_bytes(pickle.dumps(['GPU']))
      for name in self.artifacts.MODEL_FILES[2:]:(root/name).write_bytes(pickle.dumps(metadata))
      profile=self.artifacts.describe_bundle(root,'GPU')
      path=root/'new-contract';path.write_bytes(b'identity')
      row=compute.TensorSpec('x',(1,4),'float16');output=compute.TensorSpec('outputs',(1,4),'float16')
      graphs=tuple(compute.GraphSpec(name,path,file_sha256(path),(row,),(output,)) for name in ('v','p'))
      spec=compute.BackendSpec('DSP',graphs,profile,root)
      class Driver:
        runtime_identity=('e'*64,)
        closed=0
        feed=None
        def execute(self,name,feed):
          self.feed=feed
          return {'outputs':feed['x']*np.float16(2)}
        def close(self):self.closed+=1
      driver=Driver()
      session=compute.InferenceSession(lambda _:driver).open(spec)
      with self.assertRaises(compute.BackendError):bridge.SessionBundleRunner(session,spec,None,{'vision':'v','policy':'p'},('e'*64,))
      with self.assertRaises(compute.BackendError):bridge.SessionBundleRunner(session,spec,profile,{'vision':'v','policy':'p'},('f'*64,))
      runner=bridge.SessionBundleRunner(session,spec,profile,{'vision':'v','policy':'p'},())
      x=np.array([[1,2,3,4]],np.float32)
      result=runner.run_graph('policy',{'x':x})
      np.testing.assert_array_equal(result,[2,4,6,8]);self.assertEqual(result.dtype,np.float32)
      self.assertEqual(driver.feed['x'].dtype,np.float16)
      self.assertGreaterEqual(runner.last_timings['policy']['total_ns'],runner.last_timings['policy']['preprocess_ns'])
      self.assertEqual(runner.artifact_identity[-1],'e'*64)
      with self.assertRaises(compute.BackendError):runner.run_graph('policy',{'x':np.full((1,4),1e6,np.float32)})
      with self.assertRaises(compute.BackendError):runner.run_graph('policy',{'wrong':x})
      runner.close();runner.close();self.assertEqual(driver.closed,1)
      with self.assertRaises(compute.BackendError):runner.run_graph('policy',{'x':x})

  def test_close_after_failure_keeps_execution_cause_and_cleanup_details(self):
    class Runtime:
      def load(self,graph):return 1
      def execute(self,*args):raise RuntimeError('primary SDK failure')
      def free_graph(self,handle):raise RuntimeError('free context failure')
      def close(self):raise RuntimeError('free runtime failure')
    with tempfile.TemporaryDirectory() as tmp:
      driver=self.qnn.QnnDriver(fixture_spec(tmp,'DSP'),runtime_factory=Runtime)
      with self.assertRaises(compute.BackendError) as caught:
        driver.execute('vision',{'x':np.zeros((1,4),np.float32)})
      self.assertIn('primary SDK failure',str(caught.exception))
      self.assertIn('free context failure',str(caught.exception))
      self.assertIn('free runtime failure',str(caught.exception))
      self.assertEqual(len(driver.failure_raw['y']),16)
      self.assertIsInstance(caught.exception.__cause__,RuntimeError)
      driver.close()

  def test_partial_graph_load_failure_releases_prior_context_and_runtime(self):
    events=[]
    class Runtime:
      def load(self,graph):
        events.append('load-'+graph.name)
        if graph.name=='policy':raise RuntimeError('load failed')
        return graph.name
      def free_graph(self,handle):events.append('free-'+handle)
      def close(self):events.append('close')
    with tempfile.TemporaryDirectory() as tmp:
      with self.assertRaises(compute.BackendError):self.qnn.QnnDriver(fixture_spec(tmp,'DSP',True),runtime_factory=Runtime)
    self.assertEqual(events,['load-vision','load-policy','free-vision','close'])

  def test_fp16_finite_predicate_covers_all_bits_and_native_abi_roundtrips(self):
    import ctypes
    bits=np.arange(65536,dtype=np.uint16)
    np.testing.assert_array_equal((bits & 0x7c00)!=0x7c00,np.isfinite(bits.view(np.float16)))
    self.assertEqual(int(np.isfinite(bits.view(np.float16)).sum()),63488)
    self.assertEqual(ctypes.sizeof(self.qnn.NativeSpec),48)
    self.assertEqual(ctypes.sizeof(self.qnn.NativeBuffer),64)
    row=compute.TensorSpec('value',(1,4),'float16')
    spec=self.qnn.NativeRuntime._spec(row)
    a=np.zeros(row.shape,np.float16)
    buffer=self.qnn.NativeBuffer(spec,a.ctypes.data,a.nbytes)
    self.assertEqual(buffer.data,a.ctypes.data);self.assertEqual(buffer.bytes,8)
    self.assertEqual(buffer.spec.dtype,0x0216);self.assertEqual(list(buffer.spec.dims)[:2],[1,4])

  def test_canary_corruption_is_fatal_and_capture_remains_exact_length(self):
    import ctypes
    class Runtime:
      def load(self,graph):return 1
      def execute(self,handle,graph,inputs,outputs):
        outputs['y'][:]=0
        ctypes.c_uint8.from_address(outputs['y'].ctypes.data+outputs['y'].nbytes).value=0
        return 1
      def free_graph(self,handle):pass
      def close(self):pass
    with tempfile.TemporaryDirectory() as tmp:
      driver=self.qnn.QnnDriver(fixture_spec(tmp,'DSP'),runtime_factory=Runtime)
      with self.assertRaisesRegex(compute.BackendError,'canary'):driver.execute('vision',{'x':np.zeros((1,4),np.float32)})
      self.assertEqual(len(driver.failure_raw['y']),16)


class RealOnnxNumericalTests(unittest.TestCase):
  def test_real_ort_gather_slice_boundary_contract(self):
    configured=os.environ.get('OP_TEST_ORT_PYTHON')
    candidates=[Path(configured)] if configured else [Path(sys.executable),Path.home()/'AppData/Local/Programs/Python/Python312/python.exe']
    child=None
    for path in candidates:
      if path.is_file() and subprocess.run([str(path),'-B','-c','import onnx,onnxruntime'],capture_output=True,timeout=30).returncode==0:
        child=path;break
    self.assertIsNotNone(child,'real ORT boundary test runtime unavailable')
    result=subprocess.run([str(child),'-B','-m','tools.tests.test_inference_backend_contract','--slice-ort'],capture_output=True,text=True,timeout=60)
    self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
    row=json.loads(result.stdout.strip().splitlines()[-1])
    self.assertEqual(row['slice_child'],'passed');self.assertEqual(row['boundary_cases'],4)
    print('REAL_SLICE_BOUNDARY_EVIDENCE '+json.dumps(row,sort_keys=True))

  def test_real_ort_same_artifact_inputs_and_full_io_contract(self):
    if '--real-ort' in sys.argv:
      self.fail('child must use the standalone numerical entrypoint')
    configured=os.environ.get('OP_TEST_ORT_PYTHON')
    candidates=[Path(configured)] if configured else [Path(sys.executable), Path.home()/'AppData/Local/Programs/Python/Python312/python.exe']
    child=None
    for path in candidates:
      if not path.is_file():continue
      probe=subprocess.run([str(path),'-B','-c','import onnx,onnxruntime'],capture_output=True,timeout=30)
      if probe.returncode==0:child=path;break
    self.assertIsNotNone(child,'real numerical test needs ONNX+ORT; set OP_TEST_ORT_PYTHON, no fake PASS')
    completed=subprocess.run([str(child),'-B','-m','tools.tests.test_inference_backend_contract','--real-ort'],capture_output=True,text=True,timeout=60)
    self.assertEqual(completed.returncode,0,completed.stdout+'\n'+completed.stderr)
    row=json.loads(completed.stdout.strip().splitlines()[-1])
    self.assertEqual(row['provider'],'CPUExecutionProvider');self.assertEqual(row['real_ort_cases'],4)
    self.assertEqual(row['all_element_max_abs'],0.)
    print('REAL_NUMERICAL_EVIDENCE '+json.dumps(row,sort_keys=True))


def real_ort_checks():
  import onnx
  import onnxruntime as ort
  from onnx import helper,numpy_helper,TensorProto
  with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'affine.onnx'
    graph=helper.make_graph([helper.make_node('MatMul',['x','w'],['m']),helper.make_node('Add',['m','b'],['y'])],
                            'public_affine', [helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,4])],
                            [helper.make_tensor_value_info('y',TensorProto.FLOAT,[1,3])],
                            [numpy_helper.from_array(np.arange(12,dtype=np.float32).reshape(4,3)/4,'w'),
                             numpy_helper.from_array(np.array([.5,-1,2],np.float32),'b')])
    model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',13)]);model.ir_version=8;onnx.save(model,path)
    profile=compute.GraphSpec('affine',path,file_sha256(path),(compute.TensorSpec('x',(1,4),'float32'),),(compute.TensorSpec('y',(1,3),'float32'),))
    session=compute.InferenceSession().open(compute.BackendSpec('CPU',(profile,),threads=1))
    max_error=0
    for values in ([-2,0,1,3],[0,0,0,0],[1,1,1,1],[16,-8,4,-2]):
      inputs={'x':np.asarray([values],np.float32)}
      result=session.run(inputs,'same-artifact-raw-input')
      reference=inputs['x'] @ (np.arange(12,dtype=np.float32).reshape(4,3)/4) + np.array([.5,-1,2],np.float32)
      np.testing.assert_array_equal(result.outputs['y'],reference)
      max_error=max(max_error,float(np.max(np.abs(result.outputs['y']-reference))))
    assert session.run_count==4 and session.context_count==1
    session.close()
    # Actual ORT metadata disagreement must fail loading, not just the outer IO validator.
    wrong=compute.GraphSpec('bad',path,file_sha256(path),(compute.TensorSpec('x',(1,4),'float16'),),profile.outputs)
    try:compute.InferenceSession().open(compute.BackendSpec('CPU',(wrong,),threads=1))
    except compute.BackendError:pass
    else:raise AssertionError('actual ORT metadata mismatch accepted')
    print(json.dumps({'provider':'CPUExecutionProvider','onnxruntime':ort.__version__,'python':sys.executable,
                      'artifact_sha256':profile.sha256,'real_ort_cases':4,'all_element_max_abs':max_error,
                      'actual_metadata_rejection':True,'scope':'host CPU numeric fixture; not DSP or driving policy qualification'}))


if __name__=='__main__':
  if '--real-ort' in sys.argv:real_ort_checks()
  elif '--slice-ort' in sys.argv:slice_child_checks()
  else:unittest.main()
