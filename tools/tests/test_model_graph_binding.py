"""Normal-import ModelState installation must reject complete-graph mismatches before execution."""
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
from openpilot.selfdrive.experience.compute import BackendSpec, InferenceSession, BackendError
from openpilot.selfdrive.modeld.runners.inference_backend import SessionBundleRunner
from openpilot.tools.tests.test_model_state_runtime_contract import (ModelStateRuntimeTests, candidate_for, CandidateDriver, RUNTIME_SHA)

class GraphBindingTests(ModelStateRuntimeTests):
  # Existing real state fixture provides metadata, parser and transactional baseline;
  # only device execution is an injected deterministic driver, not real DSP parity.
  def altered(self, root, mode):
    state, runtime, directory = self.make_state(root)
    valid, qualification, profile, _, _ = candidate_for(directory)
    graphs = valid.spec.graphs
    mapping = dict(valid.graph_names)
    if mode == 'single':
      graphs = (graphs[0],); mapping = {'vision':'vision_graph','policy':'vision_graph'}
    elif mode == 'swap':
      mapping = {'vision':'policy_graph','policy':'vision_graph'}
    elif mode == 'policy_inputs':
      graphs = (graphs[0], replace(graphs[1], inputs=graphs[0].inputs))
    elif mode == 'output':
      graphs = (graphs[0], replace(graphs[1], outputs=graphs[0].outputs))
    elif mode == 'input_shape':
      inputs = graphs[1].inputs
      graphs = (graphs[0], replace(graphs[1], inputs=(replace(inputs[0], shape=(1,1)),)+inputs[1:]))
    elif mode == 'input_type':
      inputs = graphs[1].inputs
      graphs = (graphs[0], replace(graphs[1], inputs=(replace(inputs[0], dtype='uint8'),)+inputs[1:]))
    elif mode == 'output_name':
      graphs = (graphs[0], replace(graphs[1], outputs=(replace(graphs[1].outputs[0], name='wrong'),)))
    elif mode == 'output_type':
      graphs = (graphs[0], replace(graphs[1], outputs=(replace(graphs[1].outputs[0], dtype='uint8'),)))
    elif mode == 'missing':
      graphs = (graphs[0], replace(graphs[1], inputs=graphs[1].inputs[:-1]))
    elif mode == 'extra':
      graphs = (graphs[0], replace(graphs[1], inputs=graphs[1].inputs+(replace(graphs[1].inputs[0], name='unexpected'),)))
    elif mode == 'vision_name':
      graphs = (replace(graphs[0], inputs=(replace(graphs[0].inputs[0], name='wrong_img'),)), graphs[1])
    elif mode == 'vision_shape':
      graphs = (replace(graphs[0], inputs=(replace(graphs[0].inputs[0], shape=(1,2)),)), graphs[1])
    elif mode == 'vision_type':
      graphs = (replace(graphs[0], inputs=(replace(graphs[0].inputs[0], dtype='float32'),)), graphs[1])
    elif mode == 'vision_output':
      graphs = (replace(graphs[0], outputs=graphs[1].outputs), graphs[1])
    valid.close()
    driver = CandidateDriver()
    spec = replace(valid.spec, graphs=graphs)
    session = InferenceSession(lambda _: driver).open(spec)
    try:
      runner = SessionBundleRunner(session, spec, profile, mapping, (RUNTIME_SHA,))
      identity = tuple(row.sha256 for row in profile.artifacts) + runner.artifact_identity
      qualification = replace(qualification, artifact_identity=identity)
      state.install_candidate_backend(runner, qualification, profile)
    except BackendError as error:
      expected = ('complete vision/policy graph mapping required' if mode == 'single' else
                  ('complete IO names differ from baseline metadata' if mode in ('policy_inputs','output_name','missing','extra','vision_name','swap') else 'IO shape/type differs from baseline:'))
      self.assertIn(expected, str(error))
      self.assertEqual(driver.events, [])
      self.assertEqual(driver.run_count, 0)
      self.assertEqual(driver.closed, 1)
      self.run_frame(state, 7)
      state.close()
      self.assertEqual(driver.closed, 1)
      return
    state.close()
    self.fail(mode + ': invalid complete graph was installed before execute')

  def test_single_graph_reuse_rejected_before_execution(self):
    with tempfile.TemporaryDirectory() as tmp:self.altered(Path(tmp),'single')

  def test_wrong_policy_inputs_rejected_before_execution(self):
    with tempfile.TemporaryDirectory() as tmp:self.altered(Path(tmp),'policy_inputs')

  def test_all_declared_io_and_roles_rejected_before_execution(self):
    for mode in ('swap','output','input_shape','input_type','output_name','output_type','missing','extra','vision_name','vision_shape','vision_type','vision_output'):
      with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:self.altered(Path(tmp), mode)

if __name__ == '__main__':unittest.main()
