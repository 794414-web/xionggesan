"""Strict, opt-in QNN HTP split-model assembly for modeld.

The normal modeld path remains the existing tinygrad/OpenCL implementation. A
DSP candidate is only assembled when the service explicitly sets
``Q8B_ENABLE_DSP=1`` and every byte identity in the private bundle contract and
qualification receipt matches the current model bundle.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from openpilot.selfdrive.experience.compute import BackendQualification, BackendSpec, GraphSpec, InferenceSession, TensorSpec
from openpilot.selfdrive.modeld.model_artifacts import ModelBundleSpec
from openpilot.selfdrive.modeld.runners.inference_backend import SessionBundleRunner
from openpilot.selfdrive.modeld.runners.qnn_runner import QnnDriver, QnnOptions


def _sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def _required_digest(row, name: str) -> str:
  value = row.get(name)
  if type(value) is not str or len(value) != 64 or any(ch not in '0123456789abcdef' for ch in value):
    raise RuntimeError(f'invalid SHA256 in DSP contract: {name}')
  return value


def _tensor(row) -> TensorSpec:
  return TensorSpec(row['name'], tuple(row['shape']), row['dtype'])


def _graph(bundle: Path, row: dict) -> GraphSpec:
  artifact = bundle / row['context_path']
  if not artifact.is_file() or _sha256(artifact) != _required_digest(row, 'context_sha256'):
    raise RuntimeError(f'DSP context identity mismatch: {artifact}')
  return GraphSpec(row['graph_name'], artifact, row['context_sha256'],
                   tuple(_tensor(item) for item in row['inputs']),
                   tuple(_tensor(item) for item in row['outputs']))


def _load_qualification(path: Path, identity: tuple[str, ...]) -> BackendQualification:
  if not path.is_file():
    raise RuntimeError(f'DSP qualification receipt is missing: {path}')
  data = json.loads(path.read_text(encoding='utf-8'))
  if tuple(data.get('artifact_identity', ())) != identity:
    raise RuntimeError('DSP qualification identity does not match the loaded bytes')
  if not data.get('input_identity'):
    raise RuntimeError('DSP qualification lacks an input identity')
  required = ('numeric_passed', 'finite_passed', 'sequence_passed', 'same_host', 'total_cost_includes_io')
  if not all(data.get(key) is True for key in required):
    raise RuntimeError('DSP qualification gates are incomplete')
  return BackendQualification(
    backend='DSP', artifact_identity=identity, input_identity=str(data['input_identity']),
    numeric_passed=True, finite_passed=True, sequence_passed=True, same_host=True,
    total_cost_includes_io=True, baseline_median_ns=float(data['baseline_median_ns']),
    candidate_median_ns=float(data['candidate_median_ns']), baseline_p95_ns=float(data['baseline_p95_ns']),
    candidate_p95_ns=float(data['candidate_p95_ns']),
  )


def _verify_source(directory: Path, graphs: dict) -> None:
  for role in ('vision', 'policy'):
    for suffix, field in (('.onnx', 'original_model_sha256'), ('_metadata.pkl', 'original_metadata_sha256')):
      path = directory / f'driving_{role}{suffix}'
      if not path.is_file() or _sha256(path) != _required_digest(graphs[role], field):
        raise RuntimeError(f'DSP source model or metadata mismatch: {path.name}')


def _verify_target(bundle: Path, contract: dict) -> None:
  sdk = contract.get('runtime_version')
  for role in ('vision', 'policy'):
    build = contract['graphs'][role].get('context_build')
    if not sdk or not isinstance(build, str) or not build.startswith(f'v{sdk}.'):
      raise RuntimeError(f'DSP SDK version missing or inconsistent: {role}')
  if os.name != 'posix' or not Path('/sys/devices/soc0/soc_id').is_file():
    raise RuntimeError('DSP candidate requires the target Linux SoC')
  if Path('/sys/devices/soc0/soc_id').read_text().strip() != str(contract.get('soc_id', '460')):
    raise RuntimeError('DSP candidate SoC identity mismatch')
  remote = [path for path in Path('/sys/class/remoteproc').glob('remoteproc*') if (path / 'name').is_file()]
  cdsp = [path for path in remote if (path / 'name').read_text().strip() == 'cdsp']
  if len(cdsp) != 1 or (cdsp[0] / 'state').read_text().strip() != 'running':
    raise RuntimeError('CDSP is not already running')
  skel = bundle / 'dsp/libQnnHtpV68Skel.so'
  expected = contract.get('skel_sha256')
  if not skel.is_file() or type(expected) is not str or _sha256(skel) != expected:
    raise RuntimeError('DSP V68 skeleton identity mismatch')
  os.environ['ADSP_LIBRARY_PATH'] = ';'.join((str(bundle / 'dsp'), '/usr/lib/rfsa/adsp',
                                              '/usr/lib/rfsa/cdsp', '/usr/lib/dsp', '/dsp/cdsp', '/dsp'))


def install_dsp_candidate(model, model_directory: Path, profile: ModelBundleSpec):
  """Build and install the explicitly enabled HTP candidate, once."""
  if os.getenv('Q8B_ENABLE_DSP') != '1':
    return None
  bundle = Path(os.getenv('Q8B_DSP_BUNDLE', str(Path(__file__).parent / 'dsp_bundle'))).resolve()
  contract = json.loads((bundle / 'split_contract.json').read_text(encoding='utf-8'))
  if contract.get('modeld_replacement_approved') is not True:
    raise RuntimeError('DSP bundle not approved for modeld')
  _verify_target(bundle, contract)
  graphs_data = contract['graphs']
  _verify_source(Path(model_directory), graphs_data)
  graphs = (_graph(bundle, graphs_data['vision']), _graph(bundle, graphs_data['policy']))
  native = bundle / 'libq8b_qnn_runner.so'
  sdk = bundle / 'lib'
  runtime_hashes = tuple(sorted((name, _required_digest(contract['runtime_library_sha256'], name))
                               for name in ('libQnnHtp.so', 'libQnnHtpV68Stub.so', 'libQnnSystem.so')))
  native_sha = _required_digest({'native': contract['native_library_sha256']}, 'native')
  if not native.is_file() or _sha256(native) != native_sha:
    raise RuntimeError('DSP native runner identity mismatch')
  options = QnnOptions(native, native_sha, sdk, runtime_hashes)
  spec = BackendSpec('DSP', graphs, profile=profile, profile_directory=Path(model_directory))
  identity = tuple(row.sha256 for row in profile.artifacts) + (graphs[0].sha256, graphs[1].sha256, native_sha) + tuple(
    digest for _, digest in runtime_hashes)
  identity += (_required_digest(contract, 'skel_sha256'), _sha256(bundle / 'split_contract.json'))
  qualification = _load_qualification(bundle / 'qualification.json', identity)
  if not qualification.accepted(identity):
    raise RuntimeError('DSP candidate does not pass total-cost gates')
  session = InferenceSession(driver_factory=lambda opened: QnnDriver(opened, options=options))
  try:
    session.open(spec)
    runner = SessionBundleRunner(session, spec, profile, {'vision': graphs_data['vision']['graph_name'],
                                                          'policy': graphs_data['policy']['graph_name']})
    model.install_candidate_backend(runner, qualification, profile, binding=identity[-2:])
    return runner
  except Exception:
    try:
      session.close()
    except Exception:
      pass
    raise
