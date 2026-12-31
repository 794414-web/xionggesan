"""Finite verification-tool discriminators and capture-first I5 bootstrap.
The --i5-* modes are implementation evidence preparation, not product APIs.
They never execute discovery, manager, pytest, SCons, devices or old fixtures.
"""
from pathlib import Path
import ast, base64, difflib, hashlib, json, os, subprocess, sys, tempfile, time, traceback, unittest, zipfile

CP = Path(__file__).resolve().parents[2]
WS = CP.parents[1]
EVIDENCE = WS / 'OP完整性提升_20261212/implementation/I5'
ATTEMPT = 'b544ad72-b3bd-4911-9f3a-a0933ddc3789'
SOURCE_NAMES = ('tools/tests/test_neta_observability.py', 'tools/verification/capture.py',
                'tools/verification/identity.py', 'tools/verification/__main__.py',
                'tools/verification/contracts.json', 'tools/tests/test_verification_tools.py')
READONLY = ('tools/neta_log.py', 'tools/lat_lon_recorder.py', 'tools/perf_probe.py',
            'conftest.py', 'common/prefix.py', 'pyproject.toml', 'selfdrive/test/helpers.py',
            'tools/tests/test_deployment_names.py', 'tools/tests/test_neta_control_guard.py')

# Cold oracle derived once from the original 26-method preimage. Ordinary tests
# consume these fixed identities, never implementation ledgers or preimage files.
# Each digest covers newline-joined ast.dump(assert/assert* calls), in AST order.
ORIGINAL_ASSERTIONS = {
  'test_import_never_imports_cereal': (0, 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'),
  'test_absent_data_not_default_zero_or_healthy': (4, 'f5056024db6b6778b573e3dee8e57c7db02393b6fe46d3cdf22c3e1a41f37ef9'),
  'test_feedback_and_commands_are_separate_and_finite': (8, 'edc17c564a8a7caf54ebf61ef05bc0b23b35161e026ab8c74ad74ce903c6e0c3'),
  'test_only_updated_refreshes_service_and_can_cache_age': (7, 'a0d18838385f5df3aa5f45c46e75ebcd4d0905a2a034afe337119c74665f2540'),
  'test_can_fresh_requires_alive': (1, '1c4e86616beb9180d5e6d4d780ff2a8117a2b03eb7d8491103a833924c3e5060'),
  'test_strict_bus2_templates_193_and_nonzero_echo': (13, 'c1daa7b2eecbcfbfa8201fe29c3e2dc9e2ebe1df37a3a9028a7c1eb05e57b8dc'),
  'test_bus1_alone_does_not_become_stock': (2, '80ff287ee6cdc4e6d28dceb10729d9f3814412b1e3ef8803d13932cca4d77d47'),
  'test_short_frames_record_raw_without_decoding_or_crash': (5, '6c2a5f4cf6ffe5e256cbbd8c7e61a8538b757d84e1710508ad93c2f10458a42c'),
  'test_source_stale_future_time_and_invalid_status': (1, '425f6ebc6cfaadbd02e554cf357e0292f58bc1703434d928e339fbbebd9601b3'),
  'test_physical_newline_exclusive_destination': (4, '8ae5edda400fe6a1dec10b9f21e947c176634f5b3c7ea01ccdaf3cae70ee646a'),
  'test_hz_validation_and_effective_hz': (3, 'fe0506f94d850f06b2568fc1552f0b62718f6ccec44d0adaf58636b94e4f89cd'),
  'test_old_acc_is_only_command_not_actual_brake_gain': (5, 'f42bfda1795b56a146c91ac2207082818ccee06f9cf4191efac3fdccb7e60a70'),
  'test_fit_has_intercept_and_correct_residual': (5, '6677b2495512e4a94931894ee89f26a30874a2b86cf4775b91b0355237399a87'),
  'test_alias_aEgo_requires_explicit_validity_and_age': (2, 'e46c2751015f9d4d4edcae2a7a04ef164d8f271b74c85b713fa5fa29232d4e72'),
  'test_reject_missing_nan_stale_invalid_async_and_off_state': (2, '530480c86c0829571914635a06ab1b7acb467d7e4daa622bd9c9ca5c65edcb70'),
  'test_no_lag_across_missing_gap_time_reversal_or_state': (3, 'a72be48c7f9399b3dada1634286462d558fcf4640d14c882befa669d430de350'),
  'test_bounded_lag_uses_seconds_and_irregular_real_dt': (3, '34ca3d2c43d93eec5b777c8e138a6c772ad84d2a777015fdede3e35454ba6430'),
  'test_split_sign_segments_never_join_separate_braking_runs': (2, '7e38e4845f90a31a97979e68df6b21c6e88cf21c0b51396b853323778295c865'),
  'test_bad_lines_reported_and_input_never_overwritten': (6, 'b71647f0e06b151a592cc50cb11feb0b88624a06d12c368e9f89f905a3a8c355'),
  'test_service_validity_dedup_and_source_dt': (3, '5c8f47d13cbcdd4a94f37f409b4071deb197448eef342e8228abbc899f5e0e78'),
  'test_unknown_for_constant_input_no_false_pass': (1, '624c0638e5e3e13237b7b60744fe1fc5e3f036ad43d6775331006576a7152b1c'),
  'test_top_level_seconds_percent_and_zero_drop': (3, '7473bb9b1b3f9e6ba55c8f65714766241bca396a5345f6f138878b2a8d623d34'),
  'test_missing_meta_only_nan_and_zero_execution_are_unknown': (5, '2ef841a1dd49a97f66772de4d097c553515fa73b0a6733a120d14ff416e24e59'),
  'test_only_new_valid_alive_messages_count': (4, '673a4ad6f7128ead4f86afd4d8cb9e32f53424d9cdab93537d13c33ac1332b13'),
  'test_proc_stat_with_spaces_and_parentheses': (2, '0ad60c63b58a6edc6eb9f9bbb5d11866836a2602281ef6f3d8a9e2837883575f'),
  'test_cpu_zero_is_valid_restart_negative_delta_unknown': (6, 'b7bb067ed84438649d39c948c96318a0518acfac7770754dea128f6b907164ad'),
}
HISTORICAL_FIXTURES = (
  ('开发修复_20261211/observability/fixture_1334ae03bbd644d6944e55978c9054d9.input.jsonl', 'f5eb16519a698c623c0391fdeae57d81311f07decbfa475bac4b12ee648e64f5'),
  ('开发修复_20261211/observability/fixture_1334ae03bbd644d6944e55978c9054d9.report.json', '7d59281a0f02da420a40a86814aec89cc4c4ee6702e4d8c18debe5f4a5bcf7c6'),
  ('开发修复_20261211/observability/fixture_a4a1080862f34be58272f74054ddac5e.new.jsonl', 'e91bd3062f38c3f1df2165d987872b022fb39a08c642a6fbc3b862dd2a2aaf24'),
)
EXTERNAL_ANALYZER_SHA256 = '1cf9a33a0f0be45c31ef301add907930354516f0f4207e973e16d10948b880c4'

def digest(raw):
  return hashlib.sha256(raw).hexdigest()

def info(path):
  path = Path(path)
  raw = path.read_bytes()
  try: name = path.relative_to(WS).as_posix()
  except ValueError: name = str(path)
  return {'path': name, 'bytes': len(raw), 'sha256': digest(raw)}

def write_new(path, value):
  raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b'\n'
  with Path(path).open('xb') as stream:
    stream.write(raw)
    stream.flush()
    os.fsync(stream.fileno())

def append_record(record):
  with (EVIDENCE/'commands.jsonl').open('ab') as stream:
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False).encode() + b'\n')
    stream.flush()
    os.fsync(stream.fileno())

def snapshot():
  EVIDENCE.mkdir(parents=True, exist_ok=True)
  assert not (EVIDENCE/'preimage.json').exists() and not (EVIDENCE/'preimage.zip').exists()
  subject = CP/SOURCE_NAMES[0]
  raw = subject.read_bytes()
  assert digest(raw) == 'ed35c5dd3d42daed92d17a725ca35185e9015968e691ca86e43365c23fcae747'
  tree = ast.parse(raw)
  methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name.startswith('test_')}
  assert len(methods) == 26
  originals = {name: {'body_ast_sha256': digest(ast.dump(node, include_attributes=False).encode()),
                       'assertions': [ast.dump(x, include_attributes=False) for x in ast.walk(node)
                                      if isinstance(x, ast.Assert) or isinstance(x, ast.Call) and
                                      isinstance(x.func, ast.Attribute) and x.func.attr.startswith('assert')]}
               for name,node in methods.items()}
  limits_path = WS/'OP体验升级_20261212/final/known_limits.json'
  limits = json.loads(limits_path.read_bytes())['T14_E01']
  fixtures = []
  for declared in limits['three_readonly_incident_files']:
    actual = info(WS/declared['path'])
    assert actual['sha256'] == declared['sha256'] and actual['bytes'] == declared['bytes']
    fixtures.append(dict(actual, historical_preimage=declared['preimage'], prior_existence=declared['prior_existence']))
  inputs = [info(CP/n) for n in READONLY]
  inputs += [info(WS/'最终版/05_工具/long_identify.py'), info(limits_path)]
  for n in ('contract.json','work_plan.json','verification_matrix.json','report.md'):
    inputs.append(info(WS/'OP完整性提升_20261212/requirements'/n))
  with zipfile.ZipFile(EVIDENCE/'preimage.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
    archive.writestr(subject.relative_to(WS).as_posix(), raw)
  with zipfile.ZipFile(EVIDENCE/'preimage.zip') as archive:
    assert archive.testzip() is None and archive.read(subject.relative_to(WS).as_posix()) == raw
  new_names = []
  for name in SOURCE_NAMES[1:]:
    path = CP/name
    if path == Path(__file__).resolve():
      new_names.append({'path': path.relative_to(WS).as_posix(), 'present_before_authorized_creation': False,
                        'provenance': 'published initial glob found no tools/verification/* or test_verification_tools.py; first bootstrap bytes retained in command receipt'})
    else:
      assert not path.exists()
      new_names.append({'path': path.relative_to(WS).as_posix(), 'present_before_authorized_creation': False})
  write_new(EVIDENCE/'preimage.json', {'task_id':'t33','attempt_id':ATTEMPT,'package':'I5',
    'existing_source':info(subject),'archive':info(EVIDENCE/'preimage.zip'),'new_paths':new_names,
    'original_test_methods': originals, 'readonly_inputs':inputs, 'historical_fixtures':fixtures,
    'T14_E01':'open_permanent; unknown original preimage remains unknown', 'native_vehicle':'not_run'})
  print(json.dumps({'preimage':info(EVIDENCE/'preimage.json'),'original_methods':len(originals),
                    'historical_fixtures':fixtures,'external_analyzer':inputs[len(READONLY)]},ensure_ascii=True))


def diagnose_capture():
  """Read only the already durable failed run, without rerunning any child."""
  records=[json.loads(line) for line in (EVIDENCE/'commands.jsonl').read_text(encoding='utf-8').splitlines()]
  source=next(row for row in reversed(records) if row['stage']=='tools')
  raw=base64.b64decode(source['streams']['stdout']['base64']).decode('utf-8')
  for line in raw.splitlines():
    if line.startswith('TOOL_CHILD_RECEIPT '):
      row=json.loads(line.removeprefix('TOOL_CHILD_RECEIPT '))
      if row.get('launch_or_capture_error'):
        print(json.dumps({'execution':row['requested_argv'],'exception':row['launch_or_capture_error']},ensure_ascii=True))
      text=base64.b64decode(row['streams']['stdout']['base64']).decode('utf-8','replace')
      try:nested=json.loads(text)
      except ValueError:continue
      if isinstance(nested,dict) and nested.get('launch_or_capture_error'):
        print(json.dumps({'nested_exception':nested['launch_or_capture_error'],'requested':nested['requested_argv']},ensure_ascii=True))

def bootstrap_capture(stage, output_new=None):
  """Capture the finite implementation commands, including tool bootstrap failure."""
  EVIDENCE.mkdir(parents=True,exist_ok=True)
  commands = {'snapshot': ([sys.executable,'-B',str(Path(__file__).resolve()),'--i5-snapshot'], WS),
               'tools': ([sys.executable,'-B','-m','tools.tests.test_verification_tools','--suite'], CP),
               'selftest': ([sys.executable,'-B','-m','tools.verification','selftest','--output-new',str(output_new or EVIDENCE/'selftest-run-1')], CP),
               'observation': ([sys.executable,'-B','tools/tests/test_neta_observability.py'], CP),
               'diagnose': ([sys.executable,'-B',str(Path(__file__).resolve()),'--i5-diagnose'], WS)}
  if stage not in commands: raise ValueError('unsupported bootstrap stage')
  argv,cwd = commands[stage]
  started = time.time_ns()
  source = Path(__file__).read_bytes()
  env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
  with tempfile.TemporaryDirectory(prefix='I5-bootstrap-',dir=EVIDENCE) as folder:
    owned=Path(folder)
    for name in ('tmp','home','params-native','params-public','logs','cache','xdg'):
      (owned/name).mkdir()
    env.update(TEMP=str(owned/'tmp'), TMP=str(owned/'tmp'), TMPDIR=str(owned/'tmp'),
               HOME=str(owned/'home'), USERPROFILE=str(owned/'home'),
               PARAMS_ROOT=str(owned/'params-native'), OP_PARAM_DIR=str(owned/'params-public'),
               OPENPILOT_PREFIX='i5_'+owned.name, LOG_ROOT=str(owned/'logs'),
               COMMA_CACHE=str(owned/'cache'), XDG_CACHE_HOME=str(owned/'xdg'))
    fdout=os.open(str(owned/'stdout.bin'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    fderr=os.open(str(owned/'stderr.bin'),os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fdout,'wb') as out,os.fdopen(fderr,'wb') as err:
      try:
        proc=subprocess.run(argv,cwd=cwd,env=env,stdout=out,stderr=err,timeout=120)
        code=proc.returncode;error=None
      except BaseException:
        code=None;error=traceback.format_exc();err.write(error.encode())
      out.flush();os.fsync(out.fileno());err.flush();os.fsync(err.fileno())
    streams={role:{'role':role,'bytes':len(data),'sha256':digest(data),'base64':base64.b64encode(data).decode()}
             for role,data in ((role,(owned/(role+'.bin')).read_bytes()) for role in ('stdout','stderr'))}
    record={'task_id':'t33','attempt_id':ATTEMPT,'stage':stage,'capture':'initial stdlib O_EXCL pre-tool bootstrap',
      'argv':argv,'cwd':str(cwd),'started_unix_ns':started,'ended_unix_ns':time.time_ns(),
       'actual_exit_code':code,'expected_exit_code':0,'exception':error,'streams':streams,
       'controller_argv':[sys.executable,*sys.argv],
      'executed_source':{'sha256':digest(source),'base64':base64.b64encode(source).decode()},
       'python':info(sys.executable),'environment':{k:env.get(k) for k in ('PYTHONUTF8','PYTHONDONTWRITEBYTECODE','PYTHONPATH','TEMP','TMP','TMPDIR','HOME','USERPROFILE','PARAMS_ROOT','OP_PARAM_DIR','OPENPILOT_PREFIX','LOG_ROOT','COMMA_CACHE','XDG_CACHE_HOME')},
       'owned_temp':str(owned),'O_EXCL_before_child':True,
       'source_inputs':[info(CP/n) for n in SOURCE_NAMES],
       'isolation':'owned environment and trusted finite tests; bootstrap is not an OS sandbox'}
    append_record(record)  # durable exact bytes before removing any owned raw file
  print(json.dumps({'stage':stage,'actual_exit_code':code,'stderr_sha256':streams['stderr']['sha256'],
                    'stdout_sha256':streams['stdout']['sha256'],'owned_temp_exists_after':owned.exists()}),flush=True)
  if code != 0:
    sys.stderr.buffer.write(base64.b64decode(streams['stderr']['base64']))
  if stage=='diagnose':
    sys.stdout.buffer.write(base64.b64decode(streams['stdout']['base64']))
  return 125 if code is None else code


class VerificationToolsTests(unittest.TestCase):
  def setUp(self):
    from tools.verification import capture, identity
    self.capture = capture
    self.identity = identity
    self.folder = tempfile.TemporaryDirectory(prefix='verification-discriminators-')
    self.addCleanup(self.folder.cleanup)
    self.root = Path(self.folder.name)

  def child(self, name, code, **kwargs):
    record = self.capture.capture_command(
      [sys.executable, '-B', '-c', code], output_new=self.root/name, cwd=CP, **kwargs)
    self.assertTrue(record['O_EXCL_before_child'])
    self.assertFalse(record['owned_root_exists_after'])
    self.assertTrue((self.root/name/'receipt.json').is_file())
    print('TOOL_CHILD_RECEIPT '+json.dumps(record,ensure_ascii=True),flush=True)
    return record

  def test_real_exit7_stderr_and_original_byte_roles(self):
    record = self.child('exit7', "import sys;sys.stdout.buffer.write(b'out\\x00');sys.stderr.buffer.write(b'err\\xff');raise SystemExit(7)", expected_exit=7)
    self.assertEqual(record['actual_exit_code'],7)
    self.assertEqual(record['status'],'passed')
    self.assertEqual(base64.b64decode(record['streams']['stdout']['base64']),b'out\x00')
    self.assertEqual(base64.b64decode(record['streams']['stderr']['base64']),b'err\xff')
    # expected7 is an observed child outcome, not a zero exit rewritten in evidence.
    record['expected_exit_code']=0
    record['status']='failed'
    self.assertEqual(self.capture.receipt_exit(record),7)

  def test_real_timeout_and_missing_executable_have_closed_raw(self):
    record = self.child('timeout', "import sys,time;print('before-timeout',flush=True);time.sleep(5)",timeout=.6)
    self.assertTrue(record['timeout'])
    self.assertIsNotNone(record['actual_exit_code'])
    self.assertEqual(record['status'],'failed')
    self.assertEqual(self.capture.receipt_exit(record),124)
    self.assertIn(b'before-timeout',base64.b64decode(record['streams']['stdout']['base64']))
    missing = self.capture.capture_command([str(self.root/'missing-python.exe'),'-B'],output_new=self.root/'launch',cwd=CP)
    print('TOOL_CHILD_RECEIPT '+json.dumps(missing,ensure_ascii=True),flush=True)
    self.assertFalse(missing['launched'])
    self.assertIsNone(missing['actual_exit_code'])
    if os.environ.get('VERIFICATION_PYTHON_AUDIT')=='1':
      self.assertIn('PermissionError',missing['launch_or_capture_error'])
      self.assertIn('unapproved nested subprocess',missing['launch_or_capture_error'])
    else:
      self.assertIn('FileNotFoundError',missing['launch_or_capture_error'])
    self.assertEqual(self.capture.receipt_exit(missing),125)
    self.assertEqual(set(missing['streams']),{'stdout','stderr'})

  def test_two_empty_roles_missing_size_and_missing_stderr(self):
    import copy
    record = self.child('empty','pass')
    report = self.capture.audit_receipts([record])
    self.assertTrue(report['success'])
    self.assertEqual(report['expected_stream_roles'],2)
    self.assertEqual(report['verified_stream_roles'],2)
    self.assertEqual(record['streams']['stdout']['bytes'],0)
    self.assertEqual(record['streams']['stderr']['bytes'],0)
    absent_size=copy.deepcopy(record)
    absent_size['streams']['stderr'].pop('bytes')
    report=self.capture.audit_receipts([absent_size])
    self.assertTrue(report['success'])
    self.assertEqual(report['size_unknown'],1)
    role=next(r for r in report['roles'] if r['role']=='stderr')
    self.assertIsNone(role['expected_bytes'])
    self.assertEqual(role['actual_bytes'],0)
    broken=copy.deepcopy(record)
    broken['streams'].pop('stderr')
    broken['script_snapshots'].append({'base64':'','sha256':digest(b''),'bytes':0})
    report=self.capture.audit_receipts([broken])
    self.assertFalse(report['success'])
    self.assertTrue(any(r.get('role')=='stderr' for r in report['errors']))

  def test_real_two_child_two_controller_parent_relations_and_duplicates(self):
    records=[]
    for n in range(2):
      code=("from pathlib import Path;import os,json,sys;from tools.verification.capture import capture_command;"
            "r=capture_command([sys.executable,'-B','-c',\"import sys;sys.stderr.write('child');raise SystemExit(7)\"],"
            "output_new=Path(os.environ['VERIFICATION_OWNED_ROOT'])/'nested',cwd="+repr(str(CP))+","
            "parent_id=os.environ['VERIFICATION_EXECUTION_ID'],expected_exit=7);print(json.dumps(r))")
      controller=self.child('controller-'+str(n),code,execution_kind='controller',nested_capture=True)
      self.assertEqual(controller['actual_exit_code'],0)
      child=json.loads(base64.b64decode(controller['streams']['stdout']['base64']))
      self.assertEqual(child['actual_exit_code'],7)
      self.assertEqual(child['parent_id'],controller['execution_id'])
      records.extend((controller,child))
    records.append({'record_type':'reference','execution_id':records[1]['execution_id'],
                    'role':'stderr','stream':records[1]['streams']['stderr']})
    records.append(records[0])
    report=self.capture.audit_receipts(records)
    self.assertTrue(report['success'],report)
    self.assertEqual(report['by_kind'],{'child':2,'controller':2})
    self.assertEqual(report['verified_stream_roles'],8)
    self.assertEqual(report['duplicate_stream_references'],3)
    self.assertTrue(all(r['parent_present'] for r in report['parent_relations']))

  def test_stream_hash_mutant_and_snapshot_do_not_mask_corruption(self):
    record=self.child('corruption-source',"print('actual')")
    record['streams']['stdout']['sha256']=digest(b'other')
    report=self.capture.audit_receipts([record])
    self.assertFalse(report['success'])
    self.assertEqual(report['verified_stream_roles'],1)

  def test_fresh_hash_detects_changed_bytes_with_same_size_and_mtime(self):
    path=self.root/'same-metadata'
    path.write_bytes(b'abcd')
    old=self.identity.file_identity(path)
    times=path.stat()
    path.write_bytes(b'efgh')
    os.utime(path,ns=(times.st_atime_ns,times.st_mtime_ns))
    new=self.identity.file_identity(path)
    self.assertEqual(old['bytes'],new['bytes'])
    self.assertEqual(path.stat().st_mtime_ns,times.st_mtime_ns)
    self.assertNotEqual(old['sha256'],new['sha256'])
    report=self.identity.verify_paths([{'path':path.name,'sha256':old['sha256']}],root=self.root)
    self.assertFalse(report['success'])
    self.assertEqual(report['rows'][0]['status'],'hash_mismatch')

  def test_alias_extended_prefix_escape_cycle_and_opaque_unknown(self):
    aliases={'openpilot/common':r'\\?\C:\cp\common','msgq':'msgq_repo/msgq'}
    report=self.identity.validate_aliases(aliases,root=r'C:\cp',existing=('common','msgq_repo/msgq'))
    self.assertTrue(report['success'],report)
    self.assertEqual(self.identity.lexical_path(r'\\?\C:\cp\common'),r'C:\cp\common')
    report=self.identity.validate_aliases({'escape':'../outside','a':'b','b':'a','opaque':None},root=r'C:\cp')
    self.assertFalse(report['success'])
    self.assertEqual({r['status'] for r in report['rows']},{'escape','cycle','opaque_unknown'})
    self.assertTrue(all(not r.get('filesystem_followed',False) for r in report['rows']))

  def test_nofollow_parent_or_leaf_symlinks_and_exact_tombstones(self):
    (self.root/'plain').write_bytes(b'ok')
    os.symlink(self.root/'plain',self.root/'alias')
    report=self.identity.verify_paths(['alias',{'path':'deleted-private','expected_absent':True},'missing'],root=self.root)
    self.assertEqual([r['status'] for r in report['rows']],['unsupported_or_unreadable','expected_absent','missing'])
    (self.root/'dir').mkdir()
    os.symlink(self.root/'dir',self.root/'dir-alias',target_is_directory=True)
    with self.assertRaisesRegex(ValueError,'reparse_not_followed'):
      self.identity.file_identity(self.root/'dir-alias'/'not-created')
    with self.assertRaisesRegex(ValueError,'reparse_not_followed'):
      self.identity.file_identity(self.root/'dir-alias'/'..'/'plain')

  def test_actual_guard_denies_outside_write_network_and_nested_shell(self):
    sentinel=self.root/'sentinel'
    sentinel.write_bytes(b'preserve-existing')
    record=self.child('outside-write',"from pathlib import Path;Path("+repr(str(sentinel))+").write_bytes(b'bad')")
    self.assertEqual(record['status'],'failed')
    self.assertIn('PermissionError',base64.b64decode(record['streams']['stderr']['base64']).decode())
    self.assertEqual(sentinel.read_bytes(),b'preserve-existing')
    network=self.child('network',"import socket;socket.socket()")
    self.assertEqual(network['status'],'failed')
    self.assertIn(b'network denied',base64.b64decode(network['streams']['stderr']['base64']))
    nested=self.child('nested-shell',"import subprocess;subprocess.run(['cmd.exe','/c','echo','bad'])")
    self.assertEqual(nested['status'],'failed')
    self.assertIn(b'unapproved nested subprocess',base64.b64decode(nested['streams']['stderr']['base64']))

  def test_guard_cleans_owned_alias_entries_but_denies_followed_escape(self):
    # Prepare links before installing the same worker with a narrower owned root.
    # The outer capture still owns all setup and the target sentinel bytes.
    exercise=("import os,shutil;from pathlib import Path;"
              "inside=Path(os.environ['ENTRY_TEST_DIRECTORY']);"
              "outside=Path(os.environ['ENTRY_TEST_TARGET']);denied=[]\n"
              "for action in (lambda:(inside/'file-alias').write_bytes(b'bad'),"
              "lambda:(inside/'dir-alias'/'new').write_bytes(b'bad'),"
              "lambda:os.remove(inside/'dir-alias'/'sentinel'),"
              "lambda:os.rmdir(inside/'dir-alias'/'child')):\n"
              " try:action()\n"
              " except PermissionError:denied.append(True)\n"
              " else:raise AssertionError('followed escape permitted')\n"
              "os.unlink(inside/'file-alias');"
              "os.rmdir(inside/'dir-alias') if os.name=='nt' else os.unlink(inside/'dir-alias');"
              "shutil.rmtree(inside);assert not inside.exists();"
              "assert (outside/'sentinel').read_bytes()==b'outside-preserved';"
              "assert not (outside/'new').exists();print('owned-entry-cleanup-ok',len(denied))")
    code=("import os,json,sys,hashlib;from pathlib import Path;"
          "from tools.verification.capture import PYTHON_WORKER;"
          "root=Path(os.environ['VERIFICATION_OWNED_ROOT']);"
          "owner=root/'entry-owner';owner.mkdir();inside=owner/'scratch';inside.mkdir();"
          "outside=root/'outside-entry-owner';outside.mkdir();"
          "(outside/'sentinel').write_bytes(b'outside-preserved');"
          "os.symlink(outside/'sentinel',inside/'file-alias');"
          "os.symlink(outside,inside/'dir-alias',target_is_directory=True);"
          "os.symlink(outside,inside/'cleanup-dir-alias',target_is_directory=True);"
          "os.environ['ENTRY_TEST_DIRECTORY']=str(inside);os.environ['ENTRY_TEST_TARGET']=str(outside);"
          "payload={'owner':str(owner),'network':'deny','nested_capture':False,"
          "'worker_sha256':hashlib.sha256(PYTHON_WORKER.encode()).hexdigest(),"
          "'arguments':['-c',"+repr(exercise)+"]};"
          "sys.argv=['worker',json.dumps(payload)];exec(PYTHON_WORKER,{'__name__':'__main__'})")
    record=self.child('alias-entry-cleanup',code)
    self.assertEqual(record['actual_exit_code'],0,record['streams'])
    self.assertIn(b'owned-entry-cleanup-ok 4',base64.b64decode(record['streams']['stdout']['base64']))

  def test_capture_sentinel_output_collision_preserves_existing_bytes(self):
    occupied=self.root/'occupied'
    occupied.mkdir()
    sentinel=occupied/'stdout.bin'
    sentinel.write_bytes(b'already-present')
    with self.assertRaises(FileExistsError):
      self.capture.capture_command([sys.executable,'-B','-c','pass'],output_new=occupied,cwd=CP)
    self.assertEqual(sentinel.read_bytes(),b'already-present')

  def test_capture_bad_input_keeps_raw_and_exception_receipt(self):
    record=self.capture.capture_command([sys.executable,'-B','-c','pass'],output_new=self.root/'missing-input',cwd=CP,inputs=(self.root/'no-input',))
    print('TOOL_CHILD_RECEIPT '+json.dumps(record,ensure_ascii=True),flush=True)
    self.assertFalse(record['launched'])
    self.assertEqual(record['status'],'failed')
    self.assertIn('FileNotFoundError',record['launch_or_capture_error'])
    self.assertEqual(set(record['streams']),{'stdout','stderr'})
    self.assertFalse(record['owned_root_exists_after'])

  def test_actual_finite_CLI_rejects_unknown_and_identity_is_read_only(self):
    code=("from pathlib import Path;import os;from tools.verification.__main__ import main;"
          "raise SystemExit(main(['run','--contract','manager','--output-new',str(Path(os.environ['VERIFICATION_OWNED_ROOT'])/'rejected')]))")
    record=self.child('unknown-contract',code,nested_capture=True)
    self.assertNotEqual(record['actual_exit_code'],0)
    self.assertIn(b'unknown or non-local',base64.b64decode(record['streams']['stdout']['base64'])+base64.b64decode(record['streams']['stderr']['base64']))
    code=("from pathlib import Path;import os,json;from tools.verification.__main__ import main;"
          "root=Path(os.environ['VERIFICATION_OWNED_ROOT']);"
          "(root/'sample').write_bytes(b'fresh');"
          "index=root/'inputs.json';index.write_text(json.dumps({'root':str(root),'paths':['sample']}));"
          "raise SystemExit(main(['identity','--inputs',str(index),'--output-new',str(root/'identity')]))")
    identity=self.child('identity-cli',code,nested_capture=True)
    self.assertEqual(identity['actual_exit_code'],0)
    self.assertIn(b'\"success\": true',base64.b64decode(identity['streams']['stdout']['base64']))

  def test_observation_fixture_collision_and_failure_cleanup_preserve_original_assertions(self):
    # Import the real test module; only helpers run here, never the original26 suite.
    import importlib.util
    spec=importlib.util.spec_from_file_location('I5_owned_observation_test',CP/'tools/tests/test_neta_observability.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    folder=None
    with self.assertRaisesRegex(RuntimeError,'injected failure'):
      with module.artifact_prefix() as prefix:
        folder=prefix.parent
        target=prefix.with_suffix('.input.jsonl')
        module.write_fixture_input(target,b'sentinel')
        with self.assertRaises(FileExistsError):
          module.write_fixture_input(target,b'overwrite')
        self.assertEqual(target.read_bytes(),b'sentinel')
        raw=target.read_bytes()
        print('FIXTURE_FAILURE_RAW '+json.dumps({'bytes':len(raw),'sha256':digest(raw),
                                                'base64':base64.b64encode(raw).decode()}),flush=True)
        raise RuntimeError('injected failure')
    self.assertFalse(folder.exists())
    tree=ast.parse((CP/'tools/tests/test_neta_observability.py').read_bytes())
    methods={node.name:node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name.startswith('test_')}
    self.assertEqual(set(methods),set(ORIGINAL_ASSERTIONS))
    self.assertEqual(len(methods),26)
    self.assertEqual(sum(count for count,_ in ORIGINAL_ASSERTIONS.values()),100)
    for name,node in methods.items():
      current=[ast.dump(x,include_attributes=False) for x in ast.walk(node)
               if isinstance(x,ast.Assert) or isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr.startswith('assert')]
      self.assertEqual((len(current),digest('\n'.join(current).encode())),ORIGINAL_ASSERTIONS[name],name)
      self.assertFalse(any(isinstance(x,ast.Call) and ('skip' in ast.unparse(x.func).lower()) for x in ast.walk(node)))
    for path,sha256 in HISTORICAL_FIXTURES:
      self.assertEqual(self.identity.file_identity(WS/path)['sha256'],sha256)
    self.assertEqual(self.identity.file_identity(CP.parent/'05_工具/long_identify.py')['sha256'],EXTERNAL_ANALYZER_SHA256)


def run_tools_suite():
  suite=unittest.defaultTestLoader.loadTestsFromTestCase(VerificationToolsTests)
  result=unittest.TextTestRunner(verbosity=2).run(suite)
  print(json.dumps({'verification_tools_tests':result.testsRun,'success':result.wasSuccessful(),
                    'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
                    'scope':'real capture child/static identity/owned fixture; not native/vehicle'}),flush=True)
  return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
  if sys.argv[1:] == ['--i5-snapshot']:
    snapshot()
  elif sys.argv[1:] == ['--i5-diagnose']:
    diagnose_capture()
  elif len(sys.argv) in (3,4) and sys.argv[1]=='--i5-bootstrap':
    raise SystemExit(bootstrap_capture(sys.argv[2],sys.argv[3] if len(sys.argv)==4 else None))
  elif sys.argv[1:]==['--suite']:
    raise SystemExit(run_tools_suite())
  elif not sys.argv[1:]:
    raise SystemExit(run_tools_suite())
  else:
    raise SystemExit('Unsupported finite verification-test mode.')
