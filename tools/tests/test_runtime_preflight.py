"""Finite stdlib-only tests for the single metadata/profile checker."""
from __future__ import annotations

import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('runtime_preflight_under_test', ROOT/'tools/runtime_preflight.py')
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class RuntimePreflightTests(unittest.TestCase):
  def test_package_missing_and_mismatched_versions_block(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      table = {'profiles': {'x': {'components': ['c']}}, 'components': {'c': {'packages': {'Pinned':'1.0','Absent':'2.0'}}}}
      def installed_version(name):
        if name == 'Pinned':
          return '1.1'
        raise importlib.metadata.PackageNotFoundError(name)
      result = preflight.check(root, 'x', table=table, distribution_version=installed_version, search_paths=[])
      codes = {item['code'] for item in result['issues']}
      self.assertEqual(codes, {'package_version_mismatch', 'package_missing'})
      self.assertFalse(result['success'])
      self.assertTrue(result['metadata_only'])
      self.assertFalse(result['native_import_executed'])

  def test_module_discovery_does_not_import_package(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      package = root/'sample_pkg'
      package.mkdir()
      (package/'__init__.py').write_text('raise RuntimeError("must not import")\n', encoding='utf-8')
      (package/'consumer.py').write_text('raise RuntimeError("must not import")\n', encoding='utf-8')
      origin = preflight.module_location('sample_pkg.consumer', [str(root)])
      self.assertEqual(Path(origin).resolve(), (package/'consumer.py').resolve())

  def test_nested_namespace_discovery_is_explicit_and_never_imports_parents(self):
    name = 't72_unimported_namespace_probe'
    self.assertFalse(any(key == name or key.startswith(name+'.') for key in sys.modules))
    path_before = list(sys.path)
    modules_before = set(sys.modules)
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      first, second = root/'first', root/'second'
      (first/name/'layer'/'deeper').mkdir(parents=True)
      package = second/name/'layer'/'deeper'/'regular'
      package.mkdir(parents=True)
      guard = 'raise AssertionError("metadata resolver imported a subject")\n'
      (package/'__init__.py').write_text(guard, encoding='utf-8')
      (package/'leaf.py').write_text(guard, encoding='utf-8')
      paths = [str(first), str(second)]
      target = name+'.layer.deeper.regular'
      self.assertEqual(Path(preflight.module_location(target+'.leaf', paths)), package/'leaf.py')
      self.assertEqual(Path(preflight.module_location(target, paths)), package/'__init__.py')
      self.assertIsNone(preflight.module_location(target+'.missing', paths))
      self.assertIsNone(preflight.module_location(target+'.leaf.child', paths))
      self.assertIsNone(preflight.module_location(target+'.leaf', [str(first)]))
      table = {'profiles':{'x':{'components':['probe']}},
               'components':{'probe':{'modules':[{'name':target+'.missing'}]}}}
      result = preflight.check(root, 'x', table=table, search_paths=paths)
      self.assertFalse(result['success'])
      self.assertTrue(any(row['code'] == 'module_missing_or_incompatible' for row in result['issues']))
      self.assertFalse(result['native_import_executed'])
    self.assertEqual(sys.path, path_before)
    self.assertEqual(set(sys.modules), modules_before)

  def test_elf_identity_is_parsed_without_loading(self):
    with tempfile.TemporaryDirectory() as temp:
      path = Path(temp)/'native.so'
      ident = b'\x7fELF' + bytes((2, 1, 1, 0, 0)) + bytes(7)
      header = struct.pack('<HHIQQQIHHHHHH', 3, 62, 1, 0, 0, 0, 0, 64, 56, 0, 64, 0, 0)
      path.write_bytes(ident+header)
      meta = preflight.elf_metadata(path)
      self.assertEqual(meta['machine_name'], 'x86_64')
      self.assertEqual(meta['class'], 64)
      path.write_bytes(b'not an ELF')
      with self.assertRaises(ValueError):
        preflight.elf_metadata(path)

  @unittest.skipIf(os.name == 'nt', 'symlink creation requires an unprivileged Windows developer mode')
  def test_relative_aliases_allow_internal_targets_and_reject_escape(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp).resolve()
      (root/'vendor').mkdir()
      (root/'vendor'/'real').mkdir()
      (root/'vendor'/'real'/'file').write_bytes(b'x')
      (root/'vendor'/'alias').symlink_to('real', target_is_directory=True)
      issues = []
      rows = preflight.check_aliases(root, [{'path':'vendor/alias','target':'real'}], issues)
      self.assertFalse(issues)
      self.assertEqual(rows[0]['resolved'], 'vendor/real')
      (root/'escape').symlink_to('../outside')
      preflight.check_aliases(root, [{'path':'escape','target':'../outside'}], issues)
      self.assertTrue(any(item['code'] == 'alias_invalid' for item in issues))

  def test_profile_and_closure_unbound_are_nonzero_contract_results(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      closure = {'profiles': {'x': {'state':'unbound','members':[], 'unresolved':['source missing']}}}
      result = preflight.check_closure(root, closure, 'x')
      self.assertFalse(result['success'])
      codes = {item['code'] for item in result['issues']}
      self.assertIn('profile_unbound', codes)
      self.assertIn('unresolved_requirement', codes)
      self.assertFalse(result['native_import_executed'])

  def test_inventory_requires_exact_hashes_and_complete_binding(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      (root/'artifact.bin').write_bytes(b'bound')
      (root/'inventory.json').write_text(json.dumps({'complete':False,'profile':'x','files':[
        {'path':'artifact.bin','bytes':5,'sha256':preflight.digest(root/'artifact.bin')}]}), encoding='utf-8')
      manifest = {'profiles': {'x': {'state':'bound','runnable':False,'members':[],
                                     'inventory':{'path':'inventory.json','bytes':(root/'inventory.json').stat().st_size,
                                                  'sha256':preflight.digest(root/'inventory.json')}}}}
      result = preflight.check_closure(root, manifest, 'x')
      self.assertFalse(result['success'])
      self.assertTrue(any(item['code'] == 'inventory_invalid' for item in result['issues']))

  def test_qrc_escape_is_reported(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp)
      assets = root/'assets'
      assets.mkdir()
      (assets/'assets.qrc').write_text('<RCC><qresource><file>../../outside.svg</file></qresource></RCC>', encoding='utf-8')
      issues = []
      refs = preflight.resource_references(root, ['assets/assets.qrc'], None, issues)
      self.assertEqual(refs, [])
      self.assertTrue(any(item['code'] == 'qrc_unresolved' for item in issues))

  def test_portable_path_rejects_windows_aliases_and_parent_escape(self):
    for bad in ('../outside', 'C:/Windows/file', r'vendor\alias', '/absolute', 'a//b'):
      with self.subTest(path=bad), self.assertRaises(ValueError):
        preflight.relative_path(bad)

  def test_vision_optional_extra_keeps_core_lock_identity(self):
    import tomllib
    with (ROOT/'pyproject.toml').open('rb') as stream:
      project = tomllib.load(stream)
    with (ROOT/'uv.lock').open('rb') as stream:
      lock = tomllib.load(stream)
    self.assertEqual(project['project']['optional-dependencies']['vision-testing'], ['opencv-python-headless ==4.11.0.86'])
    self.assertFalse(any('opencv' in name for name in project['project']['dependencies']))
    packages = lock['package']
    root = next(row for row in packages if row['name'] == 'openpilot')
    self.assertEqual(root['optional-dependencies']['vision-testing'], [{'name':'opencv-python-headless'}])
    self.assertEqual([row['version'] for row in packages if row['name']=='numpy'], ['2.1.3'])
    vision = next(row for row in packages if row['name']=='opencv-python-headless')
    self.assertTrue(any(row['hash']=='sha256:0e0a27c19dd1f40ddff94976cfe43066fbbe9dfbb2ec1907d66c19caef42a57b' for row in vision['wheels']))

  def test_api_obligations_remain_metadata_without_import(self):
    with tempfile.TemporaryDirectory() as temp:
      root = Path(temp);package=root/'unimported_api';package.mkdir()
      (package/'__init__.py').write_text('raise RuntimeError("must not import")\n',encoding='utf-8')
      table={'profiles':{'x':{'components':['vision']}},'components':{'vision':{'modules':[{'name':'unimported_api','api_obligations':['VideoWriter']}]}}}
      result=preflight.check(root,'x',table=table,search_paths=[str(root)])
      self.assertTrue(result['success'])
      self.assertEqual(result['modules'][0]['api_obligations'],['VideoWriter'])
      self.assertFalse(result['modules'][0]['API_executed'])

  def test_same_owner_resume_rejects_foreign_owner_and_changed_artifact(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temp:
      root=Path(temp);private=root/'private';source=private/'source';(source/'.native').mkdir(parents=True)
      incoming=root/'incoming';(incoming/'tools/verification').mkdir(parents=True);(source/'tools/verification').mkdir(parents=True)
      for base in (source,incoming):(base/'tools/verification/capture.py').write_bytes(b'finite capture input')
      gate={'path':'exact-gate','sha256':'a'*64};capture=candidate.sha(source/'tools/verification/capture.py')
      candidate.new_json(private/'owner.json',{'package':'I0','root':str(private),'owner_token':'original_owner_token','gate':gate,'capture_sha256':capture})
      request=root/'resume.json';candidate.new_json(request,{'kind':'t69_same_owner_environment_resume','task':'t69','root':str(private),'owner_token':'foreign_owner_token'})
      with patch.object(candidate,'PRIVATE_ROOT',private):
        with self.assertRaisesRegex(ValueError,'owner mismatch'):
          candidate.resume_environment(private,'foreign_owner_token',gate,capture,request,root/'manifest',root/'plan')
      original={'artifacts':[{'url':'https://archive.ubuntu.com/original','sha256':'c'*64}],'host_dependencies':{'installed_packages':{}}}
      changed={'artifacts':[{'url':'https://archive.ubuntu.com/changed','sha256':'c'*64}],'host_dependencies':{'installed_packages':{}}}
      candidate.new_json(source/'.native/artifact_plan.json',original)
      candidate.new_json(root/'corrected.json',changed)
      candidate.new_json(root/'manifest.json',{})
      candidate.new_json(source/'.native/snapshot.json',{})
      def identity(path):return {'bytes':path.stat().st_size,'sha256':candidate.sha(path)}
      allowed={'kind':'t69_same_owner_environment_resume','task':'t69','root':str(private),'owner_token':'original_owner_token'}
      for key,path in (('owner',private/'owner.json'),('initial_snapshot',source/'.native/snapshot.json'),
                       ('original_plan',source/'.native/artifact_plan.json'),('source_manifest',root/'manifest.json'),('corrected_plan',root/'corrected.json')):
        allowed[key]=identity(path)
      candidate.new_json(root/'changed.json',allowed)
      with patch.object(candidate,'PRIVATE_ROOT',private),patch.object(candidate,'SOURCE_ROOT',incoming):
        with self.assertRaisesRegex(ValueError,'only change host'):
          candidate.resume_environment(private,'original_owner_token',gate,capture,root/'changed.json',root/'manifest.json',root/'corrected.json')
      self.assertFalse((source/'.native/environment-resume').exists())

  def test_verified_download_reuse_rehashes_bytes_and_retains_original_receipt(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temp:
      root=Path(temp);(root/'downloads').mkdir();artifact=root/'downloads'/'fixed.deb';artifact.write_bytes(b'fixed')
      row={'filename':'fixed.deb','url':'https://archive.ubuntu.com/fixed.deb','version':'1','bytes':5,
           'sha256':preflight.digest(artifact),'license':'fixture','role':'deb-sysroot'}
      receipt=artifact.with_name('fixed.deb.verified.json');candidate.new_json(receipt,{**row,'verified':True})
      before=receipt.read_bytes()
      with patch.object(candidate.urllib.request,'build_opener',side_effect=AssertionError('must not download verified bytes')):
        self.assertEqual(candidate.download(root,row,resume_id='valid'),artifact)
        witness=artifact.with_name('fixed.deb.reuse-valid.json');original=witness.read_bytes()
        self.assertEqual(candidate.download(root,row,resume_id='valid'),artifact)
        self.assertEqual(witness.read_bytes(),original)
        witness.write_text('{}',encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError,'witness differs'):
          candidate.download(root,row,resume_id='valid')
        artifact.write_bytes(b'wrong')
        with self.assertRaisesRegex(RuntimeError,'drift'):
          candidate.download(root,row,resume_id='tampered')
      self.assertEqual(receipt.read_bytes(),before)

  def test_resume_partial_is_preserved_and_retried_under_a_distinct_name(self):
    from tools import native_candidate as candidate
    import io
    class Response(io.BytesIO):
      def geturl(self):return 'https://archive.ubuntu.com/fixed.deb'
    class Opener:
      def open(self,*args,**kwargs):return Response(b'fixed')
    with tempfile.TemporaryDirectory() as temp:
      root=Path(temp);(root/'downloads').mkdir();partial=root/'downloads'/'fixed.deb';partial.write_bytes(b'old')
      row={'filename':'fixed.deb','url':'https://archive.ubuntu.com/fixed.deb','version':'1','bytes':5,
           'sha256':__import__('hashlib').sha256(b'fixed').hexdigest(),'license':'fixture','role':'deb-sysroot'}
      with patch.object(candidate.urllib.request,'build_opener',return_value=Opener()):
        current=candidate.download(root,row,resume_id='retry')
      self.assertEqual(partial.read_bytes(),b'old')
      self.assertNotEqual(current,partial)
      self.assertEqual(current.read_bytes(),b'fixed')

  def test_budget_scan_preserves_old_counts_thresholds_and_nofollow(self):
    from tools import native_candidate as candidate
    def original(root):
      result={'owned_bytes':0,'download_bytes':0}
      for directory,children,names in os.walk(root,followlinks=False):
        children[:]=[name for name in children if not (Path(directory)/name).is_symlink()]
        for name in names:
          path=Path(directory)/name
          if path.is_symlink():continue
          size=path.stat().st_size;result['owned_bytes']+=size
          if preflight.inside(root/'downloads',path) or preflight.inside(root/'wheels',path):result['download_bytes']+=size
      return result
    with tempfile.TemporaryDirectory() as temporary:
      root=Path(temporary)
      for name,data in (('downloads/a',b'12'),('wheels/nested/b',b'345'),('source/c',b'6789'),('source/downloads/d',b'abc')):
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
      if os.name!='nt':
        (root/'downloads/link').symlink_to('../source/c')
        (root/'alias').symlink_to('source',target_is_directory=True)
      expected=original(root)
      self.assertEqual(expected,{'owned_bytes':12,'download_bytes':5})
      with patch.object(candidate,'_checker',side_effect=AssertionError('budget must not repeatedly resolve checker')):
        self.assertEqual(candidate.budgets(root),expected)
        with patch.object(candidate,'TOTAL_LIMIT',11),self.assertRaisesRegex(RuntimeError,'budget exceeded'):candidate.budgets(root)
        with patch.object(candidate,'DOWNLOAD_LIMIT',4),self.assertRaisesRegex(RuntimeError,'budget exceeded'):candidate.budgets(root)
        with patch.object(candidate,'TOTAL_LIMIT',12),patch.object(candidate,'DOWNLOAD_LIMIT',5):self.assertEqual(candidate.budgets(root),expected)

  def test_resume_existing_stage_accepts_exact_before_or_after_without_rewrite(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temporary:
      root=Path(temporary);private=root/'private';source=private/'source';incoming=root/'incoming'
      for base in (source,incoming):(base/'tools/verification').mkdir(parents=True)
      for base in (source,incoming):(base/'tools/verification/capture.py').write_bytes(b'capture')
      (source/'.native').mkdir()
      gate={'path':'gate','sha256':'a'*64};token='original_owner_token';capture=candidate.sha(source/'tools/verification/capture.py')
      candidate.new_json(private/'owner.json',{'package':'I0','root':str(private),'owner_token':token,'gate':gate,'capture_sha256':capture})
      plan={'artifacts':[],'host_dependencies':{'installed_packages':{}}}
      for path,value in ((source/'.native/artifact_plan.json',plan),(source/'.native/snapshot.json',{}),(root/'plan.json',plan),(root/'manifest.json',{})):candidate.new_json(path,value)
      updates=[]
      for name in ('tools/native_candidate.py','tools/runtime_preflight.py','tools/tests/test_runtime_preflight.py'):
        old,new=source/name,incoming/name;old.parent.mkdir(parents=True,exist_ok=True);new.parent.mkdir(parents=True,exist_ok=True)
        old.write_bytes(b'before');new.write_bytes(b'after')
        updates.append({'path':name,'preimage_sha256':candidate.sha(old),'sha256':candidate.sha(new),'bytes':5})
      request={'kind':'t69_same_owner_environment_resume','task':'t69','root':str(private),'owner_token':token,'resume_id':'bounded','tool_updates':updates}
      for key,path in (('owner',private/'owner.json'),('initial_snapshot',source/'.native/snapshot.json'),('original_plan',source/'.native/artifact_plan.json'),('source_manifest',root/'manifest.json'),('corrected_plan',root/'plan.json')):
        request[key]={'bytes':path.stat().st_size,'sha256':candidate.sha(path)}
      candidate.new_json(root/'request.json',request)
      with patch.object(candidate,'PRIVATE_ROOT',private),patch.object(candidate,'SOURCE_ROOT',incoming),patch.object(candidate,'active_environment_controllers',return_value=[]):
        path=candidate.resume_environment(private,token,gate,capture,root/'request.json',root/'manifest.json',root/'plan.json')
        stage=path.parent;before={p.relative_to(stage).as_posix():p.read_bytes() for p in stage.rglob('*') if p.is_file()}
        candidate.resume_environment(private,token,gate,capture,root/'request.json',root/'manifest.json',root/'plan.json')
        self.assertEqual(before,{p.relative_to(stage).as_posix():p.read_bytes() for p in stage.rglob('*') if p.is_file()})
        # A witnessed partly published batch may finish, but an unbound third
        # hash is rejected before another target changes.
        target=source/updates[0]['path'];target.write_bytes(b'before')
        candidate.resume_environment(private,token,gate,capture,root/'request.json',root/'manifest.json',root/'plan.json')
        self.assertEqual(target.read_bytes(),b'after')
        target.write_bytes(b'other')
        with self.assertRaisesRegex(ValueError,'input drift'):
          candidate.resume_environment(private,token,gate,capture,root/'request.json',root/'manifest.json',root/'plan.json')

  def test_verified_previous_partial_can_resume_without_overwriting_old_files(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temporary:
      root=Path(temporary);(root/'downloads').mkdir();old=root/'downloads/item';old.write_bytes(b'')
      artifact=old.with_name('item.resume-prior');artifact.write_bytes(b'fixed')
      row={'filename':'item','url':'https://archive.ubuntu.com/item','version':'1','bytes':5,'sha256':candidate.sha(artifact),'license':'fixture','role':'deb-sysroot'}
      candidate.new_json(artifact.with_name(artifact.name+'.verified.json'),{**row,'verified':True})
      with patch.object(candidate.urllib.request,'build_opener',side_effect=AssertionError('no network')):
        self.assertEqual(candidate.download(root,row,resume_id='new',prior_resume_ids=('prior',)),artifact)
      self.assertEqual(old.read_bytes(),b'')
      self.assertEqual(artifact.read_bytes(),b'fixed')

  def test_offline_dispatch_preserves_business_aliases_and_checks_capture_executable(self):
    from tools import native_candidate as candidate
    for name in ('/root/op_native_candidate/t31_v1/venv/bin/python','/root/op_native_candidate/t31_v1/bin/capnpc','/root/op_native_candidate/t31_v1/bin/clang++'):
      argv=[name,'--finite']
      def resolve(path,strict=False):return Path('/actual/business') if path==Path(name) else path
      with patch.object(Path,'resolve',resolve),patch.object(Path,'is_symlink',return_value=False),patch.object(Path,'is_file',return_value=True):
        actual,identity=candidate.child_dispatch(argv,True)
      self.assertEqual(actual,['/usr/bin/unshare','--net','--',*argv])
      self.assertEqual(identity,Path('/actual/business'))
    with patch.object(Path,'resolve',lambda path,strict=False:path),patch.object(Path,'is_symlink',return_value=True),self.assertRaisesRegex(ValueError,'regular executable'):
      candidate.child_dispatch(['/actual/business'],True)

  def test_existing_unpacked_members_are_checked_against_the_verified_archive(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temp:
      root=Path(temp);archive=root/'input.zip';destination=root/'unpacked'
      with zipfile.ZipFile(archive,'x') as bundle:bundle.writestr('tool/member',b'original')
      candidate.unpack(archive,destination)
      self.assertEqual(len(candidate.verify_unpacked(archive,destination)['files']),1)
      (destination/'tool/member').write_bytes(b'changed')
      with self.assertRaisesRegex(RuntimeError,'differs'):
        candidate.verify_unpacked(archive,destination)

  def test_t72_overlay_authorization_and_entire_batch_reject_before_publish(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temporary:
      root=Path(temporary);incoming=root/'incoming';private=root/'private'
      for base in (incoming,private/'source',private/'build'):base.mkdir(parents=True)
      candidate.new_json(private/'owner.json',{'owner_token':'test_only'})
      for name in ('first','second'):
        (incoming/name).write_bytes(b'after');(private/'source'/name).write_bytes(b'before')
      rows=[{'path':name,'bytes':5,'sha256':candidate.sha(incoming/name),
             'preimage_sha256':candidate.sha(private/'source'/name)} for name in ('first','second')]
      manifest={'gate':'captain_authorized_t72_native_delta','task_id':'t72','authorized':True,'files':rows}
      with self.assertRaisesRegex(ValueError,'explicit t72'):
        candidate.overlay(private,incoming,manifest)
      self.assertEqual((private/'source/first').read_bytes(),b'before')
      assignment={'task_id':'t72','authorized':True,'delta_contract_sha256':'8d4f189f2573d5c06dbef11aa4e46fad9473b621406757c5aa0269fcfd7ab75e'}
      (private/'source/second').write_bytes(b'drift')
      with self.assertRaisesRegex(RuntimeError,'preimage drift'):
        candidate.overlay(private,incoming,manifest,assignment)
      self.assertEqual((private/'source/first').read_bytes(),b'before')
      (private/'source/second').write_bytes(b'before')
      candidate.overlay(private,incoming,manifest,assignment)
      self.assertEqual([(private/'source'/name).read_bytes() for name in ('first','second')],[b'after',b'after'])
      receipts=list((private/'build').glob('overlay_*/receipt.json'))
      self.assertEqual(len(receipts),1)
      self.assertEqual(json.loads(receipts[0].read_bytes())['authorization_category'],manifest['gate'])

  @unittest.skipIf(os.name == 'nt', 'generated native alias is Linux-only')
  def test_t72_generated_alias_is_separate_pinned_and_fails_on_target_drift(self):
    with tempfile.TemporaryDirectory() as temporary:
      root=Path(temporary).resolve();base=root/'vendor';base.mkdir()
      target=base/'fixed.so.3.1'
      header=b'\x7fELF'+bytes((2,1,1,0,0))+bytes(7)+struct.pack('<HHIQQQIHHHHHH',3,62,1,0,0,0,0,64,56,0,64,0,0)
      target.write_bytes(header);link=base/'fixed.so';link.symlink_to('fixed.so.3.1')
      row={'path':'vendor/fixed.so','target':'fixed.so.3.1','target_bytes':len(header),
           'target_sha256':preflight.digest(target),'elf_machine':62,'elf_class':64}
      with patch.object(preflight,'MPC_GENERATED_ALIAS',row):
        issues=[];self.assertEqual(len(preflight.check_generated_aliases(root,[row],issues,required=True)),1)
        self.assertFalse(issues)
        issues=[];preflight.check_generated_aliases(root,[],issues,required=True)
        self.assertEqual(issues[0]['code'],'generated_alias_missing_or_unbound')
        target.write_bytes(header+b'drift');issues=[]
        preflight.check_generated_aliases(root,[row],issues,required=True)
        self.assertIn('identity drift',issues[0]['detail'])
        target.write_bytes(header);link.unlink();link.symlink_to('../outside');issues=[]
        preflight.check_generated_aliases(root,[row],issues,required=True)
        self.assertTrue(issues)
        link.unlink();target.unlink();target.symlink_to('../outside');link.symlink_to('fixed.so.3.1');issues=[]
        preflight.check_generated_aliases(root,[row],issues,required=True)
        self.assertIn('regular',issues[0]['detail'])

  @unittest.skipIf(os.name == 'nt', 'no-follow directory-fd publication is Linux-only')
  def test_t72_mpc_alias_publication_needs_owner_preimage_and_never_overwrites(self):
    from tools import native_candidate as candidate
    with tempfile.TemporaryDirectory() as temporary:
      root=Path(temporary).resolve();source=root/'source';base=source/'third_party/acados/x86_64/lib';base.mkdir(parents=True)
      meta=source/'.native';meta.mkdir();(source/'tools').mkdir()
      (root/'owner.json').write_text(json.dumps({'package':'I0','root':str(root),'owner_token':'owned_token'}))
      (source/'tools/native_candidate.py').write_bytes(b'generator')
      (meta/'t72_build_environment.py').write_bytes(b'helper')
      raw=b'\x7fELF'+bytes((2,1,1,0,0))+bytes(7)+struct.pack('<HHIQQQIHHHHHH',3,62,1,0,0,0,0,64,56,0,64,0,0)
      target=base/'libqpOASES_e.so.3.1';target.write_bytes(raw)
      row={**candidate.MPC_LINK,'target_bytes':len(raw),'target_sha256':candidate.sha(target)}
      (meta/'snapshot.json').write_text(json.dumps({'files':[{'path':row['path'].rsplit('/',1)[0]+'/'+row['target'],
                                                            'bytes':len(raw),'sha256':candidate.sha(target)}]}))
      ids={'owner_sha256':candidate.sha(root/'owner.json'),'snapshot_sha256':candidate.sha(meta/'snapshot.json'),
           'helper_sha256':candidate.sha(meta/'t72_build_environment.py'),'generator_sha256':candidate.sha(source/'tools/native_candidate.py')}
      preimage=root/'preimage.json';binding=root/'binding.json'
      preimage.write_text(json.dumps({'task_id':'t72','alias':row,'exists':False,'identities':ids,
                                     'root_identity':{'path':str(root),'device':root.stat().st_dev,'inode':root.stat().st_ino}}))
      link=base/'libqpOASES_e.so'
      with patch.object(candidate,'PRIVATE_ROOT',root),patch.object(candidate,'MPC_LINK',row),\
           patch.object(candidate,'MPC_SNAPSHOT_SHA',ids['snapshot_sha256']),patch.object(candidate,'BUILD_HELPER_SHA',ids['helper_sha256']),\
           patch.object(candidate._checker(),'MPC_GENERATED_ALIAS',row):
        with self.assertRaisesRegex(ValueError,'owner mismatch'):
          candidate.prepare_mpc_link(root,'foreign_token',preimage_path=preimage,binding_path=binding)
        self.assertFalse(link.exists())
        link.write_bytes(b'do not replace')
        with self.assertRaises((FileNotFoundError,ValueError)):
          candidate.prepare_mpc_link(root,'owned_token',preimage_path=preimage,binding_path=binding)
        self.assertEqual(link.read_bytes(),b'do not replace');link.unlink()
        self.assertEqual(candidate.prepare_mpc_link(root,'owned_token',preimage_path=preimage,binding_path=binding),row)
        self.assertEqual(os.readlink(link),row['target']);self.assertEqual(target.read_bytes(),raw)
        with self.assertRaises(FileNotFoundError):
          candidate.prepare_mpc_link(root,'owned_token',preimage_path=preimage,binding_path=binding)
        binding.write_text(json.dumps({'task_id':'t72','generated_alias':row,'identities':ids,'status':'passed'}))
        self.assertEqual(candidate.prepare_mpc_link(root,'owned_token',preimage_path=preimage,binding_path=binding),row)
        target.write_bytes(raw+b'drift')
        with self.assertRaisesRegex(ValueError,'size/SHA drift'):
          candidate.prepare_mpc_link(root,'owned_token',preimage_path=preimage,binding_path=binding)
        self.assertEqual(os.readlink(link),row['target'])


if __name__ == '__main__':
  unittest.main()
