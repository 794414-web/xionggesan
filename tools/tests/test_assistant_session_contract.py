"""Behavior checks for exact assistant payloads, clocks and real owned UDP lifecycle."""
from http.server import ThreadingHTTPServer
from contextlib import ExitStack
from pathlib import Path
import urllib.request
import zipfile
import ast
import hashlib
import importlib.util
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
WS=ROOT.parents[1]
sys.path.insert(0,str(ROOT))
from openpilot.selfdrive.experience.assistant.protocol import PacketRejected, decode_packet, status_reply_bytes
from openpilot.selfdrive.experience.assistant.status import AssistantStatus
from openpilot.selfdrive.experience.assistant.session import AssistantSession
from openpilot.selfdrive.experience.assistant.diagnostics import SnapshotWriter, diagnose_snapshot
from openpilot.selfdrive.experience.ui.assistant_status import diagnostic_json, render_assistant_status
from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.navigation.replay import read_capture, replay_capture
from openpilot.selfdrive.experience.navigation.tbt import parse_tbt

FIXTURES=WS/'OP体验升级_20261212/experience/fixtures'

def fixture(name):return (FIXTURES/(name+'.json')).read_bytes()
def payload(value):return json.dumps(value,separators=(',',':'),allow_nan=False).encode()

def production_methods(relative,class_name,names,**dependencies):
  path=ROOT/relative;tree=ast.parse(path.read_bytes())
  owner=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name==class_name)
  methods=[node for node in owner.body if isinstance(node,ast.FunctionDef) and node.name in names]
  if {node.name for node in methods}!=set(names):raise AssertionError('missing production methods')
  namespace=dict(dependencies)
  module=ast.Module(body=[ast.ClassDef(name=class_name,bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[])
  exec(compile(ast.fix_missing_locations(module),str(path),'exec'),namespace)
  return namespace[class_name]


def wait_for(predicate,timeout=1.5):
  deadline=time.monotonic()+timeout
  while time.monotonic()<deadline:
    if predicate():return True
    threading.Event().wait(.005)
  return bool(predicate())


class ProtocolTests(unittest.TestCase):
  def test_exact_captured_payloads_decode_by_role_without_source_time_invention(self):
    manifest=json.loads((FIXTURES/'manifest.json').read_text(encoding='utf-8'))
    for name in ('heartbeat','lane','status','discovery'):
      raw=fixture(name)
      self.assertEqual(hashlib.sha256(raw).hexdigest(),manifest['fixtures'][name]['sha256'])
      packet=decode_packet(name,raw)
      self.assertEqual(packet.role,name)
      self.assertIsNone(packet.source_kind_override)
    self.assertEqual(decode_packet('lane',fixture('lane')).summary['content_origin'],'unverified')

  def test_malformed_duplicates_pair_arrays_nonfinite_and_commands_are_rejected(self):
    malformed=[b'',b'{',b'[]',b'[["resp","heartbeat"]]',
      b'{"resp":"heartbeat","resp":"heartbeat"}',b'{"x":NaN}',b'\xff',b'x'*16385]
    for raw in malformed:
      with self.subTest(raw=raw[:30]),self.assertRaises(PacketRejected):decode_packet('heartbeat',raw)
    for role in ('heartbeat','lane','navigation','status'):
      for key in ('cmd','ctrl','carrotCmd','blinker','echo_cmd'):
        with self.subTest(role=role,key=key),self.assertRaises(PacketRejected):
          decode_packet(role,payload({key:'TURN','resp':'heartbeat','device':'overtake','ip':'127.0.0.1','port':4210}))
    with self.assertRaisesRegex(PacketRejected,'synthetic_sr_not_supported'):
      decode_packet('navigation',fixture('synthetic_sr'))

  def test_tbt_keeps_raw_limit_unknown_datum_and_rejects_time_control_and_incomplete_position(self):
    raw=json.loads(fixture('synthetic_tbt'))
    parsed=parse_tbt(raw)
    self.assertEqual((parsed.distance_to_turn_m,parsed.turn_type,parsed.road_limit_raw),(200,12,60))
    self.assertEqual(parsed.datum,'unknown')
    self.assertFalse(parsed.source_time_available)
    for extra in ({'epochTime':123},{'carrotCmd':'TURN'},{'nTBTDist':float('inf')},{'vpPosPointLon':200}):
      with self.subTest(extra=extra),self.assertRaises(PacketRejected):parse_tbt({**raw,**extra})
    incomplete=dict(raw);incomplete.pop('vpPosPointLon')
    with self.assertRaises(PacketRejected):parse_tbt(incomplete)

  def test_observer_content_origin_cannot_upgrade_marked_replay_or_synthetic(self):
    for label,expected in (('synthetic','synthetic'),('模拟数据','synthetic'),('historical_replay','historical_replay'),('replay','historical_replay')):
      state=AssistantStatus(epoch_id='origin',source_kind='app_native')
      raw=json.loads(fixture('synthetic_tbt'));raw['source']=label
      self.assertIsNotNone(state.observe('navigation',payload(raw),'app'))
      self.assertEqual(state.snapshot()['layers']['navigation']['stamp']['source_kind'],expected)
      self.assertIsNone(state.snapshot()['layers']['navigation']['stamp']['source_time_ns'])

  def test_status_reply_is_a_finite_read_only_whitelist_not_arbitrary_forwarding(self):
    self.assertEqual(json.loads(status_reply_bytes({'device':'op','IsOnroad':False,'engaged':False})),
                     {'device':'op','IsOnroad':False,'engaged':False})
    for extra in ({'cmd':'TURN'},{'token':'secret'},{'IsOnroad':1},{'engaged':'false'}):
      with self.subTest(extra=extra),self.assertRaises(PacketRejected):
        status_reply_bytes({'device':'op','IsOnroad':False,'engaged':False,**extra})


class StatusTests(unittest.TestCase):
  def setUp(self):
    self.now=[10_000_000_000]
    self.state=AssistantStatus(clock_ns=lambda:self.now[0],epoch_id='run1',source_kind='historical_replay')

  def stamp(self,source=9_900_000_000,sequence=1,epoch='run1',domain='monotonic'):
    return SourceStamp('source1','historical_replay',domain,source,None,sequence,epoch)

  def test_receipt_freshness_cannot_certify_legacy_source_time_or_real_vehicle_lane(self):
    self.assertIsNotNone(self.state.observe('heartbeat',fixture('heartbeat'),'peer'))
    snap=self.state.snapshot()['layers']['heartbeat']
    self.assertEqual(snap['transport'],'fresh')
    self.assertFalse(snap['source_valid'])
    self.assertIsNone(snap['stamp']['source_time_ns'])
    self.assertEqual(snap['reason'],'producer_time_missing')
    self.now[0]+=1_000_000_000
    self.state.observe('heartbeat',fixture('heartbeat'),'peer')
    snap=self.state.snapshot()['layers']['heartbeat']
    self.assertEqual(snap['accepted'],2,'unsequenced heartbeat is receipt evidence only')
    self.assertFalse(snap['source_valid'])

  def test_duplicate_regression_stale_future_wrong_clock_and_epoch_never_renew_watermark(self):
    raw=fixture('heartbeat')
    self.assertIsNotNone(self.state.observe('heartbeat',raw,'peer',self.stamp()))
    before=self.state.snapshot()['layers']['heartbeat']['last_received_mono_ns']
    bad=[self.stamp(),self.stamp(sequence=0),self.stamp(source=10_100_000_000,sequence=2),
         self.stamp(source=8_000_000_000,sequence=2),self.stamp(sequence=2,domain='wall'),
         self.stamp(sequence=2,epoch='old'),self.stamp(source=9_800_000_000,sequence=2)]
    for stamp in bad:
      self.now[0]+=1_000_000
      self.assertIsNone(self.state.observe('heartbeat',raw,'peer',stamp))
      self.assertEqual(self.state.snapshot()['layers']['heartbeat']['last_received_mono_ns'],before)
    self.assertEqual(self.state.snapshot()['layers']['heartbeat']['accepted'],1)

  def test_polling_is_readonly_stale_is_unknown_and_snapshot_has_no_mutable_alias(self):
    self.state.observe('status',fixture('status'),'op',self.stamp())
    a=self.state.snapshot()
    b=self.state.snapshot()
    self.assertEqual(a,b)
    a['layers']['status']['summary']['engaged']=True
    self.assertFalse(self.state.snapshot()['layers']['status']['summary']['engaged'])
    self.now[0]+=2_000_000_000
    expired=self.state.snapshot()['layers']['status']
    self.assertEqual(expired['transport'],'stale')
    self.assertFalse(expired['source_valid'])
    self.assertIsNone(expired['summary'])

  def test_configuration_success_is_independent_from_heartbeat_status_and_navigation(self):
    self.state.configuration_result(289,self.stamp())
    snap=self.state.snapshot()
    self.assertEqual(snap['layers']['configuration']['summary']['item_count'],289)
    for layer in ('heartbeat','status','navigation','lane'):
      self.assertEqual(snap['layers'][layer]['transport'],'unseen')
    self.assertEqual(snap['layers']['navigation']['reason'],'navigation_producer_missing')

  def test_source_capacity_and_stopped_session_do_not_create_unbounded_state(self):
    state=AssistantStatus(clock_ns=lambda:self.now[0],max_sources=2)
    for peer in ('a','b'):self.assertIsNotNone(state.observe('heartbeat',fixture('heartbeat'),peer))
    self.assertIsNone(state.observe('heartbeat',fixture('heartbeat'),'c'))
    self.assertEqual(state.snapshot()['layers']['heartbeat']['dropped']['source_capacity'],1)
    state.stop();self.assertIsNone(state.observe('heartbeat',fixture('heartbeat'),'a'))
    self.assertEqual(state.snapshot()['layers']['heartbeat']['transport'],'stopped')


class CaptureTests(unittest.TestCase):
  def test_original_sll_capture_replay_keeps_provenance_and_reports_absent_tbt(self):
    path=WS/'MuMu_OP助手联调_20261212/android_op_heartbeat_status.pcap'
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    state=AssistantStatus(source_kind='historical_replay')
    result=replay_capture(path,state)
    self.assertEqual(result['complete_records'],118)
    self.assertTrue(result['complete'])
    self.assertFalse(result['navigation_present_in_this_capture'])
    self.assertEqual(state.snapshot()['layers']['status']['accepted'],11)
    self.assertEqual(state.snapshot()['layers']['status']['stamp']['source_kind'],'historical_replay')
    self.assertFalse(state.snapshot()['layers']['status']['source_valid'])
    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)

  def test_truncated_final_record_is_a_visible_gap_not_another_complete_packet(self):
    original=WS/'MuMu_OP助手联调_20261212/android_op_native_final.pcap'
    raw=original.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
      path=Path(tmp)/'truncated.pcap';path.write_bytes(raw[:-7])
      packets,result=read_capture(path)
      self.assertFalse(result['complete'])
      self.assertEqual(result['complete_records'],87)
      self.assertEqual(result['parse_gaps'][0]['reason'],'truncated_packet_body')
      self.assertEqual(len(packets),87)


class DiagnosticsTests(unittest.TestCase):
  def test_atomic_single_writer_age_caps_restart_residual_and_readonly_render(self):
    now=[5_000_000_000];boot='fixture-boot-id'
    state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='status1',source_kind='app_native')
    stamp=SourceStamp('mumu-app','app_native','monotonic',now[0],None,7,'status1')
    state.observe('status',fixture('status'),'loopback-app',stamp)
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
      root=Path(temporary);path=root/'transport.json';navigation=root/'navigation.json'
      writer=stack.enter_context(SnapshotWriter(path,'transport',clock_ns=lambda:now[0],boot_id=boot))
      twin=stack.enter_context(SnapshotWriter(path,'transport',clock_ns=lambda:now[0],boot_id=boot))
      self.assertTrue(writer.publish(state,force=True));first=json.loads(path.read_text())
      self.assertEqual(first['sequence'],1);self.assertEqual(first['clock_domain'],'monotonic')
      self.assertIsNone(first['source_time_ns']);self.assertEqual(first['boot_id'],boot)
      original=path.read_bytes();mtime=path.stat().st_mtime_ns
      self.assertFalse(twin.publish(state,force=True),'advisory lock permits only one writer')
      self.assertIsNotNone(twin.last_error)
      now[0]+=500_000_000
      self.assertFalse(writer.publish(state),'physical writes are capped at1Hz')
      self.assertFalse(writer.publish(state,force=True),'force cannot bypass the physical write cap')
      self.assertEqual(writer.sequence,1)
      self.assertEqual(path.read_bytes(),original);self.assertEqual(path.stat().st_mtime_ns,mtime)
      body=json.loads(diagnostic_json(path,navigation,now[0],boot))
      page=render_assistant_status(path,navigation,now[0],boot)
      self.assertTrue(body['read_only']);self.assertIn('TBT',page);self.assertIn('diagnostics_not_started',page)
      layer=body['transport']['layers']['status']
      self.assertTrue(layer['source_valid']);self.assertEqual(layer['source_kind'],'app_native')
      self.assertEqual(path.read_bytes(),original);self.assertEqual(path.stat().st_mtime_ns,mtime)
      now[0]+=5_100_000_000
      expired=json.loads(diagnostic_json(path,navigation,now[0],boot))
      self.assertEqual(expired['transport']['state'],'unknown')
      self.assertEqual(expired['transport']['layers']['status']['reason'],'diagnostics_stale_or_clock_unknown')
      writer.close()
      self.assertTrue(twin.publish(state,force=True),'released lock permits next owner')
      second=json.loads(path.read_text())
      self.assertNotEqual(first['writer_epoch'],second['writer_epoch'])
      self.assertEqual(second['sequence'],1)
      self.assertEqual(diagnose_snapshot(path,navigation,now[0],boot)['transport']['sequence'],1)

  def test_snapshot_sequence_conflicts_cannot_rewind_reader_watermark_or_packet_age(self):
    now=[10_000_000_000];boot='sequence-test'
    state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='source-e',source_kind='app_native')
    state.observe('status',fixture('status'),'op',SourceStamp('op','app_native','monotonic',now[0],None,1,'source-e'))
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
      path=Path(temporary)/'transport.json'
      writer=stack.enter_context(SnapshotWriter(path,'transport',clock_ns=lambda:now[0],boot_id=boot))
      self.assertTrue(writer.publish(state));first=path.read_bytes()
      self.assertEqual(diagnose_snapshot(path,path,now[0],boot)['transport']['sequence'],1)
      now[0]+=1_000_000_000;self.assertTrue(writer.publish(state));second=path.read_bytes()
      self.assertEqual(diagnose_snapshot(path,path,now[0],boot)['transport']['sequence'],2)
      path.write_bytes(first)
      self.assertEqual(diagnose_snapshot(path,path,now[0],boot)['transport']['reason'],'diagnostics_sequence_regressed')
      path.write_bytes(second)
      same=diagnose_snapshot(path,path,now[0],boot)['transport']
      self.assertEqual(same['sequence'],2);self.assertEqual(same['layers']['status']['receipt_age_s'],1)
      conflict=json.loads(second);conflict['snapshot']['layers']['status']['accepted']=999
      path.write_text(json.dumps(conflict),encoding='utf-8')
      self.assertEqual(diagnose_snapshot(path,path,now[0],boot)['transport']['reason'],'diagnostics_sequence_regressed')
      path.write_bytes(second);writer.close();now[0]+=1_000_000_000
      new_writer=stack.enter_context(SnapshotWriter(path,'transport',clock_ns=lambda:now[0],boot_id=boot))
      new_state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='restart',source_kind='app_native')
      self.assertTrue(new_writer.publish(new_state))
      after=diagnose_snapshot(path,path,now[0],boot)['transport']
      self.assertNotEqual(after['writer_epoch'],same['writer_epoch']);self.assertEqual(after['sequence'],1)
      self.assertEqual(after['layers']['status']['accepted'],0)
      self.assertEqual(after['layers']['status']['transport'],'unseen')
      path.write_bytes(second)
      self.assertEqual(diagnose_snapshot(path,path,now[0],boot)['transport']['reason'],'diagnostics_sequence_regressed')

  def test_publish_exception_preserves_previous_file_and_releases_temporary_files(self):
    now=[10_000_000_000];state=AssistantStatus(clock_ns=lambda:now[0])
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
      path=Path(temporary)/'transport.json'
      writer=stack.enter_context(SnapshotWriter(path,'transport',clock_ns=lambda:now[0],boot_id='boot'))
      self.assertTrue(writer.publish(state));before=path.read_bytes();now[0]+=1_000_000_000
      with patch('openpilot.selfdrive.experience.assistant.diagnostics.os.replace',side_effect=OSError('injected replace failure')):
        self.assertFalse(writer.publish(state))
      self.assertEqual(path.read_bytes(),before);self.assertEqual(writer.sequence,1)
      self.assertEqual(sorted(p.name for p in Path(temporary).iterdir()),['transport.json','transport.json.lock'])
      now[0]+=1_000_000_000;self.assertTrue(writer.publish(state));self.assertEqual(writer.sequence,2)

  def test_source_valid_is_only_source_clock_contract_and_synthetic_stays_synthetic(self):
    now=[9_000_000_000];state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='e1',source_kind='app_native')
    stamp=SourceStamp('source','app_native','monotonic',now[0],None,1,'e1')
    state.observe('status',fixture('status'),'peer',stamp);state.stop()
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
      path=Path(temporary)/'transport.json'
      writer=stack.enter_context(SnapshotWriter(path,'transport',clock_ns=lambda:now[0],boot_id='boot'))
      self.assertTrue(writer.publish(state,force=True))
      layer=diagnose_snapshot(path,path,now[0],'boot')['transport']['layers']['status']
      self.assertEqual(layer['transport'],'stopped');self.assertTrue(layer['source_valid'])
      replay=AssistantStatus(clock_ns=lambda:now[0],epoch_id='e2',source_kind='historical_replay')
      replay.observe('navigation',fixture('synthetic_tbt'),'pcap',SourceStamp('capture','historical_replay','monotonic',None,None,None,'e2'))
      nav_path=Path(temporary)/'navigation.json'
      nav_writer=stack.enter_context(SnapshotWriter(nav_path,'navigation',clock_ns=lambda:now[0],boot_id='boot'))
      self.assertTrue(nav_writer.publish(replay,force=True))
      diagnostic=diagnose_snapshot(path,nav_path,now[0],'boot')
      self.assertEqual(diagnostic['navigation']['layers']['navigation']['source_kind'],'synthetic')
      self.assertFalse(diagnostic['navigation']['layers']['navigation']['source_valid'])
      self.assertNotEqual(diagnostic['navigation']['layers']['navigation']['source_kind'],'app_native')
      wrong_boot=diagnose_snapshot(path,path,now[0],'other-boot')
      self.assertEqual(wrong_boot['transport']['state'],'unknown')
      self.assertFalse(wrong_boot['transport']['layers']['status']['source_valid'])

  def test_snapshot_whitelist_hides_raw_ip_token_coordinates_and_road_name(self):
    state=AssistantStatus(epoch_id='safe',source_kind='app_native')
    raw=payload({'device':'op','IsOnroad':False,'engaged':False,'ip':'192.0.2.8','token':'secret-token',
      'vpPosPointLat':31.2,'szPosRoadName':'secret road'})
    state.observe('status',raw,'192.0.2.8:7705',SourceStamp('192.0.2.8','app_native','monotonic',time.monotonic_ns(),None,None,state.epoch_id))
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
      path=Path(temporary)/'transport.json';writer=stack.enter_context(SnapshotWriter(path,'transport'))
      self.assertTrue(writer.publish(state,force=True));data=path.read_text(encoding='utf-8')
      for secret in ('192.0.2.8','secret-token','31.2','secret road','vpPosPointLat','szPosRoadName'):
        self.assertNotIn(secret,data)
      self.assertIn('IsOnroad',data)

  def test_diagnostic_reader_unknowns_bad_clock_symlink_and_nonfinite_writer(self):
    with tempfile.TemporaryDirectory() as temporary:
      path=Path(temporary)/'not-json';path.write_bytes(b'{broken')
      self.assertEqual(diagnose_snapshot(path,path,now_ns=100,boot_id='boot')['transport']['reason'],'diagnostics_unreadable_or_incompatible')
      path.write_bytes(b'{"version":1,"kind":"navigation","owner":"wrong","written_mono_ns":50,"snapshot":{"layers":{}}}')
      self.assertEqual(diagnose_snapshot(path,path,now_ns=100,boot_id='boot')['transport']['reason'],'diagnostics_unreadable_or_incompatible')
      bad_writer=SnapshotWriter(path,'transport',clock_ns=lambda:float('nan'),boot_id='boot')
      self.assertFalse(bad_writer.publish(AssistantStatus(),force=True));self.assertEqual(bad_writer.last_error,'invalid_writer_clock')
      state=AssistantStatus(clock_ns=lambda:100,epoch_id='bad-origin')
      state.observe('status',fixture('status'),'fixture')
      with SnapshotWriter(path,'transport',clock_ns=lambda:100,boot_id='boot') as writer:
        self.assertTrue(writer.publish(state))
      malformed=json.loads(path.read_bytes());malformed['snapshot']['layers']['status']['stamp']['source_kind']=[]
      path.write_text(json.dumps(malformed),encoding='utf-8')
      self.assertEqual(diagnose_snapshot(path,path,now_ns=100,boot_id='boot')['transport']['layers']['status']['source_kind'],'unknown')
      link=Path(temporary)/'link.json'
      try:link.symlink_to(path)
      except (OSError,NotImplementedError):return
      self.assertEqual(diagnose_snapshot(link,link,now_ns=100,boot_id='boot')['transport']['reason'],'diagnostics_unreadable_or_incompatible')

  def test_cfif_ephemeral_readonly_routes_never_call_params_or_renew_snapshots(self):
    now=[time.monotonic_ns()];boot='http-test-boot'
    state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='http-session',source_kind='app_native')
    state.observe('status',fixture('status'),'fixture',SourceStamp('app','app_native','monotonic',now[0],None,1,'http-session'))
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
      root=Path(temporary);transport=root/'transport.json';navigation=root/'navigation.json'
      transport_writer=stack.enter_context(SnapshotWriter(transport,'transport',clock_ns=lambda:now[0],boot_id=boot))
      navigation_state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='nav-session',source_kind='unknown')
      nav_writer=stack.enter_context(SnapshotWriter(navigation,'navigation',clock_ns=lambda:now[0],boot_id=boot))
      self.assertTrue(transport_writer.publish(state,force=True));self.assertTrue(nav_writer.publish(navigation_state,force=True))
      transport_bytes=transport.read_bytes();transport_mtime=transport.stat().st_mtime_ns
      spec=importlib.util.spec_from_file_location('cfif_t5_readonly_test',ROOT/'selfdrive/carrot/cfif.py')
      module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
      module.ASSISTANT_TRANSPORT_PATH=transport;module.ASSISTANT_NAVIGATION_PATH=navigation
      stack.enter_context(patch('openpilot.selfdrive.experience.assistant.diagnostics.boot_identity',return_value=boot))
      def forbidden_params(*_args,**_kwargs):raise AssertionError('read-only diagnostics must never call read_param')
      module.read_param=forbidden_params
      server=ThreadingHTTPServer(('127.0.0.1',0),module.Handler)
      worker=threading.Thread(target=server.serve_forever,daemon=True);worker.start()
      base='http://127.0.0.1:%d'%server.server_port
      try:
        with urllib.request.urlopen(base+'/api/assistant/status') as response:
          body=json.loads(response.read())
          self.assertEqual(response.status,200);self.assertEqual(response.headers['Cache-Control'],'no-store')
        self.assertTrue(body['read_only']);self.assertEqual(body['transport']['layers']['status']['source_kind'],'app_native')
        with urllib.request.urlopen(base+'/assistant-status') as response:
          page=response.read().decode('utf-8')
          self.assertEqual(response.status,200);self.assertIn('缺少导航生产者',page);self.assertIn('TBT',page)
        try:urllib.request.urlopen(base+'/api/assistant/status?write=1')
        except Exception as exc:self.assertIn('400',str(exc))
        else:self.fail('read-only diagnostic query must reject query strings')
        self.assertEqual(transport.read_bytes(),transport_bytes);self.assertEqual(transport.stat().st_mtime_ns,transport_mtime)
      finally:
        server.shutdown();server.server_close();worker.join(2)

  def test_html_escapes_dynamic_text_and_shows_layer_reasons(self):
    with tempfile.TemporaryDirectory() as temporary:
      path=Path(temporary)/'absent';page=render_assistant_status(path,path,now_ns=100,boot_id='boot')
      self.assertIn('<!doctype html>',page);self.assertIn('diagnostics_not_started',page)
      self.assertIn('native地图显示key不决定助手TBT',page)


class ProductionObserverTests(unittest.TestCase):
  def test_amap_observer_exception_preserves_original_command_dispatch(self):
    events=[]
    class BrokenWriter:
      def publish(self,*_args,**_kwargs):raise OSError('diagnostics storage unavailable')
    cls=production_methods('selfdrive/carrot/amap_navi.py','AmapNaviServ',
      {'_process_single_packet','_observe_assistant_transport'},
      SourceStamp=SourceStamp,json=json,time=time,lock=threading.Lock(),
      cmd_audit=NS(record_packet=lambda *_:events.append('audit')))
    instance=cls();instance.clients={};instance.shared_data=NS(showDebugLog=0)
    instance._assistant_transport_status=AssistantStatus(source_kind='app_native')
    instance._assistant_transport_writer=BrokenWriter()
    for name in ('_update_blinker','_update_command','_update_control','_update_sensors'):
      setattr(instance,name,lambda *_args,_name=name:events.append(_name))
    command=payload({'cmd':'TURN','index':1})
    instance._process_single_packet(command,('127.0.0.1',12345))
    self.assertEqual(events,['audit','_update_blinker','_update_command','_update_control','_update_sensors'])
    self.assertEqual(instance._assistant_transport_status.snapshot()['layers']['heartbeat']['accepted'],0)
    self.assertIn('control_packet_not_supported',instance._assistant_transport_status.snapshot()['layers']['heartbeat']['dropped'])

  def test_carrot_receiver_keeps_exact_original_consumer_on_observer_failure(self):
    from openpilot.selfdrive.experience.navigation.tbt import INT_FIELDS, NUMBER_FIELDS, TEXT_FIELDS
    cls=production_methods('selfdrive/carrot/carrot_man.py','CarrotMan',{'_observe_assistant_navigation'},
      SourceStamp=SourceStamp,json=json,INT_FIELDS=INT_FIELDS,NUMBER_FIELDS=NUMBER_FIELDS,TEXT_FIELDS=TEXT_FIELDS)
    instance=cls();instance._assistant_navigation_status=AssistantStatus(source_kind='app_native')
    class BrokenWriter:
      def publish(self,*_):raise OSError('injected writer failure')
    instance._assistant_navigation_writer=BrokenWriter()
    original=json.loads(fixture('synthetic_tbt'));original.update(carrotCmd='KEEP_LEGACY',carrotArg='original-argument')
    before=json.dumps(original,sort_keys=True)
    instance._observe_assistant_navigation(original)
    self.assertEqual(json.dumps(original,sort_keys=True),before)
    observed=instance._assistant_navigation_status.snapshot()['layers']['navigation']
    self.assertEqual(observed['stamp']['source_kind'],'synthetic');self.assertFalse(observed['source_valid'])
    path=ROOT/'selfdrive/carrot/carrot_man.py';tree=ast.parse(path.read_bytes())
    owner=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='CarrotMan')
    receiver=next(node for node in owner.body if isinstance(node,ast.FunctionDef) and node.name=='carrot_man_thread')
    block=next(node for node in ast.walk(receiver) if isinstance(node,ast.Try) and
      any(isinstance(part,ast.Expr) and isinstance(part.value,ast.Call) and ast.unparse(part.value.func)=='self._observe_assistant_navigation' for part in node.body))
    received=[];instance.carrot_serv=NS(update=lambda value:received.append(value))
    exec(compile(ast.Module(body=block.body,type_ignores=[]),str(path),'exec'),{'self':instance,'json':json,'data':payload(original)})
    self.assertEqual(received,[original]);self.assertEqual(json.dumps(original,sort_keys=True),before)

  def test_unchanged_route_and_goal_paths_preserve_big_endian_lon_lat_contract(self):
    baseline=json.loads((WS/'OP体验升级_20261212/experience/baseline.json').read_text(encoding='utf-8'))
    expected={row['path']:row['sha256'] for row in baseline['source_files']}
    for relative in ('selfdrive/carrot/goal_bridge.py','selfdrive/carrot/nav_route_bridge.py','selfdrive/carrot/carrot_serv.py'):
      self.assertEqual(hashlib.sha256((ROOT/relative).read_bytes()).hexdigest(),expected[relative])
    cls=production_methods('selfdrive/carrot/carrot_man.py','CarrotMan',{'recvall','receive_float'},struct=struct)
    raw=bytearray(struct.pack('!ff',121.4,31.2))
    class Fragmented:
      def recv(self,n):
        result=bytes(raw[:min(n,2)]);del raw[:len(result)];return result
    instance=cls();stream=Fragmented()
    self.assertAlmostEqual(instance.receive_float(stream),121.4,places=4)
    self.assertAlmostEqual(instance.receive_float(stream),31.2,places=4)


class TransportTests(unittest.TestCase):

  def test_start_bind_failure_and_idempotent_stop_close_all_owned_sockets(self):
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as blocker:
      blocker.bind(('127.0.0.1',0))
      session=AssistantSession({'heartbeat':blocker.getsockname()})
      with self.assertRaises(OSError):session.start()
      self.assertFalse(session.worker_alive)
      self.assertEqual(session.addresses,{})
      session.stop();session.stop()
    for endpoint in (('0.0.0.0',0),('127.0.0.1',4211)):
      with self.assertRaises(ValueError):AssistantSession({'heartbeat':endpoint})

  def test_real_udp_exchange_malformed_rate_limit_timeout_restart_and_bounded_stop(self):
    provider=lambda:{'device':'op','IsOnroad':False,'engaged':False}
    session=AssistantSession({'heartbeat':('127.0.0.1',0),'lane':('127.0.0.1',0)},
                             status_provider=provider,source_kind='historical_replay')
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as client:
      client.bind(('127.0.0.1',0));client.settimeout(1)
      try:
        addresses=session.start();epoch=session.status.epoch_id
        self.assertEqual(addresses,session.start())
        client.sendto(fixture('heartbeat'),addresses['heartbeat'])
        response,_=client.recvfrom(4096)
        self.assertFalse(json.loads(response)['IsOnroad'])
        client.sendto(fixture('heartbeat'),addresses['heartbeat'])
        client.sendto(b'{bad',addresses['heartbeat'])
        client.sendto(payload({'cmd':'TURN','index':1}),addresses['heartbeat'])
        client.sendto(fixture('lane'),addresses['lane'])
        self.assertTrue(wait_for(lambda:session.snapshot()['layers']['heartbeat']['received']>=4
                                 and session.snapshot()['layers']['lane']['accepted']==1))
        snap=session.snapshot()
        self.assertEqual(snap['layers']['status']['sent'],1,'burst replies are limited, not a fatal assertion')
        self.assertEqual(snap['layers']['heartbeat']['accepted'],2)
        self.assertEqual(snap['layers']['lane']['accepted'],1)
        start=time.monotonic();session.stop()
        self.assertLess(time.monotonic()-start,2)
        self.assertFalse(session.worker_alive);self.assertEqual(session.addresses,{})
        for address in addresses.values():
          with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rebound:rebound.bind(address)
        fresh=session.start();self.assertNotEqual(session.status.epoch_id,epoch)
        client.sendto(fixture('heartbeat'),fresh['heartbeat']);client.recvfrom(4096)
        self.assertEqual(session.snapshot()['layers']['heartbeat']['accepted'],1)
      finally:session.stop()
    self.assertFalse(any(t.name=='op-assistant-session' and t.is_alive() for t in threading.enumerate()))

  def test_provider_exception_closes_owned_transport_and_allows_fresh_restart(self):
    def broken_provider():raise RuntimeError('injected provider exception')
    session=AssistantSession(status_provider=broken_provider,source_kind='historical_replay')
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as client:
      client.bind(('127.0.0.1',0));client.settimeout(1)
      try:
        target=session.start()['heartbeat'];old_epoch=session.status.epoch_id
        client.sendto(fixture('heartbeat'),target)
        self.assertTrue(wait_for(lambda:not session.worker_alive))
        self.assertEqual(session.snapshot()['transport_worker']['error'],'RuntimeError')
        self.assertEqual(session.addresses,{})
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rebound:rebound.bind(target)
        session.stop();session.status_provider=lambda:{'device':'op','IsOnroad':False,'engaged':False}
        fresh=session.start()['heartbeat'];self.assertNotEqual(session.status.epoch_id,old_epoch)
        client.sendto(fixture('heartbeat'),fresh)
        self.assertFalse(json.loads(client.recvfrom(4096)[0])['engaged'])
      finally:session.stop()
    self.assertFalse(session.worker_alive);self.assertEqual(session.addresses,{})

  def test_60_second_actual_loopback_heartbeat_status_no_residual_thread_or_socket(self):
    # Required sustained integration check. Uses exact captured heartbeat bytes;
    # every new datagram proves receipt only, never original camera/vehicle age.
    session=AssistantSession(status_provider=lambda:{'device':'op','IsOnroad':False,'engaged':False},
                             source_kind='historical_replay')
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as client:
      client.bind(('127.0.0.1',0));client.settimeout(1)
      target=session.start()['heartbeat'];started=time.monotonic();received=0
      try:
        while time.monotonic()-started < 60:
          client.sendto(fixture('heartbeat'),target)
          raw,_=client.recvfrom(4096)
          self.assertEqual(decode_packet('status',raw).summary,{'IsOnroad':False,'engaged':False})
          received+=1
          threading.Event().wait(.5)
        elapsed=time.monotonic()-started
        snap=session.snapshot()
        self.assertGreaterEqual(elapsed,60)
        self.assertGreaterEqual(received,100)
        self.assertEqual(snap['layers']['heartbeat']['accepted'],received)
        self.assertEqual(snap['layers']['status']['sent'],received)
        self.assertFalse(snap['layers']['heartbeat']['source_valid'])
        self.assertLess(snap['layers']['heartbeat']['receipt_age_s'],1)
      finally:
        stopping=time.monotonic();session.stop();stop_s=time.monotonic()-stopping
      self.assertLess(stop_s,2)
      self.assertFalse(session.worker_alive)
      with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rebound:rebound.bind(target)
      self.assertFalse(any(t.name=='op-assistant-session' and t.is_alive() for t in threading.enumerate()))
      print(json.dumps({'integration':'60s_loopback','elapsed_s':elapsed,'heartbeat_received':received,
                        'status_received':received,'stop_s':stop_s,'source_kind':'historical_replay',
                        'producer_time':None,'owned_socket_rebind':True,'residual_workers':0}),flush=True)


class NumericBoundaryTests(unittest.TestCase):
  def test_status_tbt_binary64_exact_boundary_and_nonfinite_rejection(self):
    from openpilot.selfdrive.experience.assistant.protocol import BINARY64_MAX, BINARY64_MAX_INT, finite
    self.assertEqual(BINARY64_MAX,float.fromhex('0x1.fffffffffffffp+1023'))
    for value in (BINARY64_MAX,-BINARY64_MAX,BINARY64_MAX_INT,-BINARY64_MAX_INT,0,1.5):
      self.assertTrue(finite(value))
      self.assertEqual(decode_packet('status',payload({'device':'op','IsOnroad':False,'speed':value})).role,'status')
      self.assertEqual(decode_packet('navigation',payload({'nTBTDist':200,'nTBTTurnType':12,'nPosSpeed':value})).role,'navigation')
    for value in (BINARY64_MAX_INT+1,-BINARY64_MAX_INT-1,10**400,-10**400):
      self.assertFalse(finite(value))
      for role,obj in (('status',{'device':'op','IsOnroad':False,'speed':value}),
                       ('navigation',{'nTBTDist':200,'nTBTTurnType':12,'nPosSpeed':value})):
        with self.subTest(role=role,value_sign=value<0),self.assertRaises(PacketRejected):decode_packet(role,payload(obj))
    for value in (True,False,float('nan'),float('inf'),-float('inf')):
      self.assertFalse(finite(value))
      with self.assertRaises(PacketRejected):parse_tbt({'nTBTDist':200,'nTBTTurnType':12,'nPosSpeed':value})
    for token in (b'1e400',b'-1e400',b'NaN',b'Infinity',b'-Infinity'):
      for prefix in (b'{"device":"op","IsOnroad":false,"speed":',b'{"nTBTDist":200,"nTBTTurnType":12,"nPosSpeed":'):
        with self.subTest(token=token),self.assertRaises(PacketRejected):
          decode_packet('status' if b'device' in prefix else 'navigation',prefix+token+b'}')

  def test_invalid_numeric_packets_preserve_source_time_sequence_and_receipt(self):
    now=[10_000_000_000];state=AssistantStatus(clock_ns=lambda:now[0],epoch_id='numeric-watermark',source_kind='historical_replay')
    for role,obj in (('status',{'device':'op','IsOnroad':False,'speed':10}),('navigation',{'nTBTDist':200,'nTBTTurnType':12,'nPosSpeed':10})):
      original=SourceStamp('producer','historical_replay','monotonic',now[0],None,1,state.epoch_id)
      self.assertIsNotNone(state.observe(role,payload(obj),'peer',original))
      first=state.snapshot()['layers'][role];watermarks=dict(state._watermarks)
      now[0]+=10_000_000
      field='speed' if role=='status' else 'nPosSpeed';bad={**obj,field:10**400}
      later=SourceStamp('producer','historical_replay','monotonic',now[0],None,2,state.epoch_id)
      self.assertIsNone(state.observe(role,payload(bad),'peer',later))
      after=state.snapshot()['layers'][role]
      for key in ('accepted','stamp','last_received_mono_ns'):self.assertEqual(after[key],first[key])
      self.assertEqual(state._watermarks,watermarks)
      self.assertIsNotNone(state.observe(role,payload(obj),'peer',later),'same seq/time remains legal after rejected packet')
      self.assertEqual(state.snapshot()['layers'][role]['stamp']['sequence'],2)

  def test_actual_multirole_udp_huge_numbers_reject_without_worker_exit_and_restart_cleanly(self):
    roles=('heartbeat','status','navigation','lane')
    session=AssistantSession({role:('127.0.0.1',0) for role in roles},source_kind='historical_replay',
      status_provider=lambda:{'device':'op','IsOnroad':False,'engaged':False})
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as client:
      client.bind(('127.0.0.1',0));client.settimeout(1)
      try:
        addresses=session.start();epoch=session.status.epoch_id
        good_status={'device':'op','IsOnroad':False,'engaged':False,'speed':10,'index':1}
        good_nav={'nTBTDist':200,'nTBTTurnType':12,'nPosSpeed':10,'index':1}
        client.sendto(fixture('heartbeat'),addresses['heartbeat']);self.assertEqual(json.loads(client.recvfrom(4096)[0])['device'],'op')
        client.sendto(payload(good_status),addresses['status']);client.sendto(payload(good_nav),addresses['navigation']);client.sendto(fixture('lane'),addresses['lane'])
        self.assertTrue(wait_for(lambda:all(session.snapshot()['layers'][r]['accepted']==1 for r in roles)))
        before=session.snapshot();watermarks=dict(session.status._watermarks)
        for role,obj,field in (('status',good_status,'speed'),('navigation',good_nav,'nPosSpeed')):
          client.sendto(payload({**obj,field:10**400,'index':2}),addresses[role])
        self.assertTrue(wait_for(lambda:all(session.snapshot()['layers'][r]['received']==2 for r in ('status','navigation'))))
        after=session.snapshot();self.assertTrue(session.worker_alive);self.assertIsNone(after['transport_worker']['error'])
        for role in ('status','navigation'):
          for key in ('accepted','stamp','last_received_mono_ns'):self.assertEqual(after['layers'][role][key],before['layers'][role][key])
        self.assertEqual(session.status._watermarks,watermarks)
        client.sendto(payload({**good_status,'index':2}),addresses['status']);client.sendto(payload({**good_nav,'index':2}),addresses['navigation'])
        self.assertTrue(wait_for(lambda:all(session.snapshot()['layers'][r]['accepted']==2 for r in ('status','navigation'))))
        threading.Event().wait(.21);client.sendto(fixture('heartbeat'),addresses['heartbeat'])
        self.assertEqual(json.loads(client.recvfrom(4096)[0])['device'],'op')
        session.stop();self.assertFalse(session.worker_alive);self.assertEqual(session.addresses,{})
        for endpoint in addresses.values():
          with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:probe.bind(endpoint)
        fresh=session.start();self.assertNotEqual(session.status.epoch_id,epoch)
        client.sendto(fixture('heartbeat'),fresh['heartbeat']);self.assertEqual(json.loads(client.recvfrom(4096)[0])['device'],'op')
      finally:session.stop()
      for endpoint in fresh.values():
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:probe.bind(endpoint)
    self.assertFalse(any(t.name=='op-assistant-session' and t.is_alive() for t in threading.enumerate()))

  def test_snapshot_all_numeric_time_slots_schema_and_projection_reject_before_watermark(self):
    from openpilot.selfdrive.experience.assistant import diagnostics as diag
    now=10_000_000_000;boot='numeric-reader';state=AssistantStatus(clock_ns=lambda:now,epoch_id='source',source_kind='historical_replay')
    state.observe('status',fixture('status'),'peer',SourceStamp('producer','historical_replay','monotonic',now,None,1,state.epoch_id))
    with tempfile.TemporaryDirectory() as temporary:
      path=Path(temporary)/'transport.json'
      with SnapshotWriter(path,'transport',clock_ns=lambda:now,boot_id=boot) as writer:self.assertTrue(writer.publish(state))
      original=path.read_bytes();valid=json.loads(original);key=(os.path.abspath(path),'transport',boot)
      self.assertEqual(diag.read_snapshot(path,'transport',now,boot)['state'],'fresh')
      mark=diag._READER_WATERMARKS[key]
      locations=[('written_mono_ns',),('source_time_ns',),('snapshot','source_time_ns'),
        ('snapshot','layers','status','last_received_mono_ns'),('snapshot','layers','status','last_sent_mono_ns'),
        ('snapshot','layers','status','stamp','source_time_ns'),('snapshot','layers','status','stamp','received_mono_ns')]
      def assign(doc,keys,value):
        target=doc
        for name in keys[:-1]:target=target[name]
        target[keys[-1]]=value
      cases=[]
      for location in locations:
        for invalid in (2**63,10**400,-1,True,1.5):
          doc=json.loads(original);doc['sequence']=99;assign(doc,location,invalid);cases.append(payload(doc))
      for token in (b'1e400',b'-1e400',b'NaN',b'Infinity',b'-Infinity'):
        doc=json.loads(original);doc['sequence']=99;doc['snapshot']['layers']['status']['summary']={'ignored':[{'deep':1.0}]}
        cases.append(payload(doc).replace(b'"deep":1.0',b'"deep":'+token))
      for location,value in ((('sequence',),2**63),(('sequence',),True),(('clock_domain',),[]),
        (('snapshot','running'),1),(('snapshot','layers','status'),[])):
        doc=json.loads(original);doc['sequence']=99;assign(doc,location,value);cases.append(payload(doc))
      cases.append(original.replace(b'"version":1',b'"version":1,"version":1'))
      for i,bad in enumerate(cases):
        with self.subTest(case=i):
          path.write_bytes(bad);mtime=path.stat().st_mtime_ns
          result=diag.read_snapshot(path,'transport',now,boot)
          self.assertEqual(result,{'state':'unknown','reason':'diagnostics_unreadable_or_incompatible','layers':{}})
          self.assertEqual(diag._READER_WATERMARKS[key],mark);self.assertEqual(path.read_bytes(),bad);self.assertEqual(path.stat().st_mtime_ns,mtime)
          path.write_bytes(original);self.assertEqual(diag.read_snapshot(path,'transport',now,boot)['sequence'],1)
      # Age/projection errors also precede watermark commit; unexpected program errors are not swallowed.
      doc=json.loads(original);doc['sequence']=2;path.write_bytes(payload(doc))
      with patch.object(diag,'_layer_view',side_effect=OverflowError('injected projection overflow')):
        self.assertEqual(diag.read_snapshot(path,'transport',now,boot)['state'],'unknown')
      self.assertEqual(diag._READER_WATERMARKS[key],mark)
      with patch.object(diag,'_layer_view',side_effect=RuntimeError('program defect')):
        with self.assertRaises(RuntimeError):diag.read_snapshot(path,'transport',now,boot)
      self.assertEqual(diag._READER_WATERMARKS[key],mark)
      path.write_bytes(original);self.assertEqual(diag.read_snapshot(path,'transport',2**63,boot)['state'],'unknown')
      self.assertEqual(diag.read_snapshot(path,'transport',now+1,boot)['layers']['status']['receipt_age_s'],1e-9)
      # Exact largest legal signed64 ns stays representable; it is stale rather than rejected.
      doc=json.loads(original);doc['sequence']=2;doc['written_mono_ns']=2**63-1;path.write_bytes(payload(doc))
      self.assertEqual(diag.read_snapshot(path,'transport',2**63-1,boot)['state'],'fresh')

  def test_actual_cfif_get_nonfinite_and_huge_time_unknown_then_legal_recovery(self):
    from openpilot.selfdrive.experience.assistant import diagnostics as diag
    boot='numeric-http';now=time.monotonic_ns();state=AssistantStatus(epoch_id='numeric-http-source',source_kind='historical_replay')
    state.observe('status',fixture('status'),'peer')
    with tempfile.TemporaryDirectory() as temporary,ExitStack() as stack:
      path=Path(temporary)/'transport.json';navigation=Path(temporary)/'navigation.json'
      writer=stack.enter_context(SnapshotWriter(path,'transport',boot_id=boot));self.assertTrue(writer.publish(state))
      original=path.read_bytes();key=(os.path.abspath(path),'transport',boot)
      spec=importlib.util.spec_from_file_location('cfif_numeric_repair',ROOT/'selfdrive/carrot/cfif.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
      module.ASSISTANT_TRANSPORT_PATH=path;module.ASSISTANT_NAVIGATION_PATH=navigation
      touched=[]
      def forbidden(*args,**kwargs):touched.append('Params');raise AssertionError('diagnostics touched configuration')
      module.read_param=forbidden;module.write_param=forbidden
      stack.enter_context(patch.object(diag,'boot_identity',return_value=boot))
      server=ThreadingHTTPServer(('127.0.0.1',0),module.Handler);worker=threading.Thread(target=server.serve_forever);worker.start()
      base='http://127.0.0.1:%d'%server.server_port
      def request(suffix):
        with urllib.request.urlopen(base+suffix,timeout=2) as response:
          self.assertEqual(response.status,200);self.assertEqual(response.headers['Cache-Control'],'no-store');return response.read()
      try:
        first=json.loads(request('/api/assistant/status'));self.assertEqual(first['transport']['state'],'fresh');mark=diag._READER_WATERMARKS[key]
        doc=json.loads(original);doc['sequence']=99;doc['snapshot']['layers']['status']['summary']={'ignored':[{'secret-do-not-echo':1.0}]}
        bad_exponent=payload(doc).replace(b'"secret-do-not-echo":1.0',b'"secret-do-not-echo":1e400')
        huge=json.loads(original);huge['sequence']=99;huge['snapshot']['layers']['status']['stamp']['source_time_ns']=10**400
        for bad in (bad_exponent,payload(huge)):
          path.write_bytes(bad);mtime=path.stat().st_mtime_ns
          view=json.loads(request('/api/assistant/status'));page=request('/assistant-status')
          self.assertEqual(view['transport'],{'state':'unknown','reason':'diagnostics_unreadable_or_incompatible','layers':{}})
          self.assertNotIn(b'secret-do-not-echo',page);self.assertNotIn(b'1e400',page);self.assertNotIn(b'1'+b'0'*400,page)
          self.assertEqual(diag._READER_WATERMARKS[key],mark);self.assertEqual(path.read_bytes(),bad);self.assertEqual(path.stat().st_mtime_ns,mtime)
          path.write_bytes(original);recovered=json.loads(request('/api/assistant/status'))
          self.assertEqual(recovered['transport']['state'],'fresh');self.assertEqual(recovered['transport']['sequence'],1)
        self.assertEqual(touched,[])
      finally:server.shutdown();server.server_close();worker.join(2)
      self.assertFalse(worker.is_alive())


if __name__=='__main__':unittest.main(verbosity=2)
