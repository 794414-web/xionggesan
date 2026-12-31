"""Regress cached navigation source validity and failed provider retry cadence; no external network."""
import ast
import importlib.util
import math
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
# Test runner package root; imports below execute real production dependencies.
sys.path.insert(0, str(ROOT))
P=ROOT/'selfdrive/carrot/nav_route_bridge.py'
spec=importlib.util.spec_from_file_location('navigation_subject',P)
b=importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

class NavTests(unittest.TestCase):
  def sm(self,t=10,valid=True,alive=True,lat=31.2,lon=121.4):
    class SM:
      def __getitem__(self,name):return NS(xPosLat=lat,xPosLon=lon,xPosAngle=30)
    sm=SM();sm.valid={'carrotMan':valid};sm.alive={'carrotMan':alive};sm.logMonoTime={'carrotMan':int(t*1e9)}
    return sm
  def test_source_position_expires_without_renewing_a_cached_packet(self):
    sm=self.sm()
    self.assertEqual(b.carrot_position(sm,10.1),(31.2,121.4))
    self.assertIsNone(b.carrot_position(sm,12.1))
  def test_invalid_dead_and_future_source_positions_are_unavailable(self):
    for sm in (self.sm(valid=False),self.sm(alive=False),self.sm(t=11)):
      with self.subTest(sm=sm):self.assertIsNone(b.carrot_position(sm,10.1))
  def test_nonfinite_or_out_of_range_coordinates_are_unavailable(self):
    for lat,lon in ((math.nan,121.4),(31.2,math.inf),(91,120),(30,181),(0,0)):
      with self.subTest(lat=lat,lon=lon):self.assertIsNone(b.carrot_position(self.sm(lat=lat,lon=lon),10.1))
  def test_provider_failure_does_not_issue_requests_each_tick(self):
    core=b.BridgeCore(provider='amap',fallback_osrm=False)
    with patch.object(core,'fetch',side_effect=RuntimeError('offline')) as fetch:
      self.assertEqual(core.step(10,31.2,121.4,(31.3,121.5))['action'],'fetch_fail')
      for t in (10.1,11,12,13,14):
        self.assertEqual(core.step(t,31.2,121.4,(31.3,121.5))['action'],'retry_wait')
      self.assertEqual(fetch.call_count,1)
      self.assertEqual(core.step(16,31.2,121.4,(31.3,121.5))['action'],'fetch_fail')
      self.assertEqual(fetch.call_count,2)
  def test_parameter_key_bytes_are_normalized_to_text(self):
    import sys
    fake=NS(Params=lambda:NS(get=lambda k:b'abcdef0123456789'))
    with patch.dict(sys.modules,{'openpilot.common.params':fake}), patch.dict(b.os.environ,{'AMAP_KEY':''}), patch('builtins.open',side_effect=OSError):
      self.assertEqual(b.resolve_amap_key()[0],'abcdef0123456789')

  def test_network_timeout_does_not_consume_retry_backoff(self):
    core=b.BridgeCore(provider='amap',fallback_osrm=False)
    with patch.object(core,'fetch',side_effect=RuntimeError('timeout')) as fetch, patch.object(b.time,'monotonic',side_effect=[100,132]):
      self.assertEqual(core.step(10,31.2,121.4,(31.3,121.5))['action'],'fetch_fail')
    self.assertEqual(core.retry_at,47)
    for now in (42,43,46.9):
      self.assertEqual(core.step(now,31.2,121.4,(31.3,121.5))['action'],'retry_wait')
    self.assertEqual(fetch.call_count,1)

  def test_instruction_is_invalid_without_current_position(self):
    source=ROOT/'selfdrive/navd/navd.py'
    tree=ast.parse(source.read_bytes())
    route=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RouteEngine')
    method=next(n for n in route.body if isinstance(n,ast.FunctionDef) and n.name=='send_instruction')
    ns={};sent=[]
    ns['messaging']=NS(new_message=lambda *a,**kw:NS(valid=kw['valid']))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),ns)
    for gps_ok,position,step_idx in ((False,object(),0),(True,None,0),(True,object(),None)):
      state=NS(gps_ok=gps_ok,last_position=position,step_idx=step_idx,pm=NS(send=lambda topic,msg:sent.append((topic,msg.valid))))
      ns['send_instruction'](state)
    self.assertEqual(sent,[('navInstruction',False)]*3)

if __name__=='__main__':unittest.main()
