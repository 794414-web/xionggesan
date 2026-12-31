"""Isolated Q8B observer checks: no services, params, sockets or CAN interfaces."""
from collections import UserDict
import contextlib
import io
import json
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from tools import analyze_run_log as report, eps_watch as watch
from tools.lat_lon_recorder import Recorder

# Archived byte examples, not instructions to transmit. 374195: request off, -462.2° field.
IDLE = '0000000a12020ae300007f00007fe000'
RISE = '0118000e42020b7e00007f00015f3000'
ZERO = '0110001c2002000000007f00007fe000'
ANGLE = '85d7241c8e28483a'
ACTIVE = '07032b8010000bb3'
AVAILABLE = '01035b81000008e5'
ABORT = '0413338010000c35'


def setUpModule():
  if sys.platform != 'linux' or not sys.flags.dont_write_bytecode:
    raise RuntimeError('Use verified Q8B isolation and -B')


def frame(addr, payload, src=0):
  return NS(address=addr, src=src, dat=bytes.fromhex(payload))


def display(*frames, ns=10_000_000, valid=True):
  event = NS(which=lambda:'sendcan', valid=valid, logMonoTime=ns, sendcan=frames)
  row = watch.observe(event, 1, 10_000_000)
  return watch.snapshot({'sendcan':row}, 1, 10_000_000)


# Like SubMaster, expose service data via [] and metadata as attributes.
# A dict subclass would direct neta_log.get to keys instead of attributes.
class Feed(UserDict):
  def __init__(self, cmd=RISE, eps=ACTIVE, angle=ANGLE):
    super().__init__(sendcan=[frame(142,cmd)], can=[frame(177,angle),frame(178,eps)])
    self.updated = dict.fromkeys(self,True)
    self.valid = dict.fromkeys(self,True)
    self.alive = dict.fromkeys(self,True)
    self.logMonoTime = dict.fromkeys(self,75_000_000_000)
    self.recv_time = dict.fromkeys(self,10.)

  def record(self,rec=None):
    rec = rec or Recorder(10.)
    rec.ingest(self,10.)
    result = rec.snapshot(self,10.,boot=75.)
    json.dumps(result,allow_nan=False)
    return result


class AngleProjection(unittest.TestCase):
  def test_idle_template_is_not_a_requested_angle(self):
    snap = display(frame(142,IDLE))
    self.assertEqual(snap['e08_req'],0)
    self.assertIsNone(snap.get('e08_ang_des'))
    self.assertEqual(snap['e08_ang_field_deg'],-462.2)
    row = Feed(IDLE).record()
    self.assertIsNone(row['cmd'])
    self.assertEqual(row['cmd_field_deg'],-462.2)
    self.assertIs(row['lateral']['requested'],False)
    self.assertEqual(row['e8e'],IDLE)

  def test_requested_zero_and_first_high_are_not_missing(self):
    for raw, target in [(ZERO,0.),(RISE,-355.)]:
      self.assertEqual(display(frame(142,raw))['e08_ang_des'],target)
      row = Feed(raw,AVAILABLE).record()
      self.assertEqual(row['cmd'],target)
      self.assertIs(row['lateral']['requested'],True)
      self.assertIs(row['lateral']['available'],True)
      self.assertIs(row['lateral']['active'],False)

  def test_long_only_and_inconsistent_type(self):
    for raw, expected in [('00'+RISE[2:],False),('0100'+RISE[4:],None),('0118'+ZERO[4:],None)]:
      row = Feed(raw).record()
      self.assertIs(row['lateral']['requested'],expected)
      self.assertIsNone(row['cmd'])
      self.assertIsNone(display(frame(142,raw)).get('e08_ang_des'))

  def test_invalid_time_duplicate_wrong_bus_and_length_stay_unknown(self):
    f = frame(142,RISE)
    for snap in (display(f,ns=0), display(f,ns=10_000_001), display(f,valid=False), display(f,f),
                 display(frame(142,RISE,2)),display(frame(142,RISE[:-2]))):
      self.assertIsNone(snap.get('e08_ang_des'))
    self.assertEqual(display(f,frame(142,RISE,2))['e08_ang_des'],-355.)

  def test_out_of_dbc_range_keeps_bit_and_field_only(self):
    raw = ZERO[:6]+'3fff'+ZERO[10:]
    row = Feed(raw).record()
    self.assertIs(row['lateral']['requested'],True)
    self.assertEqual(row['cmd_field_deg'],918.3)
    self.assertIsNone(row['cmd'])
    self.assertIsNone(display(frame(142,raw)).get('e08_ang_des'))


class EpsEvidence(unittest.TestCase):
  def test_active_to_unavailable_and_separate_abort_codes(self):
    rec = Recorder(10.)
    for i,(raw,av,act,adas,pa) in enumerate([(ACTIVE,True,True,0,1),(ABORT,False,False,1,1),
                                             ('0493338050000c35',False,False,9,5),(AVAILABLE,True,False,0,0)]):
      sm = Feed(eps=raw)
      sm.logMonoTime = dict.fromkeys(sm,74_970_000_000+i*10_000_000)
      obs = sm.record(rec)['lateral']
      self.assertEqual((obs['available'],obs['active'],obs['adas_abort'],obs['pa_abort']),(av,act,adas,pa))
      self.assertIs(obs['requested'],True)

  def test_duplicate_rx_invalid_angle_and_echo_are_not_feedback(self):
    for source in (0,2,128,192):
      sm = Feed()
      sm['can'].append(frame(178,ABORT,source))
      row = sm.record()
      self.assertIs(row['lateral']['active'],None if source==0 else True)
      self.assertEqual(len(row['can_frames']),4)
    for flags in ('d6','d3'):
      row = Feed(angle=ANGLE[:2]+flags+ANGLE[4:]).record()
      self.assertIsNone(row['lateral']['angle_deg'])
      self.assertIsNotNone(row['b1a'])
    self.assertAlmostEqual(Feed().record()['lateral']['angle_deg'],-461.082)

  def test_new_batch_or_repeated_snapshot_must_not_reuse_previous_targets(self):
    rec, sm = Recorder(10.), Feed()
    self.assertEqual(sm.record(rec)['cmd'],-355.)
    sm.updated = {}
    for row in (sm.record(rec),FeedWithoutTarget().record(rec)):
      self.assertIsNone(row['cmd'])
      self.assertIsNone(row['lateral']['active'])
      self.assertEqual(row['e8e'],RISE)

  def test_latest_empty_batch_supersedes_earlier_frame_even_with_same_stamp(self):
    rec = Recorder(10.)
    sm = Feed()
    sm.recv_time = dict.fromkeys(sm,9.995)
    rec.ingest(sm,9.995)
    row = FeedWithoutTarget().record(rec)
    self.assertEqual(len(row['can_frames']),4)
    self.assertIsNone(row['cmd'])
    self.assertIsNone(row['lateral']['active'])

  def test_stale_dead_ambiguous_and_invalid_inputs(self):
    for attr,value in [('valid',False),('alive',False),('logMonoTime',0),('logMonoTime',75_010_000_000),
                       ('logMonoTime',74_000_000_000),('recv_time',9.)]:
      sm = Feed()
      setattr(sm,attr,dict.fromkeys(sm,value))
      row = sm.record()
      self.assertIsNone(row['cmd'])
      self.assertIsNone(row['lateral']['active'])
    sm = Feed()
    sm['sendcan'].append(frame(142,ZERO))
    self.assertIsNone(sm.record()['cmd'])


class FeedWithoutTarget(Feed):
  def __init__(self):
    super().__init__()
    self.update(sendcan=[],can=[frame(178,ACTIVE,128)])


class Analysis(unittest.TestCase):
  def test_unavailable_pending_unknown_and_conflict_are_reported_not_dropped(self):
    rows = [Feed(eps=eps).record() for eps in (ACTIVE,ABORT,AVAILABLE)]
    gap = Feed()
    gap.logMonoTime['can'] -= 25_000_000
    rows.extend([gap.record(),Feed(IDLE).record(),Feed('0100'+RISE[4:]).record()])
    groups, codes = report.request_feedback(rows)
    self.assertEqual(groups,{'可用且激活':1,'两位均低':1,'仅可用':1,'反馈未知':1,'请求组合冲突':1})
    self.assertEqual(codes,{('两位均低',1,1):1,('仅可用',0,0):1})

  def test_pair_requires_active_available_calibrated_and_close_stamps(self):
    row = Feed().record()
    self.assertTrue(report.comparable(row))
    self.assertFalse(report.comparable(Feed(eps=ABORT).record()))
    self.assertFalse(report.comparable(Feed(eps=AVAILABLE).record()))
    self.assertFalse(report.comparable(Feed(cmd=IDLE).record()))
    self.assertFalse(report.comparable({'cmd':0.,'b1a':0.}))
    sm = Feed()
    sm.logMonoTime['can'] -= 20_000_001
    self.assertFalse(report.comparable(sm.record()))

  def test_no_jump_across_idle_missing_or_counter_gap(self):
    sm = Feed()
    sm.logMonoTime['sendcan'] -= 10_000_000
    first = sm.record()
    second = Feed(ZERO[:12]+'0c'+ZERO[14:]).record()  # Counter b -> c
    self.assertEqual(report.command_steps([first,second]),[355.])
    for mid in [Feed(IDLE).record(),{},FeedWithoutTarget().record()]:
      self.assertEqual(report.command_steps([first,mid,second]),[])
    skipped = Feed(ZERO[:12]+'0d'+ZERO[14:]).record()
    self.assertEqual(report.command_steps([first,skipped]),[])
    self.assertEqual(report.command_steps([first,first]),[])

  def test_cli_does_not_diagnose_legacy_cache_or_missing_values(self):
    rows = [dict(Feed(IDLE).record(),t=i*.01,cmd=-462.2,b1a=10.,lat=True) for i in range(10)]
    for r in rows:
      r.pop('lateral')
    output = io.StringIO()
    with patch.object(report,'load',return_value=rows),patch.object(sys,'argv',['analyze_run_log',__file__]),contextlib.redirect_stdout(output):
      self.assertEqual(report.main(),0)
    text = output.getvalue()
    self.assertIn('可比快照 0',text)
    self.assertNotIn('EPS 没在跟命令',text)
    self.assertNotIn('OK 四环',text)
