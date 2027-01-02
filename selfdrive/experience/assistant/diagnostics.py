"""Versioned assistant diagnostics. One writer owns each file; GET readers never renew it.

Published fields exclude raw packets, source addresses, commands, configuration values,
credentials, coordinates and road names. Input age and snapshot age are independent.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import threading
import time
import uuid
from collections import OrderedDict

from openpilot.selfdrive.experience.assistant.status import LAYER_TTL_NS
from openpilot.selfdrive.experience.assistant.protocol import ROLE_PORTS, SHARED_4211_BUCKETS, finite
from openpilot.selfdrive.experience.navigation.tbt import INPUT_BUCKETS
from openpilot.selfdrive.experience.contracts import SOURCE_KINDS, CLOCK_DOMAINS

TRANSPORT_PATH = '/dev/shm/op_assistant_transport_v1.json'
NAVIGATION_PATH = '/dev/shm/op_assistant_navigation_v1.json'
MAX_SNAPSHOT_BYTES = 65536
OWNERS = {'transport':'AmapNaviServ', 'navigation':'CarrotMan7706'}
_COUNT_BUCKETS = {'navigation': INPUT_BUCKETS, 'heartbeat': SHARED_4211_BUCKETS}
_READER_LOCK = threading.Lock()
_READER_WATERMARKS = OrderedDict()


def _sequence_observed(path, kind, value, complete_view):
  """Bounded in-memory rollback guard. Re-reading identical bytes never renews age.

  A cold reader can only validate the current file; it cannot prove unseen history.
  A new writer epoch replaces residual state only with a later monotonic write time.
  """
  key=(os.path.abspath(path),kind,value.get('boot_id'))
  digest=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).digest()
  candidate=(value['writer_epoch'],value['sequence'],value['written_mono_ns'],digest)
  with _READER_LOCK:
    previous=_READER_WATERMARKS.get(key)
    if previous is not None:
      if candidate[0]==previous[0]:
        if candidate[1]<previous[1] or candidate[2]<previous[2]:return None
        if candidate[1]==previous[1] and candidate!=previous:return None
      elif candidate[2]<=previous[2]:return None
    # Compute the complete public view before committing the watermark. A rejected
    # schema, time or projection must never prevent a later legal file recovery.
    view=complete_view()
    _READER_WATERMARKS[key]=candidate
    _READER_WATERMARKS.move_to_end(key)
    while len(_READER_WATERMARKS)>32:_READER_WATERMARKS.popitem(last=False)
  return view


def boot_identity():
  try:
    value = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
    if len(value) == 36 and all(c in '0123456789abcdef-' for c in value):
      return value
  except (OSError, UnicodeError):
    pass
  return None


def _unique_pairs(pairs):
  result={}
  for key,value in pairs:
    if key in result:raise ValueError('duplicate_diagnostic_key')
    result[key]=value
  return result


def _reject_constant(_):
  raise ValueError('nonfinite_diagnostic_json')


def _read_regular(path, limit):
  before=path.lstat()
  if not stat.S_ISREG(before.st_mode) or path.is_symlink() or before.st_size>limit:
    raise ValueError('unsafe_or_oversized_diagnostic_file')
  fd=os.open(str(path),os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0))
  try:
    current=os.fstat(fd)
    if (current.st_dev,current.st_ino)!=(before.st_dev,before.st_ino):raise ValueError('diagnostic_file_changed')
    chunks=[];remaining=limit+1
    while remaining:
      chunk=os.read(fd,min(8192,remaining))
      if not chunk:break
      chunks.append(chunk);remaining-=len(chunk)
    raw=b''.join(chunks)
    after=path.lstat()
    if len(raw)>limit or (after.st_dev,after.st_ino,after.st_mtime_ns)!=(current.st_dev,current.st_ino,current.st_mtime_ns):
      raise ValueError('diagnostic_file_changed')
    return raw
  finally:os.close(fd)


def _timestamp(value):
  return value if type(value) is int and 0<=value<2**63 else None


def _count(value):
  return value if type(value) is int and 0<=value<2**63 else 0


def _input_counts(row, role):
  counts = row.get("input_counts")
  if not isinstance(counts, dict):
    return {}
  return {key: _count(counts[key]) for key in _COUNT_BUCKETS[role] if key in counts}


def _public_snapshot(status):
  snapshot=status.snapshot();layers={}
  for role,row in snapshot['layers'].items():
    stamp=row['stamp']
    public_stamp=None if stamp is None else {key:stamp.get(key) for key in
      ('source_kind','clock_domain','source_time_ns','received_mono_ns','sequence','epoch_id')}
    summary=None
    if isinstance(row['summary'],dict):
      summary={key:row['summary'][key] for key in
        ('item_count','IsOnroad','engaged','left_lane','right_lane','content_origin') if key in row['summary']
        and type(row['summary'][key]) in (int,bool,str)}
    dropped=row['dropped'] if isinstance(row['dropped'],dict) else {}
    dropped={key:_count(value) for key,value in dropped.items() if isinstance(key,str) and len(key)<=64}
    layers[role]={'received':_count(row['received']),'accepted':_count(row['accepted']),'sent':_count(row['sent']),
      'dropped':dropped,'last_error':row['last_error'] if isinstance(row['last_error'],str) and len(row['last_error'])<=64 else None,
      'kind':row['kind'] if isinstance(row['kind'],str) and len(row['kind'])<=32 else None,
      'last_received_mono_ns':_timestamp(row['last_received_mono_ns']),
      'last_sent_mono_ns':_timestamp(row['last_sent_mono_ns']),'stamp':public_stamp,'summary':summary}
    if role in _COUNT_BUCKETS:
      layers[role]["input_counts"] = _input_counts(row, role)
  return {'epoch_id':snapshot['epoch_id'][:64],'clock_domain':snapshot['clock_domain'],
          'running':snapshot['running'] is True,'layers':layers}


class SnapshotWriter:
  """Explicit writer lifecycle; an OS advisory lock enforces one process per file."""
  def __init__(self,path,kind,clock_ns=time.monotonic_ns,boot_id=None):
    if kind not in OWNERS:raise ValueError('unknown diagnostic owner')
    self.path=Path(path);self.kind=kind;self.clock_ns=clock_ns
    self.boot_id=boot_identity() if boot_id is None else boot_id
    self.writer_epoch=uuid.uuid4().hex
    self.sequence=0;self.last_error=None;self._fd=None
    self._guard=threading.RLock();self._last_write_ns=None

  def _acquire(self):
    if self._fd is not None:return
    lock=self.path.with_name(self.path.name+'.lock')
    if lock.is_symlink():raise ValueError('symlink_diagnostic_lock')
    fd=os.open(str(lock),os.O_RDWR|os.O_CREAT|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
      current=os.fstat(fd);observed=lock.lstat()
      if not stat.S_ISREG(current.st_mode) or (current.st_dev,current.st_ino)!=(observed.st_dev,observed.st_ino):
        raise ValueError('unsafe_diagnostic_lock')
      if current.st_size==0:os.write(fd,b'0')
      os.lseek(fd,0,os.SEEK_SET)
      if os.name=='nt':
        import msvcrt
        msvcrt.locking(fd,msvcrt.LK_NBLCK,1)
      else:
        import fcntl
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BaseException:
      # Windows refuses to delete a locked file; release the open handle first.
      try:os.close(fd)
      except OSError:pass
      raise
    self._fd=fd

  def publish(self,status,force=False):
    """Physical snapshot writes are limited to1Hz; receipt/source timestamps are untouched."""
    with self._guard:
      now=self.clock_ns()
      if type(now) is not int or now<0:
        self.last_error='invalid_writer_clock';return False
      # force requests a lifecycle publication, but never bypasses the physical 1Hz cap.
      if self._last_write_ns is not None and now-self._last_write_ns<1_000_000_000:
        return False
      self._last_write_ns=now;temporary=None
      try:
        self._acquire()
        if self.path.exists() and (self.path.is_symlink() or not stat.S_ISREG(self.path.lstat().st_mode)):
          raise ValueError('unsafe_diagnostic_target')
        snapshot=_public_snapshot(status)
        if snapshot['clock_domain'] not in CLOCK_DOMAINS:raise ValueError('invalid_snapshot_clock_domain')
        sequence=self.sequence+1
        value={'version':1,'kind':self.kind,'owner':OWNERS[self.kind], 'writer_epoch':self.writer_epoch,
          'sequence':sequence,'boot_id':self.boot_id,'clock_domain':snapshot['clock_domain'],
          'written_mono_ns':now,'source_time_ns':None,'snapshot':snapshot}
        encoded=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        if len(encoded)>MAX_SNAPSHOT_BYTES:raise ValueError('diagnostic_snapshot_oversized')
        with tempfile.NamedTemporaryFile(dir=str(self.path.parent),prefix='.'+self.path.name+'.',delete=False) as stream:
          temporary=Path(stream.name);stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        os.replace(str(temporary),str(self.path));temporary=None
        self.sequence=sequence;self.last_error=None;return True
      except Exception as exc:
        self.last_error=type(exc).__name__;return False
      finally:
        if temporary is not None:
          try:temporary.unlink()
          except OSError:pass

  def close(self):
    with self._guard:
      if self._fd is None:return
      fd,self._fd=self._fd,None
      try:
        os.lseek(fd,0,os.SEEK_SET)
        if os.name=='nt':
          import msvcrt
          msvcrt.locking(fd,msvcrt.LK_UNLCK,1)
        else:
          import fcntl
          fcntl.flock(fd,fcntl.LOCK_UN)
      finally:os.close(fd)

  def __enter__(self):return self

  def __exit__(self,*_):self.close()

  def __del__(self):
    try:self.close()
    except Exception:pass


def _layer_view(role,row,now,same_clock,snapshot_live,running,snapshot_epoch):
  received=_timestamp(row.get('last_received_mono_ns'))
  receipt_age=None if not same_clock or received is None or now<received else (now-received)*1e-9
  receipt_fresh=receipt_age is not None and now-received<LAYER_TTL_NS[role]
  stamp=row.get('stamp');kind='unknown';source_age=None;source_clock_matches=False
  if isinstance(stamp,dict):
    candidate=stamp.get('source_kind')
    kind=candidate if isinstance(candidate,str) and candidate in SOURCE_KINDS else 'unknown'
    source=_timestamp(stamp.get('source_time_ns'))
    source_clock_matches=(same_clock and stamp.get('clock_domain')=='monotonic'
      and stamp.get('epoch_id')==snapshot_epoch)
    if source_clock_matches and source is not None and source<=now:source_age=(now-source)*1e-9
  # This flag reports only the producer timestamp contract, not transport or writer health.
  source_valid=source_age is not None and source_age*1e9<LAYER_TTL_NS[role]
  if not snapshot_live:
    transport='unknown';reason='diagnostics_stale_or_clock_unknown'
  elif not same_clock:
    transport='unknown';reason='clock_unverified'
  elif not running:
    transport='stopped';reason='session_stopped'
  elif receipt_age is not None and not receipt_fresh:
    transport='stale';reason='transport_stale'
  elif received is None:
    transport='sent_unconfirmed' if _count(row.get('sent')) else 'unseen'
    reason='navigation_producer_missing' if role=='navigation' else 'not_observed'
  elif source_age is None:
    transport='fresh' if receipt_fresh else 'stale';reason='producer_time_missing'
  elif not source_valid:
    transport='fresh' if receipt_fresh else 'stale';reason='source_stale'
  else:
    transport='fresh';reason='fresh'
  summary=row.get('summary') if snapshot_live and running and receipt_fresh else None
  allowed=('item_count','IsOnroad','engaged','left_lane','right_lane','content_origin')
  summary={key:value for key,value in summary.items() if key in allowed and type(value) in (int,bool,str)} if isinstance(summary,dict) else None
  dropped=row.get('dropped',{});dropped={key:_count(value) for key,value in dropped.items()
    if isinstance(key,str) and len(key)<=64} if isinstance(dropped,dict) else {}
  return {'protocol_port':ROLE_PORTS[role],'transport':transport,'reason':reason,'source_valid':source_valid,
    'source_kind':kind,'source_age_s':source_age,'receipt_age_s':receipt_age,'received':_count(row.get('received')),
    'accepted':_count(row.get('accepted')),'sent':_count(row.get('sent')),'dropped':dropped,
    'summary':summary,'identity_authenticated':False}


def _validate_numbers(value):
  """Validate the whole parsed tree, including fields the public view ignores."""
  pending=[value]
  while pending:
    item=pending.pop()
    if isinstance(item,dict):
      pending.extend(item.values())
    elif isinstance(item,list):
      pending.extend(item)
    elif type(item) in (int,float) and not finite(item):
      raise ValueError('nonfinite_or_unrepresentable_diagnostic_number')


def _validate_times(value):
  # Nanoseconds and counters use the existing nonnegative signed-64 snapshot
  # domain (_timestamp/_count), not an arbitrary business-value limit.
  for key in ('written_mono_ns','source_time_ns','received_mono_ns',
              'last_received_mono_ns','last_sent_mono_ns'):
    if key in value and value[key] is not None and _timestamp(value[key]) is None:
      raise ValueError('diagnostic_timestamp_out_of_range')


def _validate_snapshot(value,kind):
  _validate_numbers(value)
  if (kind not in OWNERS or not isinstance(value,dict) or type(value.get('version')) is not int
      or value['version']!=1 or value.get('kind')!=kind or value.get('owner')!=OWNERS[kind]
      or not isinstance(value.get('snapshot'),dict)
      or not isinstance(value.get('writer_epoch'),str) or not 1<=len(value['writer_epoch'])<=64
      or type(value.get('sequence')) is not int or not 1<=value['sequence']<2**63
      or not isinstance(value.get('clock_domain'),str) or value['clock_domain'] not in CLOCK_DOMAINS
      or _timestamp(value.get('written_mono_ns')) is None
      or (value.get('boot_id') is not None and not isinstance(value['boot_id'],str))):
    raise ValueError('snapshot_schema_mismatch')
  _validate_times(value)
  body=value['snapshot']
  if (not isinstance(body.get('layers'),dict) or body.get('clock_domain')!=value['clock_domain']
      or not isinstance(body.get('epoch_id'),str) or not 1<=len(body['epoch_id'])<=64
      or type(body.get('running')) is not bool):
    raise ValueError('snapshot_layers_or_epoch_invalid')
  _validate_times(body)
  for row in body['layers'].values():
    if not isinstance(row,dict):raise ValueError('invalid_diagnostic_layer')
    _validate_times(row)
    stamp=row.get('stamp')
    if stamp is not None:
      if not isinstance(stamp,dict):raise ValueError('invalid_diagnostic_stamp')
      _validate_times(stamp)
      sequence=stamp.get('sequence')
      if sequence is not None and (type(sequence) is not int or not 0<=sequence<2**63):
        raise ValueError('invalid_diagnostic_source_sequence')
  return body


def _snapshot_view(value,body,kind,now,same_clock):
  age=None if not same_clock or now<value['written_mono_ns'] else (now-value['written_mono_ns'])*1e-9
  live=age is not None and age<5
  layers={role:_layer_view(role,body['layers'].get(role,{}),now,same_clock,live,body['running'],body['epoch_id'])
          for role in ROLE_PORTS}
  for role in _COUNT_BUCKETS:
    layers[role]["input_counts"] = _input_counts(body["layers"].get(role, {}), role)
  return {'state':'fresh' if live else 'unknown','reason':'observed' if live else 'diagnostics_stale_or_clock_unknown',
    'writer_age_s':age,'owner':OWNERS[kind],'writer_epoch':value['writer_epoch'],'sequence':value['sequence'],
    'boot_id':value.get('boot_id'),'clock_domain':value['clock_domain'],'layers':layers}


def read_snapshot(path,kind,now_ns=None,boot_id=None):
  """Read only; invalid input returns unknown without changing reader watermarks."""
  now=time.monotonic_ns() if now_ns is None else now_ns
  boot=boot_identity() if boot_id is None else boot_id
  try:
    if _timestamp(now) is None:raise ValueError('invalid_reader_clock')
    value=json.loads(_read_regular(Path(path),MAX_SNAPSHOT_BYTES),object_pairs_hook=_unique_pairs,parse_constant=_reject_constant)
    body=_validate_snapshot(value,kind)
    same_clock=(boot is not None and value.get('boot_id')==boot and value['clock_domain']=='monotonic')
    complete_view=lambda:_snapshot_view(value,body,kind,now,same_clock)
    if not same_clock:return complete_view()
    result=_sequence_observed(path,kind,value,complete_view)
    if result is None:
      return {'state':'unknown','reason':'diagnostics_sequence_regressed','layers':{}}
    return result
  except FileNotFoundError:
    return {'state':'unseen','reason':'diagnostics_not_started','layers':{}}
  except (OSError,ValueError,TypeError,OverflowError,RecursionError):
    return {'state':'unknown','reason':'diagnostics_unreadable_or_incompatible','layers':{}}


def diagnose_snapshot(transport_path=TRANSPORT_PATH,navigation_path=NAVIGATION_PATH,now_ns=None,boot_id=None):
  return {'version':1,'read_only':True,'transport':read_snapshot(transport_path,'transport',now_ns,boot_id),
    'navigation':read_snapshot(navigation_path,'navigation',now_ns,boot_id),
    'configuration':{'state':'independent','reason':'this_GET_does_not_read_or_write_configuration'},
    'notes':['Configuration HTTP success, heartbeat, status and TBT are independent.',
      'Map renderer credentials do not decide assistant TBT availability.',
      'Fresh receipts with missing producer clock remain source-invalid.']}
