"""Small capture-first subprocess evidence API (stdlib only).

Each new run owns exactly stdout.bin, stderr.bin and receipt.json. Python children
use a disclosed audit wrapper for ordinary Python filesystem/network operations;
this is NOT an OS sandbox or protection against hostile native code. Native jobs
require an explicit external-isolation description, supplied by their owner.
"""
from pathlib import Path
import base64
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import uuid

from .identity import file_identity, nofollow_path

# This is an execution wrapper, not a replacement for any subject. It imports only
# stdlib before installing the hook. No sitecustomize/sys.modules subject shims.
PYTHON_WORKER = r'''
import hashlib,json,os,runpy,subprocess,sys
p=json.loads(sys.argv[1]);owner=os.path.normcase(os.path.realpath(p['owner']));network=p['network']
authorized=[]
def under(path):
 if isinstance(path,int):return True
 value=os.path.normcase(os.path.realpath(os.fsdecode(path)))
 try:return os.path.commonpath((owner,value))==owner
 except ValueError:return False
def check(path):
 if not under(path):raise PermissionError('verification write outside owned root: '+os.fsdecode(path))
def check_entry(path,dir_fd):
 # unlink/rmdir remove the directory entry, not a symlink's target. Resolve its
 # parent so an intermediate directory alias still cannot escape owned scratch.
 if dir_fd not in (None,-1):raise PermissionError('verification dir_fd removal denied')
 value=os.fsdecode(path)
 parent,leaf=os.path.split(value)
 if leaf in ('',os.curdir,os.pardir):raise PermissionError('verification ambiguous removal denied')
 check(parent or os.curdir)
def audit(event,args):
 if event=='op_verification.authorize':
  executable,argv=args
  ok=p['nested_capture'] and isinstance(argv,(list,tuple)) and '-c' in argv and len(argv)>argv.index('-c')+1 and hashlib.sha256(argv[argv.index('-c')+1].encode()).hexdigest()==p['worker_sha256'] and os.path.realpath(executable)==os.path.realpath(sys.executable)
  if not ok:raise PermissionError('unapproved nested subprocess')
  authorized.append((os.path.realpath(executable),subprocess.list2cmdline(argv) if os.name=='nt' else list(argv)))
 elif event=='open':
  path,mode,flags=args
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:check(path)
  elif isinstance(path,(str,bytes)) and (os.fsdecode(path).startswith(('/dev/','/sys/','\\\\.\\'))):raise PermissionError('device file denied')
 elif event in ('os.remove','os.rmdir'):
  check_entry(args[0],args[1])
 elif event in ('os.mkdir','os.chmod','os.utime','os.truncate'):
  check(args[0])
 elif event in ('os.rename','os.link','os.symlink'):
  check(args[0]);check(args[1])
 elif event.startswith('socket.'):
  if network=='deny':raise PermissionError('verification network denied: '+event)
  if event in ('socket.bind','socket.connect','socket.sendto'):
   address=args[-1]
   if not isinstance(address,tuple) or address[0] not in ('127.0.0.1','::1','localhost'):raise PermissionError('loopback only')
  if event in ('socket.getaddrinfo','socket.gethostbyname') and args[0] not in ('127.0.0.1','::1','localhost'):raise PermissionError('external DNS denied')
 elif event=='subprocess.Popen':
  executable,argv=args[:2]
  if not isinstance(executable,(str,bytes,os.PathLike)):raise PermissionError('unapproved nested subprocess')
  key=(os.path.realpath(executable),argv if os.name=='nt' else list(argv))
  if key not in authorized:raise PermissionError('unapproved nested subprocess')
  authorized.remove(key)
 elif event in ('os.system','os.exec','os.posix_spawn','os.fork','ctypes.dlopen'):
  raise PermissionError('native/shell execution denied: '+event)
sys.addaudithook(audit)
os.environ['VERIFICATION_PYTHON_AUDIT']='1'
args=list(p['arguments'])
while args and args[0] in ('-B','-u'):args.pop(0)
if not args:raise ValueError('missing Python target')
if args[0]=='-c':
 sys.argv=['-c',*args[2:]];exec(compile(args[1],'<verification-inline>','exec'),{'__name__':'__main__'})
elif args[0]=='-m':
 sys.argv=[args[1],*args[2:]];runpy.run_module(args[1],run_name='__main__',alter_sys=True)
elif args[0].startswith('-'):
 raise ValueError('unsupported interpreter option; explicit external isolation required')
else:
 sys.argv=[args[0],*args[1:]];runpy.run_path(args[0],run_name='__main__')
'''


def _digest(raw):
  return hashlib.sha256(raw).hexdigest()


def write_json_new(path, value):
  """Never overwrite existing evidence."""
  with Path(path).open('xb') as stream:
    stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b'\n')
    stream.flush()
    os.fsync(stream.fileno())


def _stream(path, role):
  raw = path.read_bytes()
  return {'role': role, 'path': str(path), 'bytes': len(raw), 'sha256': _digest(raw),
          'base64': base64.b64encode(raw).decode()}


def capture_command(argv, *, output_new, cwd=None, env=None, inputs=(), timeout=60.0,
                    expected_exit=0, parent_id=None, execution_kind='child', network='deny',
                    isolation='python', external_isolation=None, nested_capture=False):
  """Run one explicit command and return a closed truthful receipt.

  No auto-discovery, install, shell=True or implicit executable search. `argv[0]`
  must be an absolute regular executable. For native/private-build commands use
  isolation='external' and state the actual external isolation; this API records
  rather than enforces that environment. `status` is compared to expected_exit,
  while actual_exit_code always retains the OS value (including timeout kill).
  """
  if execution_kind not in ('child', 'controller') or network not in ('deny', 'loopback'):
    raise ValueError('invalid execution kind or network policy')
  if isolation not in ('python', 'external') or isolation == 'external' and not external_isolation:
    raise ValueError('external commands require their explicit isolation description')
  if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
    raise ValueError('timeout must be positive finite seconds')
  argv = [os.fspath(x) for x in argv]
  if not argv or not Path(argv[0]).is_absolute():
    raise ValueError('absolute executable required')
  destination = nofollow_path(output_new)
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.mkdir(mode=0o700, exist_ok=False)
  out_path, err_path = destination/'stdout.bin', destination/'stderr.bin'
  # Both streams precede executable/input checks as well as process creation.
  fdout = os.open(str(out_path), os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
  fderr = os.open(str(err_path), os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
  owned = destination/'owned'
  execution_id = uuid.uuid4().hex
  started = time.time_ns()
  code = None
  timed_out = False
  failure = None
  launched = False
  input_rows = []
  actual_argv = list(argv)
  child_env = dict(os.environ if env is None else env)
  child_env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', VERIFICATION_PYTHON_AUDIT='0')
  snapshots = []
  cleanup_error = None
  tool_identity = None
  interpreter_identity = {'path':argv[0],'state':'not_checked'}
  wrapped_python = False
  with os.fdopen(fdout,'wb') as out, os.fdopen(fderr,'wb') as err:
    try:
      working = nofollow_path(cwd or os.getcwd())
      owned.mkdir(mode=0o700)
      for name in ('tmp','home','params-native','params-public','logs','cache','xdg'):
        (owned/name).mkdir()
      child_env.update(TEMP=str(owned/'tmp'), TMP=str(owned/'tmp'), TMPDIR=str(owned/'tmp'),
                       HOME=str(owned/'home'), USERPROFILE=str(owned/'home'),
                       PARAMS_ROOT=str(owned/'params-native'), OP_PARAM_DIR=str(owned/'params-public'),
                       OPENPILOT_PREFIX='verify_'+execution_id[:12], LOG_ROOT=str(owned/'logs'),
                       COMMA_CACHE=str(owned/'cache'), XDG_CACHE_HOME=str(owned/'xdg'),
                       VERIFICATION_OWNED_ROOT=str(owned), VERIFICATION_EXECUTION_ID=execution_id)
      input_rows = [file_identity(path) for path in inputs]
      tool_identity = file_identity(__file__)
      try:
        interpreter_identity = file_identity(argv[0])
      except FileNotFoundError:
        # Missing executables still reach Popen for the real OS launch error.
        interpreter_identity = {'path':argv[0],'state':'missing'}
      for path in (Path(__file__), Path(__file__).with_name('identity.py')):
        raw = path.read_bytes()
        snapshots.append({'role':'tool_source_snapshot','path':str(path),'bytes':len(raw),
                          'sha256':_digest(raw),'base64':base64.b64encode(raw).decode()})
      if isolation == 'python':
        if not Path(argv[0]).is_file():
          # Let the OS produce a real launch exception for unavailable executable.
          pass
        else:
          payload = {'owner':str(owned),'arguments':argv[1:],'network':network,
                    'nested_capture':nested_capture,'worker_sha256':_digest(PYTHON_WORKER.encode())}
          actual_argv = [argv[0],'-B','-c',PYTHON_WORKER,json.dumps(payload)]
          wrapped_python = True
      if wrapped_python:
        sys.audit('op_verification.authorize', argv[0], actual_argv)
      # Windows otherwise reports executable=None in the Popen audit event.
      proc = subprocess.Popen(actual_argv, executable=argv[0], cwd=str(working), env=child_env, stdout=out, stderr=err)
      launched = True
      try:
        code = proc.wait(timeout=timeout)
      except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        code = proc.wait()
    except Exception:
      failure = traceback.format_exc()
    finally:
      out.flush(); os.fsync(out.fileno())
      err.flush(); os.fsync(err.fileno())
  # The raw files are already durable before deleting owned working data.
  streams = {role:_stream(path,role) for role,path in (('stdout',out_path),('stderr',err_path))}
  try:
    if owned.exists():
      shutil.rmtree(owned)
  except OSError:
    cleanup_error = traceback.format_exc()
  record = {'schema_version':1, 'record_type':'execution', 'execution_id':execution_id,
            'parent_id':parent_id, 'execution_kind':execution_kind, 'requested_argv':argv,
            'executed_argv':actual_argv, 'cwd':str(Path(cwd or os.getcwd()).absolute()),
            'started_unix_ns':started, 'ended_unix_ns':time.time_ns(),
            'launched':launched, 'actual_exit_code':code, 'expected_exit_code':expected_exit,
            'timeout':timed_out, 'launch_or_capture_error':failure, 'cleanup_error':cleanup_error,
            'status':'passed' if launched and not timed_out and failure is None and cleanup_error is None and code==expected_exit else 'failed',
            'streams':streams, 'script_snapshots':snapshots, 'inputs':input_rows,
             'tool_identity':tool_identity, 'interpreter':interpreter_identity,
             'environment':{k:child_env.get(k) for k in ('PYTHONUTF8','PYTHONDONTWRITEBYTECODE','PYTHONPATH','TEMP','TMP','TMPDIR','HOME','USERPROFILE','PARAMS_ROOT','OP_PARAM_DIR','OPENPILOT_PREFIX','LOG_ROOT','COMMA_CACHE','XDG_CACHE_HOME','VERIFICATION_OWNED_ROOT','VERIFICATION_HOST_NAMESPACES')},
            'isolation':{'mode':isolation,'network':network,'external_description':external_isolation,
                         'python_audit_is_OS_sandbox':False,'nested_capture_only':nested_capture},
            'owned_root':str(owned),'owned_root_exists_after':owned.exists(),'O_EXCL_before_child':True,
            'output_paths':[str(out_path),str(err_path),str(destination/'receipt.json')]}
  write_json_new(destination/'receipt.json', record)
  return record


def receipt_exit(record):
  """Return a CLI exit without converting failure/timeout/missing launch to zero."""
  if record['status']=='passed':
    return 0
  value = record['actual_exit_code']
  return value if isinstance(value,int) and value>0 and not record['timeout'] else 124 if record['timeout'] else 125


def verify_stream(stream):
  """Validate one declared stream; no size declaration is represented as null."""
  expected = stream.get('bytes')
  if 'sha256' not in stream:
    raise ValueError('missing stream SHA')
  if 'base64' in stream:
    raw = base64.b64decode(stream['base64'],validate=True)
  elif 'path' in stream:
    nofollow_path(stream['path'])
    raw = Path(stream['path']).read_bytes()
  else:
    raise ValueError('missing stream bytes')
  if _digest(raw)!=stream['sha256'] or expected is not None and len(raw)!=expected:
    raise ValueError('stream identity mismatch')
  return {'actual_bytes':len(raw),'expected_bytes':expected,'sha256':_digest(raw)}


def audit_receipts(records):
  """Count executions, parent relationships and raw roles independently.

  Repeated identical execution rows and explicit record_type='reference' entries
  are references, never additional executions. Snapshot base64 cannot supply a
  missing stdout/stderr role. No assumptions about historical array lengths.
  """
  executions = {}
  references = []
  errors = []
  verified = []
  duplicates = 0
  snapshot_count = 0
  for index,record in enumerate(records):
    if record.get('record_type')=='reference':
      references.append((index,record)); continue
    key = record.get('execution_id')
    if not key or record.get('execution_kind') not in ('child','controller'):
      errors.append({'index':index,'error':'unknown execution schema'}); continue
    if key in executions:
      if executions[key] != record:
        errors.append({'index':index,'error':'conflicting duplicate execution'})
      else:
        duplicates += 2
      continue
    executions[key] = record
    snapshot_count += len(record.get('script_snapshots',()))
    for role in ('stdout','stderr'):
      if role not in record.get('streams',{}):
        errors.append({'index':index,'role':role,'error':'missing stream role'}); continue
      try:
        row=verify_stream(record['streams'][role])
        verified.append(dict(row,execution_id=key,role=role))
      except (OSError,ValueError) as error:
        errors.append({'index':index,'role':role,'error':str(error)})
    if set(record.get('streams',{}))-{'stdout','stderr'}:
      errors.append({'index':index,'error':'unknown stream role'})
  for index,ref in references:
    key,role=ref.get('execution_id'),ref.get('role')
    if key not in executions or role not in ('stdout','stderr'):
      errors.append({'index':index,'error':'reference target missing'}); continue
    try:
      value=verify_stream(ref['stream'])
      original=verify_stream(executions[key]['streams'][role])
      if (value['sha256'],value['actual_bytes'])!=(original['sha256'],original['actual_bytes']):
        raise ValueError('reference conflict')
      duplicates += 1
    except (KeyError,OSError,ValueError) as error:
      errors.append({'index':index,'error':str(error)})
  parents=[]
  for key,record in executions.items():
    parent=record.get('parent_id')
    if parent is not None:
      parents.append({'execution_id':key,'parent_id':parent,'parent_present':parent in executions})
  return {'success':not errors,'executions':len(executions),
          'by_kind':{kind:sum(r['execution_kind']==kind for r in executions.values()) for kind in ('child','controller')},
          'expected_stream_roles':2*len(executions),'verified_stream_roles':len(verified),
          'duplicate_stream_references':duplicates,'script_snapshots_not_streams':snapshot_count,
          'size_declared':sum(r['expected_bytes'] is not None for r in verified),
          'size_unknown':sum(r['expected_bytes'] is None for r in verified),
          'roles':verified,'parent_relations':parents,'errors':errors}
