"""Finite capture/identity CLI. Run from a CP source root or use --root explicitly."""
from pathlib import Path
import argparse
import base64
import json
import os
import sys

from .capture import capture_command, receipt_exit
from .identity import file_identity

CP = Path(__file__).resolve().parents[2]


def parser():
  cli = argparse.ArgumentParser(description=__doc__)
  commands = cli.add_subparsers(dest='command', required=True)
  for name in ('selftest','run','identity'):
    p = commands.add_parser(name)
    p.add_argument('--output-new',required=True,help='new exclusive directory; relative to current cwd')
    if name=='run':
      p.add_argument('--contract',required=True)
    if name=='identity':
      p.add_argument('--inputs',required=True,help='JSON array of exact paths or {root, paths}')
  return cli


def main(argv=None):
  args = parser().parse_args(argv)
  executable = str(Path(sys.executable).absolute())
  own = [Path(__file__),Path(__file__).with_name('capture.py'),Path(__file__).with_name('identity.py'),
         Path(__file__).with_name('contracts.json')]
  if args.command=='identity':
    index=Path(args.inputs).absolute()
    # Parsing/hashing happens inside the pre-captured child, including malformed JSON.
    code = ('import json;from pathlib import Path;from tools.verification.identity import verify_paths;'
            'v=json.loads(Path('+repr(str(index))+').read_bytes());'
            'r=verify_paths(v if isinstance(v,list) else v["paths"],root='+repr(str(CP))+' if isinstance(v,list) else v.get("root",'+repr(str(CP))+'));'
            'print(json.dumps(r,ensure_ascii=True));raise SystemExit(0 if r["success"] else 1)')
    requested=[executable,'-B','-c',code]
    inputs=[*own,index]
    record=capture_command(requested,output_new=args.output_new,cwd=CP,inputs=inputs,
                           timeout=60,network='deny')
  else:
    with Path(__file__).with_name('contracts.json').open(encoding='utf-8') as stream:
      registry=json.load(stream)
    name='verification-tools' if args.command=='selftest' else args.contract
    if name not in registry['contracts']:
      # Rejection is recorded, including stderr, without running the requested target.
      code='raise SystemExit('+repr('unknown or non-local verification contract: '+name)+')'
      record=capture_command([executable,'-B','-c',code],output_new=args.output_new,cwd=CP,inputs=own)
    else:
      spec=registry['contracts'][name]
      target=CP/spec['script']
      input_paths=[*own,target,*(CP/n for n in spec['inputs']),
                   *(CP.parents[1]/n for n in spec.get('workspace_inputs',()))]
      # Stable source identities are inputs, never script-snapshot stream roles.
      requested=[executable,'-B',str(target),*spec.get('arguments',())]
      record=capture_command(requested,output_new=args.output_new,cwd=CP,inputs=input_paths,
                             timeout=spec['timeout_seconds'],network=spec['network'],
                             nested_capture=spec['nested_capture'])
      record_level=spec['levels']
      # The exact receipt is already closed/immutable; presentation is separate.
      print(json.dumps({'contract':name,'levels':record_level,'scope':spec['scope']},ensure_ascii=True))
  sys.stdout.buffer.write(base64.b64decode(record['streams']['stdout']['base64']))
  sys.stderr.buffer.write(base64.b64decode(record['streams']['stderr']['base64']))
  print(json.dumps({'execution_id':record['execution_id'],'actual_exit_code':record['actual_exit_code'],
                    'status':record['status'],'output_paths':record['output_paths'],
                    'receipt':file_identity(Path(args.output_new)/'receipt.json'),
                    'native_vehicle':'not_run'},ensure_ascii=True))
  return receipt_exit(record)


if __name__=='__main__':
  raise SystemExit(main())
