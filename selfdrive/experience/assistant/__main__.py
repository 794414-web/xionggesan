"""Offline tools for assistant diagnostics and safe protocol replay.

For a receiver, use an isolated session (default loopback ephemeral port):

    python -m selfdrive.experience.assistant --listen heartbeat

Nothing listens on vehicle/app ports by default. Reads never access Params or the
8889 parameter API. A fixture marked historical/synthetic cannot be promoted to
an authenticated App/vehicle source merely by replaying it on UDP.
"""
import argparse
import json
import sys
from pathlib import Path

from openpilot.selfdrive.experience.assistant.diagnostics import diagnose_snapshot
from openpilot.selfdrive.experience.ui.assistant_status import diagnostic_json, render_assistant_status
from openpilot.selfdrive.experience.assistant.protocol import PacketRejected, decode_packet
from openpilot.selfdrive.experience.assistant.session import AssistantSession
from openpilot.selfdrive.experience.navigation.replay import replay_capture
from openpilot.selfdrive.experience.assistant.status import AssistantStatus


def main(argv=None):
  parser=argparse.ArgumentParser(description=__doc__)
  action=parser.add_mutually_exclusive_group(required=True)
  action.add_argument('--diagnose',action='store_true',help='read-only versioned status snapshots')
  action.add_argument('--decode',metavar='ROLE=JSON_PATH',help='decode one exact JSON fixture without network')
  action.add_argument('--replay-pcap',metavar='PCAP',help='read-only supported Linux SLL PCAP replay')
  action.add_argument('--listen',choices=('heartbeat',),help='isolated loopback status responder')
  parser.add_argument('--transport-snapshot')
  parser.add_argument('--navigation-snapshot')
  parser.add_argument('--seconds',type=float,default=60.0)
  parser.add_argument('--source-kind',choices=('historical_replay','synthetic'),default='historical_replay')
  args=parser.parse_args(argv)
  if args.diagnose:
    kwargs={}
    if args.transport_snapshot:kwargs['transport_path']=args.transport_snapshot
    if args.navigation_snapshot:kwargs['navigation_path']=args.navigation_snapshot
    print(json.dumps(diagnose_snapshot(**kwargs),ensure_ascii=False,indent=2,allow_nan=False));return 0
  if args.decode:
    role,sep,path=args.decode.partition('=')
    if not sep:parser.error('--decode needs ROLE=JSON_PATH')
    try:
      result=decode_packet(role,Path(path).read_bytes())
    except (OSError,PacketRejected) as exc:
      print(json.dumps({'accepted':False,'reason':getattr(exc,'reason','fixture_read_failed')}));return 1
    print(json.dumps({'accepted':True,'role':result.role,'kind':result.kind,'source_kind':result.source_kind_override or args.source_kind,
                      'producer_time':None,'sequence':result.sequence,'payload_sha256':result.sha256,
                      'summary':result.summary},ensure_ascii=False,allow_nan=False));return 0
  if args.replay_pcap:
    state=AssistantStatus(source_kind='historical_replay')
    receipt=replay_capture(args.replay_pcap,state)
    print(json.dumps({'capture':receipt,'status':state.snapshot()},ensure_ascii=False,allow_nan=False,indent=2))
    return 0 if receipt['complete'] else 1
  if not (0.1<=args.seconds<=600):parser.error('--seconds must be 0.1..600')
  session=AssistantSession(source_kind=args.source_kind)
  try:
    addresses=session.start()
    print(json.dumps({'state':'listening','roles':addresses,'live_ports_used':False},ensure_ascii=False),flush=True)
    import time
    deadline=time.monotonic()+args.seconds
    while time.monotonic()<deadline:
      time.sleep(min(0.25,deadline-time.monotonic()))
    print(json.dumps(session.snapshot(),ensure_ascii=False,allow_nan=False),flush=True)
    return 0
  finally:
    session.stop()

if __name__=='__main__':raise SystemExit(main())
