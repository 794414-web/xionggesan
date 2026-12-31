"""Read-only PCAP/SLL UDP replay. No sockets, subprocesses or original-file writes."""
from dataclasses import dataclass
import hashlib
import ipaddress
from pathlib import Path
import stat
import struct

from openpilot.selfdrive.experience.assistant.protocol import ROLE_PORTS
from openpilot.selfdrive.experience.contracts import SourceStamp


@dataclass(frozen=True)
class CapturedDatagram:
  packet_index: int
  captured_wall_ns: int
  source_ip: str
  source_port: int
  destination_ip: str
  destination_port: int
  payload: bytes

  @property
  def role(self):
    return next((role for role, port in ROLE_PORTS.items()
                 if port == self.destination_port and role != 'configuration'), None)


def _udp_from_sll(packet):
  if len(packet) < 44 or packet[14:16] != b'\x08\x00':
    return None
  ip = packet[16:]
  ihl = (ip[0]&15)*4
  if ip[0]>>4 != 4 or ihl < 20 or len(ip) < ihl+8 or ip[9] != 17:
    return None
  total = struct.unpack_from('!H', ip, 2)[0]
  if total > len(ip) or total < ihl+8 or struct.unpack_from('!H',ip,6)[0]&0x3fff:
    return None
  sport, dport, length, _ = struct.unpack_from('!HHHH', ip, ihl)
  if length < 8 or ihl+length != total:
    return None
  return str(ipaddress.ip_address(ip[12:16])), sport, str(ipaddress.ip_address(ip[16:20])), dport, ip[ihl+8:total]


def read_capture(path, max_bytes=64*1024*1024, max_packets=200000):
  """Return complete datagrams plus explicit gaps; a truncated tail is never PASS."""
  path = Path(path)
  before = path.lstat()
  if not stat.S_ISREG(before.st_mode) or path.is_symlink() or before.st_size > max_bytes:
    raise ValueError('capture must be a bounded regular file')
  raw = path.read_bytes()
  if len(raw) < 24:
    raise ValueError('incomplete PCAP header')
  layouts = {b'\xd4\xc3\xb2\xa1':('<',1000), b'\xa1\xb2\xc3\xd4':('>',1000),
             b'\x4d\x3c\xb2\xa1':('<',1), b'\xa1\xb2\x3c\x4d':('>',1)}
  if raw[:4] not in layouts:
    raise ValueError('unsupported PCAP format')
  endian, fraction_ns = layouts[raw[:4]]
  major, minor, _, _, snaplen, linktype = struct.unpack_from(endian+'HHIIII', raw, 4)
  if (major,minor) != (2,4) or linktype != 113 or not 1 <= snaplen <= 1024*1024:
    raise ValueError('expected PCAP2.4 Linux cooked SLL link113')
  offset, count = 24, 0
  packets, gaps = [], []
  while offset < len(raw):
    if count >= max_packets:
      raise ValueError('capture packet budget exceeded')
    if len(raw)-offset < 16:
      gaps.append({'offset':offset,'reason':'truncated_record_header'});break
    seconds, fraction, included, original = struct.unpack_from(endian+'IIII', raw, offset)
    offset += 16
    if included > snaplen or included > original or included > 65536:
      gaps.append({'offset':offset-16,'reason':'invalid_record_length'});break
    if len(raw)-offset < included:
      gaps.append({'offset':offset,'reason':'truncated_packet_body','declared':included,'available':len(raw)-offset});break
    packet = raw[offset:offset+included]
    offset += included
    count += 1
    if included != original:
      gaps.append({'packet_index':count,'reason':'snaplen_truncated_packet'});continue
    fields = _udp_from_sll(packet)
    if fields is not None:
      packets.append(CapturedDatagram(count,seconds*1_000_000_000+fraction*fraction_ns,*fields))
  after = path.lstat()
  if (before.st_dev,before.st_ino,before.st_mtime_ns,before.st_size) != (after.st_dev,after.st_ino,after.st_mtime_ns,after.st_size):
    raise RuntimeError('capture changed during read')
  return packets, {'sha256':hashlib.sha256(raw).hexdigest(),'linktype':linktype,
                   'complete_records':count,'udp_datagrams':len(packets),'parse_gaps':gaps,
                   'complete':not gaps,'originals_readonly':True}


def replay_capture(path, status):
  """Decode existing packets into diagnostics, always labelled historical replay.

  Capture wall time is retained as evidence only. Legacy packets do not acquire a
  producer clock by being replayed, so their SourceStamp.source_time_ns stays None.
  """
  packets, receipt = read_capture(path)
  counts = {}
  for packet in packets:
    role = packet.role
    if role is None:
      continue
    stamp = SourceStamp('pcap:'+packet.source_ip, 'historical_replay', status.clock_domain,
                        None, sequence=None, epoch_id=status.epoch_id)
    accepted = status.observe(role,packet.payload,packet.source_ip,stamp)
    key = role+':'+('accepted' if accepted is not None else 'rejected')
    counts[key] = counts.get(key,0)+1
  receipt['role_results'] = counts
  receipt['navigation_present_in_this_capture'] = bool(counts.get('navigation:accepted'))
  receipt['scope'] = 'only this retained capture; no claim that the whole workspace lacks TBT'
  return receipt
