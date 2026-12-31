"""Owned UDP session for isolated assistant exchange; no subprocesses or control relay.

Constructors perform no I/O. start() binds only explicit loopback addresses (port0
by default). This reference transport is separate from the existing live OP ports.
"""
from dataclasses import dataclass
import ipaddress
import selectors
import socket
import threading
import time

from openpilot.selfdrive.experience.assistant.protocol import PacketRejected, status_reply_bytes
from openpilot.selfdrive.experience.assistant.status import AssistantStatus


@dataclass(frozen=True)
class SessionLimits:
  poll_s: float = 0.05
  min_reply_s: float = 0.2
  max_peers: int = 32

  def __post_init__(self):
    if not (0.005 <= self.poll_s <= 0.2 and 0.02 <= self.min_reply_s <= 10
            and type(self.max_peers) is int and 1 <= self.max_peers <= 128):
      raise ValueError('invalid session limits')


class AssistantSession:
  def __init__(self, bindings=None, status_provider=None, status_target=None,
               clock_ns=time.monotonic_ns, source_kind='unknown', limits=None):
    self.bindings = dict(bindings or {'heartbeat':('127.0.0.1',0)})
    if not self.bindings or self.bindings.keys() - {'heartbeat','lane','navigation','status','discovery'}:
      raise ValueError('invalid session roles')
    for host, port in self.bindings.values():
      if not ipaddress.ip_address(host).is_loopback or type(port) is not int or not 0 <= port <= 65535:
        raise ValueError('isolated sessions require explicit loopback addresses')
      if port in (4210,4211,4213,7705,7706,8889):
        raise ValueError('use independent ports, never live protocol ports')
    if status_target is not None:
      host, port = status_target
      if not ipaddress.ip_address(host).is_loopback or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('status target must be an explicit loopback endpoint')
      if port in (4210,4211,4213,7705,7706,8889):
        raise ValueError('status target cannot be a live protocol port')
    self.status_provider = status_provider
    self.status_target = status_target
    self.clock_ns = clock_ns
    self.source_kind = source_kind
    self.limits = limits or SessionLimits()
    self._guard = threading.RLock()
    self._thread = None
    self._stop = threading.Event()
    self._sockets = {}
    self._selector = None
    self._wake = None
    self._error = None
    self._reply_at = {}
    self.status = AssistantStatus(clock_ns=clock_ns, source_kind=source_kind,
                                  max_sources=self.limits.max_peers)
    self.status.stop()

  @property
  def addresses(self):
    with self._guard:
      return {role:sock.getsockname() for role,sock in self._sockets.items()}

  @property
  def worker_alive(self):
    return self._thread is not None and self._thread.is_alive()

  def start(self):
    with self._guard:
      if self.worker_alive:
        return self.addresses
      self.status = AssistantStatus(clock_ns=self.clock_ns, source_kind=self.source_kind,
                                    max_sources=self.limits.max_peers)
      self._stop.clear()
      self._error = None
      self._reply_at = {}
      try:
        self._selector = selectors.DefaultSelector()
        reader, writer = socket.socketpair()
        reader.setblocking(False)
        writer.setblocking(False)
        self._wake = (reader, writer)
        self._selector.register(reader, selectors.EVENT_READ, 'wake')
        for role, endpoint in self.bindings.items():
          sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
          try:
            sock.bind(endpoint)
            sock.setblocking(False)
            self._selector.register(sock, selectors.EVENT_READ, role)
            self._sockets[role] = sock
          except BaseException:
            sock.close()
            raise
        self._thread = threading.Thread(target=self._run, name='op-assistant-session', daemon=False)
        self._thread.start()
        return self.addresses
      except BaseException:
        self._close_owned()
        self.status.stop()
        raise

  def _close_owned(self):
    for sock in self._sockets.values():
      sock.close()
    self._sockets = {}
    if self._wake is not None:
      for sock in self._wake:
        sock.close()
      self._wake = None
    if self._selector is not None:
      self._selector.close()
      self._selector = None

  def stop(self, timeout=2.0):
    if not 0 < timeout <= 2.0:
      raise ValueError('stop timeout must be0..2seconds')
    with self._guard:
      self._stop.set()
      if self._wake is not None:
        try:
          self._wake[1].send(b'x')
        except (OSError, BlockingIOError):
          pass
      thread = self._thread
    if thread is not None and thread is not threading.current_thread():
      thread.join(timeout)
      if thread.is_alive():
        raise TimeoutError('assistant session worker did not stop')
    with self._guard:
      self._close_owned()
      self.status.stop()
      self._thread = None

  close = stop

  def __enter__(self):
    self.start()
    return self

  def __exit__(self, *_):
    self.stop()

  def _reply(self, sock, peer):
    if self.status_provider is None:
      return
    now = self.clock_ns()
    previous = self._reply_at.get(peer)
    if previous is not None and now-previous < int(self.limits.min_reply_s*1e9):
      self.status.reject('status', 'reply_rate_limited')
      return
    if peer not in self._reply_at and len(self._reply_at) >= self.limits.max_peers:
      self.status.reject('status', 'reply_peer_capacity')
      return
    # A claimed IP/port in the heartbeat never selects a network target.
    target = peer if self.status_target is None else self.status_target
    if target[0] != peer[0]:
      self.status.reject('status', 'reply_peer_mismatch')
      return
    try:
      payload = status_reply_bytes(self.status_provider())
      sock.sendto(payload, target)
    except PacketRejected as exc:
      self.status.reject('status', exc.reason)
      return
    except (OSError, ValueError, TypeError):
      self.status.reject('status', 'status_provider_or_send_failed')
      return
    self._reply_at[peer] = now
    self.status.record_sent('status')

  def _run(self):
    try:
      while not self._stop.is_set():
        for key, _ in self._selector.select(self.limits.poll_s):
          if self._stop.is_set():
            break
          if key.data == 'wake':
            try:
              key.fileobj.recv(256)
            except BlockingIOError:
              pass
            continue
          try:
            raw, peer = key.fileobj.recvfrom(16385)
          except BlockingIOError:
            continue
          packet = self.status.observe(key.data, raw, str(peer))
          if packet is not None and packet.kind == 'heartbeat':
            self._reply(key.fileobj, peer)
    except Exception as exc:
      self._error = type(exc).__name__
      self.status.reject('heartbeat', 'transport_worker_failed')
    finally:
      self._stop.set()
      self.status.stop()
      with self._guard:
        self._close_owned()

  def snapshot(self):
    result = self.status.snapshot()
    result['transport_worker'] = {'alive':self.worker_alive, 'error':self._error,
                                  'bound_roles':list(self.addresses)}
    return result
