"""Explicit leaves for the embedded assistant. Constructing this record does no I/O.

The services own their existing loops and resources. No factories are called by
this module; omitted leaves select the original production implementation.
"""
from dataclasses import dataclass, field
import socket
import threading
import time
from typing import Callable


@dataclass(frozen=True)
class RuntimeBindings:
  params_factory: Callable | None = None
  navigation_params: object | None = None
  sub_master_factory: Callable | None = None
  pub_master_factory: Callable | None = None
  new_message: Callable | None = None
  socket_factory: Callable = socket.socket
  wall_time: Callable = time.time
  monotonic: Callable = time.monotonic
  clock_ns: Callable = time.monotonic_ns
  stop_event: object = field(default_factory=threading.Event)
  route_stop_event: object = field(default_factory=threading.Event)
  heartbeat_endpoint: tuple[str, int] = ('0.0.0.0', 4211)
  lane_endpoint: tuple[str, int] = ('0.0.0.0', 4213)
  discovery_endpoint: tuple[str, int] = ('0.0.0.0', 4210)
  command_endpoint: tuple[str, int] = ('0.0.0.0', 7705)
  navigation_endpoint: tuple[str, int] = ('0.0.0.0', 7706)
  route_endpoint: tuple[str, int] = ('0.0.0.0', 7709)
  status_port: int = 7705
  lane_remote_port: int = 4212
  broadcast_ip: str | None = None
  local_ip: str | None = None
  transport_path: str = '/dev/shm/op_assistant_transport_v1.json'
  navigation_path: str = '/dev/shm/op_assistant_navigation_v1.json'
  goal_path: str | None = None
  boot_id: str | None = None
  bind_retry_initial: float = 0.1
  bind_retry_max: float = 1.0
  io_timeout: float = 0.2
  route_read_timeout: float = 5.0
  command_zmq_endpoint: str | None = 'tcp://127.0.0.1:7710'
  enable_legacy_debug: bool = True
  save_toggles: bool = True
