import fcntl
import json
import math
import os
import socket
import struct
import subprocess
import threading
import time
import traceback
import numpy as np
import zmq

try:
  from openpilot.selfdrive.carrot.remote_command_guard import reject_7710_request
except ImportError:
  from remote_command_guard import reject_7710_request
from cereal import log
import urllib.request
import urllib.error
import ssl

import cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.filter_simple import MyMovingAverage
from openpilot.system.hardware import PC, TICI
from openpilot.selfdrive.navd.helpers import Coordinate
from opendbc.car.common.conversions import Conversions as CV

from openpilot.selfdrive.carrot.carrot_serv import CarrotServ, NAV_HZ
from openpilot.selfdrive.carrot.amap_navi import AmapNaviServ, lock as amap_lock  # 哪吒 OP 助手
from openpilot.selfdrive.carrot.carrot_speed import CarrotSpeed
from openpilot.selfdrive.experience.assistant.status import AssistantStatus
from openpilot.selfdrive.experience.assistant.diagnostics import SnapshotWriter, NAVIGATION_PATH
from openpilot.selfdrive.experience.contracts import SourceStamp
from openpilot.selfdrive.experience.navigation.tbt import INT_FIELDS, NUMBER_FIELDS, TEXT_FIELDS, NAV_INPUT_KEYS
from openpilot.selfdrive.experience.assistant.runtime import RuntimeBindings
from openpilot.selfdrive.experience.assistant.speed import AssistantSpeed

from openpilot.common.gps import get_gps_location_service

try:
  from shapely.geometry import LineString
  SHAPELY_AVAILABLE = True
except ImportError:
  SHAPELY_AVAILABLE = False

NetworkType = log.DeviceState.NetworkType

################ CarrotNavi
## 국가법령정보센터: 도로설계기준
#V_CURVE_LOOKUP_BP = [0., 1./800., 1./670., 1./560., 1./440., 1./360., 1./265., 1./190., 1./135., 1./85., 1./55., 1./30., 1./15.]
#V_CRUVE_LOOKUP_VALS = [300, 150, 120, 110, 100, 90, 80, 70, 60, 50, 45, 35, 30]
V_CURVE_LOOKUP_BP = [0., 1./800., 1./670., 1./560., 1./440., 1./360., 1./265., 1./190., 1./135., 1./85., 1./55., 1./30., 1./25.]
V_CRUVE_LOOKUP_VALS = [300, 150, 120, 110, 100, 90, 80, 70, 60, 50, 40, 15, 5]

# Haversine formula to calculate distance between two GPS coordinates
#haversine_cache = {}
def haversine(lon1, lat1, lon2, lat2):
    #key = (lon1, lat1, lon2, lat2)
    #if key in haversine_cache:
    #    return haversine_cache[key]

    R = 6371000  # Radius of Earth in meters
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    distance = 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    #haversine_cache[key] = distance
    return distance


# Get the closest point on a segment between two coordinates
def closest_point_on_segment(p1, p2, current_position):
    x1, y1 = p1
    x2, y2 = p2
    px, py = current_position

    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return p1  # p1 and p2 are the same point

    # Parameter t is the projection factor onto the line segment
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))  # Clamp t to the segment

    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    return (closest_x, closest_y)


# Get path after a certain distance from the current position
def get_path_after_distance(start_index, coordinates, current_position, distance_m):
    total_distance = 0
    path_after_distance = []
    closest_index = -1
    closest_point = None
    min_distance = float('inf')

    start_index = max(0, start_index - 2)

    # 가까운 점만 탐색하도록 수정
    for i in range(start_index, len(coordinates) - 1):
        p1 = coordinates[i]
        p2 = coordinates[i + 1]
        candidate_point = closest_point_on_segment(p1, p2, current_position)
        distance = haversine(current_position[0], current_position[1], candidate_point[0], candidate_point[1])

        if distance < min_distance:
            min_distance = distance
            closest_point = candidate_point
            closest_index = i
        elif distance > min_distance and min_distance < 10:
            break

    start_index = closest_index
    # Start from the closest point and calculate the path after the specified distance
    if closest_index != -1:
        path_after_distance.append(closest_point)

        path_after_distance.append(coordinates[closest_index + 1])
        total_distance = haversine(closest_point[0], closest_point[1], coordinates[closest_index + 1][0],
                                   coordinates[closest_index + 1][1])

        # Traverse the path forward from the next point
        for i in range(closest_index + 1, len(coordinates) - 1):
            coord1 = coordinates[i]
            coord2 = coordinates[i + 1]
            segment_distance = haversine(coord1[0], coord1[1], coord2[0], coord2[1])

            if total_distance + segment_distance >= distance_m and segment_distance > 0:
                remaining_distance = distance_m - total_distance
                ratio = remaining_distance / segment_distance
                interpolated_lon = coord1[0] + ratio * (coord2[0] - coord1[0])
                interpolated_lat = coord1[1] + ratio * (coord2[1] - coord1[1])
                path_after_distance.append((interpolated_lon, interpolated_lat))
                break

            total_distance += segment_distance
            path_after_distance.append(coord2)

    return path_after_distance, start_index, closest_point


def calculate_angle(point1, point2):
    delta_lon = point2[0] - point1[0]
    delta_lat = point2[1] - point1[1]
    return math.degrees(math.atan2(delta_lat, delta_lon))

# Convert GPS coordinates to relative x, y coordinates based on a reference point and heading
def gps_to_relative_xy(gps_path, reference_point, heading_deg):
    ref_lon, ref_lat = reference_point
    relative_coordinates = []

    # Convert heading from degrees to radians
    heading_rad = math.radians(heading_deg)

    for lon, lat in gps_path:
        # Convert lat/lon differences to meters (assuming small distances for simple approximation)
        x = (lon - ref_lon) * 40008000 * math.cos(math.radians(ref_lat)) / 360
        y = (lat - ref_lat) * 40008000 / 360

        # Rotate coordinates based on the heading angle to align with the car's direction
        x_rot = x * math.cos(heading_rad) - y * math.sin(heading_rad)
        y_rot = x * math.sin(heading_rad) + y * math.cos(heading_rad)

        relative_coordinates.append((y_rot, x_rot))

    return relative_coordinates


# Calculate curvature given three points using a faster vector-based method
#curvature_cache = {}
def calculate_curvature(p1, p2, p3):
    #key = (p1, p2, p3)
    #if key in curvature_cache:
    #    return curvature_cache[key]

    v1 = (p2[0] - p1[0], p2[1] - p1[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])

    cross_product = v1[0] * v2[1] - v1[1] * v2[0]
    len_v1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
    len_v2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

    if len_v1 * len_v2 == 0:
        curvature = 0
    else:
        curvature = cross_product / (len_v1 * len_v2 * len_v1)

    #curvature_cache[key] = curvature
    return curvature

class CarrotMan:
  def __init__(self, *, runtime=None, autostart=True):
    print("************************************************CarrotMan init************************************************")
    self.runtime = RuntimeBindings() if runtime is None else runtime
    self.stop_event = self.runtime.stop_event
    self._threads = []
    self._sockets = set()
    self._resource_lock = threading.RLock()
    self._navigation_worker = None
    self.route_ready = threading.Event()
    self.navigation_ready = threading.Event()
    self.route_endpoint = None
    self.navigation_endpoint = None
    self.route_error = None
    self.route_bind_attempts = 0
    self.worker_errors = {}
    self._started = False
    self.is_running = False
    params_factory = self.runtime.params_factory or Params
    self.params = params_factory()
    self.params_memory = params_factory("/dev/shm/params")
    self.gps_location_service = get_gps_location_service(self.params)
    self.sm = (self.runtime.sub_master_factory or messaging.SubMaster)(['deviceState', 'carState', 'controlsState', 'radarState', 'longitudinalPlan', 'modelV2', 'selfdriveState', 'carControl', 'navRouteNavd', self.gps_location_service, 'navInstruction'])
    self.pm = (self.runtime.pub_master_factory or messaging.PubMaster)(['carrotMan', "navRoute", "navInstructionCarrot"])

    self.carrot_serv = CarrotServ()
    if self.runtime.goal_path is not None:
      from pathlib import Path
      self.carrot_serv._goal_publisher.path = Path(self.runtime.goal_path)
    self._assistant_navigation_status = None
    self._assistant_navigation_writer = None
    try:
      self._assistant_navigation_status = AssistantStatus(source_kind='app_native', clock_ns=self.runtime.clock_ns)
      self._assistant_navigation_writer = SnapshotWriter(self.runtime.navigation_path, 'navigation',
        clock_ns=self.runtime.clock_ns, boot_id=self.runtime.boot_id)
    except Exception:
      self._assistant_navigation_status = None
      self._assistant_navigation_writer = None
    # 哪吒 OP 助手：端口(4210/4211/4213)的唯一属主就在 carrot_man 里。
    # 不能改成 start_net=False —— 那样 shared_data 永远是空默认值，
    # 盲区/车道/命令全部丢失；而 amapNavi 消息里也没有 lat_a/max_curve，
    # 拆进程会让 carrot_man -> amap_navi 这条反向数据链断掉。
    # 独立进程 amap_navi 已在 process_config.py 里停用，避免抢端口。
    self.amap_navi = AmapNaviServ(runtime=self.runtime, autostart=False)
    self.shared_cmd_index_last = -1

    self.show_panda_debug = False
    self.broadcast_ip = self.runtime.broadcast_ip
    self.broadcast_port = self.runtime.status_port
    self.carrot_man_port = self.runtime.navigation_endpoint[1]
    self.connection = None

    self.ip_address = self.runtime.local_ip or "0.0.0.0"
    self.remote_addr = None

    self.turn_speed_last = 250
    self.curvatureFilter = MyMovingAverage(20)
    self.carrot_curve_speed_params()

    self.navi_points = []
    self.navi_points_start_index = 0
    self.navi_points_active = False
    self.navd_active = False

    self.active_carrot_last = False

    self.is_metric = self.params.get_bool("IsMetric")
    if autostart:
      self.start()

  def _socket(self, *args, **kwargs):
    sock = self.runtime.socket_factory(*args, **kwargs)
    with self._resource_lock:
      if self.stop_event.is_set():
        sock.close()
        raise OSError('CarrotMan stopped')
      self._sockets = {old for old in self._sockets if old.fileno() >= 0}
      self._sockets.add(sock)
    return sock

  def _start_worker(self, target):
    def run():
      if self.stop_event.is_set():
        return
      try:
        target()
      except OSError as exc:
        if not self.stop_event.is_set():
          self.worker_errors[target.__name__] = type(exc).__name__
          raise
      except Exception as exc:
        self.worker_errors[target.__name__] = type(exc).__name__
        raise
    thread = threading.Thread(target=run, name='carrot-' + target.__name__, daemon=True)
    with self._resource_lock:
      if self.stop_event.is_set():
        return None
      self._threads = [old for old in self._threads if old.is_alive()]
      self._threads.append(thread)
      thread.start()
    return thread

  def start(self):
    if self._started:
      return
    if self.stop_event.is_set():
      raise RuntimeError('stopped CarrotMan cannot restart; construct a new runtime')
    self._started = self.is_running = True
    if self.broadcast_ip is None:
      self.broadcast_ip = self.get_broadcast_address()
    if self._assistant_navigation_writer is not None:
      self._assistant_navigation_writer.publish(self._assistant_navigation_status, force=True)
    self.amap_navi.start()
    if self.runtime.command_zmq_endpoint is not None:
      self.carrot_zmq_thread = self._start_worker(self.carrot_cmd_zmq)
    if self.runtime.enable_legacy_debug:
      self.carrot_panda_debug_thread = self._start_worker(self.carrot_panda_debug)
    self.carrot_route_thread = self._start_worker(self.carrot_route)
    self._start_worker(self.carrot_man_thread)
    self._start_worker(self.broadcast_version_info)

  def stop(self, timeout=5.0):
    self.is_running = False
    self.stop_event.set()
    with self._resource_lock:
      for sock in self._sockets:
        try:
          sock.close()
        except OSError:
          pass
      self._sockets.clear()
    amap_stopped = self.amap_navi.stop(timeout)
    deadline = time.monotonic() + timeout
    for thread in self._threads:
      if thread is not threading.current_thread():
        thread.join(max(0.0, deadline - time.monotonic()))
    self.route_ready.clear()
    self.navigation_ready.clear()
    if self._assistant_navigation_status is not None:
      self._assistant_navigation_status.stop()
    if self._assistant_navigation_writer is not None:
      self._assistant_navigation_writer.publish(self._assistant_navigation_status, force=True)
      self._assistant_navigation_writer.close()
    return amap_stopped and not any(thread.is_alive() for thread in self._threads)

  def get_data_amap_navi(self):
    """amap_navi -> carrot_serv（哪吒 App 的盲区/车道/命令）

    整段包 try：amap_navi 出任何问题都不应影响 carrot_man 主循环，
    否则每帧抛异常会跳过 make_send_message()，连带 carrot 广播一起断。
    错误只报一次，避免刷屏。
    """
    try:
      sd = self.amap_navi.shared_data
      self.carrot_serv.ext_blinker = sd.ext_blinker
      self.carrot_serv.ext_state = sd.ext_state
      self.carrot_serv.left_lane = True if sd.left_lane > 0 else False
      self.carrot_serv.right_lane = True if sd.right_lane > 0 else False
      self.carrot_serv.left_blind = sd.left_blind
      self.carrot_serv.right_blind = sd.right_blind
      self.carrot_serv.lidar_lblind = sd.lidar_lblind
      self.carrot_serv.lidar_rblind = sd.lidar_rblind
      self.carrot_serv.lidar_car_lblind = sd.lidar_car_lblind
      self.carrot_serv.lidar_car_rblind = sd.lidar_car_rblind
      self.carrot_serv.lidar_lvalid = sd.lidar_l
      self.carrot_serv.lidar_rvalid = sd.lidar_r
      self.carrot_serv.lf_drel = sd.main_lf_drel
      self.carrot_serv.lb_drel = sd.main_lb_drel
      self.carrot_serv.rf_drel = sd.main_rf_drel
      self.carrot_serv.rb_drel = sd.main_rb_drel
      self.carrot_serv.lf_vrel = sd.lf_vrel
      self.carrot_serv.lb_vrel = sd.lb_vrel
      self.carrot_serv.rf_vrel = sd.rf_vrel
      self.carrot_serv.rb_vrel = sd.rb_vrel

      # 控制命令（TURN 已在 amap_navi 里映射成 LANECHANGE）
      # Read the same tuple amap_navi wrote under its lock, without blocking navigation.
      if amap_lock.acquire(blocking=False):
        try:
          if self.shared_cmd_index_last != sd.cmd_index:
            self.shared_cmd_index_last = sd.cmd_index
            self.carrot_serv.command = (sd.cmd_index, sd.remote_cmd, sd.remote_arg, time.monotonic())
        finally:
          amap_lock.release()

      self.amap_navi.shared_data.showDebugLog = self.carrot_serv.showDebugLog
      self._amap_bridge_ok = True
    except Exception as e:
      if not getattr(self, "_amap_bridge_err_logged", False):
        self._amap_bridge_err_logged = True
        print(f"get_data_amap_navi failed (只报一次): {type(e).__name__}: {e}")
      # 出错时把盲区标志复位，避免沿用上一次的残留值挡住变道
      self.carrot_serv.left_lane = False
      self.carrot_serv.right_lane = False
      self.carrot_serv.left_blind = False
      self.carrot_serv.right_blind = False
      self.carrot_serv.lidar_lblind = False
      self.carrot_serv.lidar_rblind = False

  def update_amap_navi(self):
    """carrot_serv -> amap_navi"""
    try:
      self.amap_navi.shared_data.roadcate = getattr(self.carrot_serv, "roadcate", None)
      self.amap_navi.shared_data.lat_a = getattr(self, "lat_a", None)
      self.amap_navi.shared_data.max_curve = getattr(self, "max_curve", None)
    except Exception:
      pass

  def get_broadcast_address(self):
    if self.runtime.broadcast_ip is not None:
      return self.runtime.broadcast_ip
 # 修改为支持PC的多接口检测
    if PC:
        interfaces = ['wlan0', 'eth0', 'enp0s3', 'br0']  # 常见PC接口
        for iface in interfaces:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                    ip = fcntl.ioctl(
                        s.fileno(),
                        0x8919,  # SIOCGIFBRDADDR
                        struct.pack('256s', iface.encode('utf-8')[:15])
                    )[20:24]
                    return socket.inet_ntoa(ip)
            except Exception:
                continue
        return "255.255.255.255"  # 回退地址
    else:
      iface = b'wlan0'
    try:
      with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        ip = fcntl.ioctl(
          s.fileno(),
          0x8919,
          struct.pack('256s', iface)
        )[20:24]
        return socket.inet_ntoa(ip)
    except (OSError, Exception):
      return None

  def get_local_ip(self):
      if self.runtime.local_ip is not None:
          return self.runtime.local_ip
      try:
          # 외부 서버와의 연결을 통해 로컬 IP 확인
          with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
              s.connect(("8.8.8.8", 80))  # Google DNS로 연결 시도
              return s.getsockname()[0]
      except Exception as e:
          return f"Error: {e}"

    
  # 브로드캐스트 메시지 전송
  def broadcast_version_info(self):
    sock = self._socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    sock.setblocking(False)  # Status is best effort. Never wait for a full UDP buffer.
    frame = 0
    if self.runtime.save_toggles:
      self.save_toggle_values()

    carrot_speed = CarrotSpeed(neighbor_ring=3)
    self.params_memory.put_int_nonblocking("CarrotSpeed", 0)

    period = 1. / NAV_HZ
    clock = self.runtime.monotonic
    phone_gps_frame = self.carrot_serv.phone_gps_frame
    carrot_speed_active_count = 0
    self.v_cruise_last = 0
    self.long_active = False
    self.v_cruise_change = 0
    self._last_vt = 0.0
    self.gas_pressed_count = 0
    self.brake_pressed_count = 0
    self._last_viz_t = 0.0

    while self.is_running:
      started = clock()
      stage = 'inputs'
      try:
        self.sm.update(0)
        if self.sm.updated['navRouteNavd']:
          self.send_routes(self.sm['navRouteNavd'].coordinates, True)
        remote_addr = self.remote_addr
        remote_ip = remote_addr[0] if remote_addr is not None else ""
        inputs_done = clock()
        stage = 'route'
        vturn_speed = self.carrot_curve_speed(self.sm)
        coords, distances, route_speed = self.carrot_navi_route()

        #print("coords=", coords)
        #print("curvatures=", curvatures)
        route_done = clock()
        stage = 'publish'
        self.carrot_serv.update_navi(remote_ip, self.sm, self.pm, vturn_speed, coords, distances, route_speed, self.gps_location_service)
        published = clock()
        stage = 'bridge'

        if phone_gps_frame != self.carrot_serv.phone_gps_frame:
          phone_gps_frame = self.carrot_serv.phone_gps_frame
          carrot_speed_active_count = 10
        else:
          carrot_speed_active_count -= 1

        if carrot_speed_active_count > 0:
          self.carrot_speed_serv(carrot_speed, frame)

        # 哪吒 OP 助手：盲区/车道/命令每帧同步（20Hz）。
        # 原来这两行在 frame%20 块里，实际只有 1Hz —— 变道命令最多延迟 1 秒才进 desire，
        # 盲区也会滞后 1 秒。函数本身只是属性赋值（内部已包 try），20Hz 开销可忽略。
        self.get_data_amap_navi()
        self.update_amap_navi()

        bridge_done = clock()
        stage = 'status'
        if frame % NAV_HZ == 0 or remote_addr is not None:
          try:
            self.broadcast_ip = self.get_broadcast_address() if remote_addr is None else remote_addr[0]
            if not PC:
              ip_address = socket.gethostbyname(socket.gethostname())
            else:
              ip_address = self.get_local_ip()
            if ip_address != self.ip_address:
              self.ip_address = ip_address
              self.remote_addr = None
            self.params_memory.put_nonblocking("NetworkAddress", self.ip_address)

            msg = self.make_send_message()
            if self.broadcast_ip is not None:
              dat = msg.encode('utf-8')
              try:
                sock.sendto(dat, (self.broadcast_ip, self.broadcast_port))
              except BlockingIOError:
                self.worker_errors['broadcast_send'] = 'BlockingIOError'
            #for i in range(1, 255):
            #  ip_tuple = socket.inet_aton(self.broadcast_ip)
            #  new_ip = ip_tuple[:-1] + bytes([i])
            #  address = (socket.inet_ntoa(new_ip), self.broadcast_port)
            #  sock.sendto(dat, address)

            if remote_addr is None:
              print(f"Broadcasting: {self.broadcast_ip}") #:{msg}")
              if not self.navd_active:
                #print("clear path_points: navd_active: ", self.navd_active)
                self.navi_points = []
                self.navi_points_active = False

          except Exception as e:
            if not self.stop_event.is_set():
              self.worker_errors['broadcast_send'] = type(e).__name__
            if self.connection:
              self.connection.close()
            self.connection = None
            print(f"##### broadcast_error...: {e}")
            traceback.print_exc()

        frame += 1
      except Exception as e:
        if not self.stop_event.is_set():
          self.worker_errors['broadcast'] = type(e).__name__
        print(f"navigation error t={clock():.3f} stage={stage} kind={type(e).__name__}")
        traceback.print_exc()
        if self.stop_event.wait(1):
          break
        continue

      # Fresh snapshots only: never repay missed periods by emitting a burst of
      # stale states. A failed iteration also starts a new period on recovery.
      finished = clock()
      elapsed = finished - started
      if elapsed >= .25:
        print(f"navigation delay t={finished:.3f} inputs={inputs_done-started:.3f} "
              f"route={route_done-inputs_done:.3f} publish={published-route_done:.3f} "
              f"bridge={bridge_done-published:.3f} status={finished-bridge_done:.3f}")
      if self.stop_event.wait(period - elapsed if 0 <= elapsed < period else period):
        break

  def carrot_speed_serv(self, carrot_speed, frame):
    v_ego = a_ego = 0.0
    gas_pressed = False
    if self.sm.alive['carState'] and self.sm.alive['carControl']:
      CS = self.sm['carState']
      CC = self.sm['carControl']
      v_ego = CS.vEgo
      a_ego = CS.aEgo
      if CS.brakePressed:
        self.brake_pressed_count = 200
      gas_pressed = CS.gasPressed
      v_ego_kph = v_ego * 3.6
      if gas_pressed:
        self.gas_pressed_count = 200
        self.v_cruise_change = 0
      elif self._last_vt == CS.vCruise:
        self.v_cruise_last = CS.vCruise
      elif self.long_active and CC.longActive: # and self.gas_pressed_count == 0:
        if self.v_cruise_last < CS.vCruise:  # 속도가 증가하면
          if v_ego_kph < CS.vCruise:
            self.v_cruise_change = 100
          else:
            self.v_cruise_change = 0
        elif self.v_cruise_last > CS.vCruise: # 속도가 감소하면
          if v_ego_kph < CS.vCruise: # 주행속도가 느리면
            self.v_cruise_change = -100 #100
          else:                       # 주행속도가 빠르면
            self.v_cruise_change = -100

        if self.v_cruise_change != 0:
          self.gas_pressed_count = 0
      else:
        self.v_cruise_change = 0
      self.long_active = CC.longActive
      self.v_cruise_last = CS.vCruise
    else:
      self.v_cruise_change = 0
      return
    
    v_cruise_apply = max(min(CS.vCruise, v_ego_kph), 20)
    vt_last = self.params_memory.get_int("CarrotSpeed")
    if vt_last != 0:
      self.v_cruise_change = 0
    self.params_memory.put_int("CarrotSpeed", 0)

    now = time.monotonic()
    if not self.carrot_serv.has_current_position(now, require_heading=True):
      self.v_cruise_change = 0
      return
    heading = self.carrot_serv.bearing
    lat, lon = self.carrot_serv.vpPosPointLat, self.carrot_serv.vpPosPointLon
    #vt = carrot_speed.query_target_dist(lat, lon, heading, 0.0)
    viz_json, vt = carrot_speed.export_cells_around_with_here(lat, lon, heading, ring=4, max_points=64, lateral_m = 6.0)
    if self.v_cruise_change != 0:
      carrot_speed.add_sample(lat, lon, heading, v_cruise_apply if self.v_cruise_change > 0 else (- v_cruise_apply))
      if self.v_cruise_change > 0:
        self.v_cruise_change -= 1
      if self.v_cruise_change < 0:
        self.v_cruise_change += 1
    else:
      if self.brake_pressed_count > 0:
        pass
      elif self.gas_pressed_count > 0:
        vt = max(vt, v_cruise_apply)
        carrot_speed.add_sample(lat, lon, heading, vt)
      else:
        self.params_memory.put_int_nonblocking("CarrotSpeed", int(vt))

    self._last_vt = vt
    if gas_pressed and a_ego < -0.5: #self._last_vt < 0.0:
      carrot_speed.invalidate_last_hit(window_s=2.0, action="clear")
    self.gas_pressed_count = max(0, self.gas_pressed_count - 1)
    self.brake_pressed_count = max(0, self.brake_pressed_count - 1)

    if now - self._last_viz_t > 0.5: # 2Hz
        self._last_viz_t = now
        # 메모리 Params에 쓰는 게 좋음 (디스크 말고)
        self.params_memory.put_nonblocking("CarrotSpeedViz", viz_json)

    carrot_speed.maybe_save()



  def carrot_navi_route(self):

    if self.carrot_serv.active_carrot > 1:
      if False and self.navd_active:  # mabox always active
        self.navd_active = False
        self.params.remove("NavDestination")
    if not self.navi_points_active or not SHAPELY_AVAILABLE or (self.carrot_serv.active_carrot <= 1 and not self.navd_active):
      #print(f"navi_points_active: {self.navi_points_active}, active_carrot: {self.carrot_serv.active_carrot}")
      if self.navi_points_active:
        print("navi_points_active: ", self.navi_points_active, "active_carrot: ", self.carrot_serv.active_carrot, "navd_active: ", self.navd_active)
        #haversine_cache.clear()
        #curvature_cache.clear()
        self.navi_points = []
        self.navi_points_active = False
        if self.active_carrot_last > 1:
          #self.params.remove("NavDestination")
          pass
      self.active_carrot_last = self.carrot_serv.active_carrot
      return [],[],300

    # No projection from a cleared pair or from the previous position after a stall.
    if not self.carrot_serv.has_current_position(time.monotonic(), require_heading=True):
      return [], [], 300

    current_position = (self.carrot_serv.vpPosPointLon, self.carrot_serv.vpPosPointLat)
    heading_deg = self.carrot_serv.bearing

    distance_interval = 10.0
    out_speed = 300
    path, self.navi_points_start_index, start_point = get_path_after_distance(self.navi_points_start_index, self.navi_points, current_position, 300)
    relative_coords = []
    if path:
        #relative_coords = gps_to_relative_xy(path, current_position, heading_deg)
        relative_coords = gps_to_relative_xy(path, start_point, heading_deg)
        # Resample relative_coords at 5m intervals using LineString
        line = LineString(relative_coords)
        resampled_points = []
        resampled_distances = []
        current_distance = 0
        while current_distance <= line.length:
            point = line.interpolate(current_distance)
            resampled_points.append((point.x, point.y))
            resampled_distances.append(current_distance)
            current_distance += distance_interval

        curvatures = []
        distances = []
        distance = 10.0
        sample = 4
        if len(resampled_points) >= sample * 2 + 1:
            # Calculate curvatures and speeds based on curvature
            speeds = []
            for i in range(len(resampled_points) - sample * 2):
                distance += distance_interval
                p1, p2, p3 = resampled_points[i], resampled_points[i + sample], resampled_points[i + sample * 2]
                curvature = calculate_curvature(p1, p2, p3)
                curvatures.append(curvature)
                speed = np.interp(abs(curvature), V_CURVE_LOOKUP_BP, V_CRUVE_LOOKUP_VALS)
                if abs(curvature) < 0.02:
                  speed = max(speed, self.carrot_serv.nRoadLimitSpeed)
                speeds.append(speed)
                distances.append(distance)
            #print(f"curvatures= {[round(s, 4) for s in curvatures]}")
            #print(f"speeds= {[round(s, 1) for s in speeds]}")
            # Apply acceleration limits in reverse to adjust speeds
            accel_limit = self.carrot_serv.autoNaviSpeedDecelRate # m/s^2
            accel_limit_kmh = accel_limit * 3.6  # Convert to km/h per second
            out_speeds = [0] * len(speeds)
            out_speeds[-1] = speeds[-1]  # Set the last speed as the initial value
            v_ego_kph = self.sm['carState'].vEgo * 3.6

            time_delay = self.carrot_serv.autoNaviSpeedCtrlEnd
            time_wait = 0
            for i in range(len(speeds) - 2, -1, -1):
                target_speed = speeds[i]
                next_out_speed = out_speeds[i + 1]

                if target_speed < next_out_speed:
                  time_delay = max(0, ((v_ego_kph - target_speed) / accel_limit_kmh))
                  time_wait = - time_delay

                # Calculate time interval for the current segment based on speed
                time_interval = distance_interval / (next_out_speed / 3.6) if next_out_speed > 0 else 0

                time_apply = min(time_interval, max(0, time_interval + time_wait))

                # Calculate maximum allowed speed with acceleration limit
                max_allowed_speed = next_out_speed + (accel_limit_kmh * time_apply)
                adjusted_speed = min(target_speed, max_allowed_speed)

                #time_wait += time_interval
                time_wait += min(2.0, time_interval)

                out_speeds[i] = adjusted_speed

            #distance_advance = self.sm['carState'].vEgo * 3.0  # Advance distance by 3.0 seconds
            #out_speed = interp(distance_advance, distances, out_speeds)
            out_speed = out_speeds[0]
            #print(f"out_speeds= {[round(s, 1) for s in out_speeds]}")
    else:
        resampled_points = []
        resampled_distances = []
        curvatures = []
        speeds = []
        distances = []
        #self.params.remove("NavDestination")

    return resampled_points, resampled_distances, out_speed #speeds, distances


  def make_send_message(self):
    msg = {}
    msg['Carrot2'] = self.params.get("Version")
    isOnroad = self.params.get_bool("IsOnroad")
    msg['IsOnroad'] = isOnroad
    msg['CarrotRouteActive'] = self.navi_points_active
    msg['ip'] = self.ip_address
    msg['port'] = self.carrot_man_port
    self.controls_active = False
    self.xState = 0
    self.trafficState = 0
    log_carrot = ""
    v_cruise_kph = 0
    carcruiseSpeed = 0
    if not isOnroad:
      self.xState = 0
      self.trafficState = 0
    else:
      if self.sm.alive['carState']:
        carState = self.sm['carState']
        log_carrot = carState.logCarrot
        v_cruise_kph = carState.vCruise
        carcruiseSpeed = carState.cruiseState.speed * 3.6
      if self.sm.alive['selfdriveState']:
        selfdrive = self.sm['selfdriveState']
        self.controls_active = selfdrive.active
      if self.sm.alive['longitudinalPlan']:
        lp = self.sm['longitudinalPlan']
        self.xState = lp.xState
        self.trafficState = lp.trafficState

    msg['log_carrot'] = log_carrot
    msg['v_cruise_kph'] = v_cruise_kph
    msg['carcruiseSpeed'] = carcruiseSpeed
    now_ns = self.runtime.clock_ns()
    msg.update(AssistantSpeed.capture(self.sm, now_ns).fields(isOnroad, now_ns))
    msg['tbt_dist'] = self.carrot_serv.xDistToTurn
    msg['sdi_dist'] = self.carrot_serv.xSpdDist
    msg['active'] = self.controls_active
    msg['xState'] = self.xState
    msg['trafficState'] = self.trafficState
    return json.dumps(msg)

  def receive_fixed_length_data(self, sock, length):
    buffer = b""
    while len(buffer) < length:
      data = sock.recv(length - len(buffer))
      if not data:
        raise ConnectionError("Connection closed before receiving all data")
      buffer += data
    return buffer


  def _observe_assistant_navigation(self, json_obj):
    """Observe only a bounded TBT projection; never alter CarrotServ input."""
    try:
      status = self._assistant_navigation_status
      if status is None or not isinstance(json_obj, dict) or not NAV_INPUT_KEYS.intersection(json_obj):
        return
      status.count_navigation_input(json_obj)
      allowed = INT_FIELDS | NUMBER_FIELDS | TEXT_FIELDS | {"carrotIndex", "index"}
      reduced = {key: value for key, value in json_obj.items() if key in allowed}
      # The strict decoder records partial and non-finite inputs as rejected, never as fresh TBT.
      raw = json.dumps(reduced, separators=(",", ":")).encode("utf-8")
      stamp = SourceStamp("carrot-app-7706", "app_native", "monotonic", None,
                          sequence=reduced.get("index", reduced.get("carrotIndex")), epoch_id=status.epoch_id)
      status.observe("navigation", raw, "carrot-app-7706", stamp)
      self._assistant_navigation_writer.publish(status)
    except Exception:
      # Diagnostics are deliberately outside the legacy receiver's failure semantics.
      return

  def carrot_man_thread(self):
    # Legacy entry points also call this method after construction. Exactly one
    # receiver owns the socket; a second caller waits for the same lifecycle.
    with self._resource_lock:
      existing = self._navigation_worker
      if existing is None:
        self._navigation_worker = threading.current_thread()
    if existing is not None:
      self.stop_event.wait()
      return
    delay = self.runtime.bind_retry_initial
    while not self.stop_event.is_set():
      try:
        with self._socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
          sock.settimeout(self.runtime.io_timeout)
          sock.bind(self.runtime.navigation_endpoint)
          self.navigation_endpoint = sock.getsockname()
          self.carrot_man_port = self.navigation_endpoint[1]
          self.amap_navi.navi_port = self.carrot_man_port
          self.navigation_ready.set()
          delay = self.runtime.bind_retry_initial
          print("#########carrot_man_thread: UDP thread started...")
          last_packet = self.runtime.monotonic()

          while not self.stop_event.is_set():
            try:
              #self.remote_addr = None
              # 데이터 수신 (UDP는 recvfrom 사용)
              try:
                data, remote_addr = sock.recvfrom(4096)  # 최대 4096 바이트 수신
                last_packet = self.runtime.monotonic()
                #print(f"Received data from {self.remote_addr}")

                if not data:
                  raise ConnectionError("No data received")

                if self.remote_addr is None:
                  print("Connected to: ", remote_addr)
                self.remote_addr = remote_addr
                try:
                  json_obj = json.loads(data.decode())
                  self._observe_assistant_navigation(json_obj)
                  self.carrot_serv.update(json_obj)
                except Exception as e:
                  print(f"carrot_man_thread: navigation decode/update failed: {type(e).__name__}")

                # 응답 메시지 생성 및 송신 (UDP는 sendto 사용)
                #try:
                #  msg = self.make_send_message()
                #  sock.sendto(msg.encode('utf-8'), self.remote_addr)
                #except Exception as e:
                #  print(f"carrot_man_thread: send error...: {e}")

              except TimeoutError:
                # Poll briefly for stop without changing the old ten-second
                # peer timeout into a new navigation/position authority rule.
                if self.runtime.monotonic() - last_packet >= 10:
                  self.remote_addr = None
                continue

              except Exception as e:
                if self.stop_event.is_set():
                  break
                print(f"carrot_man_thread: error...: {e}")
                self.remote_addr = None
                break

            except Exception as e:
              print(f"carrot_man_thread: recv error...: {e}")
              self.remote_addr = None
              break

          self.stop_event.wait(delay)
      except Exception as e:
        self.remote_addr = None
        if not self.stop_event.is_set():
          print(f"Navigation listener retry ({type(e).__name__})")
          self.stop_event.wait(delay)
          delay = min(self.runtime.bind_retry_max, delay * 2)
      finally:
        self.navigation_ready.clear()
    with self._resource_lock:
      self._navigation_worker = None


  def parse_kisa_data(self, data: bytes):
    result = {}

    try:
      decoded = data.decode('utf-8')
    except UnicodeDecodeError:
      print("Decoding error:", data)
      return result

    parts = decoded.split('/')
    for part in parts:
      if ':' in part:
        key, value = part.split(':', 1)
        try:
          result[key] = int(value)
        except ValueError:
          result[key] = value
    return result

  def kisa_app_thread(self):
    while True:
      try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
          sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
          sock.settimeout(10)  # 소켓 타임아웃 설정 (10초)
          sock.bind(('', 12345))  # UDP 포트 바인딩
          print("#########kisa_app_thread: UDP thread started...")

          while True:
            try:
              #self.remote_addr = None
              # 데이터 수신 (UDP는 recvfrom 사용)
              try:
                data, remote_addr = sock.recvfrom(4096)  # 최대 4096 바이트 수신
                #print(f"Received data from {self.remote_addr}")

                if not data:
                  raise ConnectionError("No data received")

                #if self.remote_addr is None:
                #  print("Connected to: ", remote_addr)
                #self.remote_addr = remote_addr
                try:
                  print(data)
                  kisa_data = self.parse_kisa_data(data)
                  self.carrot_serv.update_kisa(kisa_data)
                  #json_obj = json.loads(data.decode())
                  #print(json_obj)
                except Exception as e:
                  traceback.print_exc()
                  print(f"kisa_app_thread: json error...: {e}")
                  print(data)

              except TimeoutError:
                print("Waiting for data (timeout)...")
                #self.remote_addr = None
                time.sleep(1)

              except Exception as e:
                print(f"kisa_app_thread: error...: {e}")
                #self.remote_addr = None
                break

            except Exception as e:
              print(f"kisa_app_thread: recv error...: {e}")
              #self.remote_addr = None
              break

          time.sleep(1)
      except Exception as e:
        #self.remote_addr = None
        print(f"Network error, retrying...: {e}")
        time.sleep(2)

  def carrot_panda_debug(self):
    #time.sleep(2)
    while not self.stop_event.is_set():
      if self.show_panda_debug:
        self.show_panda_debug = False
        try:
          subprocess.run("/data/openpilot/selfdrive/debug/debug_console_carrot.py", shell=True)
        except Exception as e:
          print(f"debug_console error: {e}")
          self.stop_event.wait(2)
      else:
        self.stop_event.wait(1)

  def save_toggle_values(self):
    try:
      import openpilot.selfdrive.frogpilot.fleetmanager.helpers as fleet

      toggle_values = fleet.get_all_toggle_values()
      file_path = os.path.join('/data', 'toggle_values.json')
      with open(file_path, 'w') as file:
        json.dump(toggle_values, file, indent=2)
    except Exception as e:
      print(f"save_toggle_values error: {e}")

  def carrot_cmd_zmq(self):
    context = zmq.Context()

    def setup_socket():
      cmd_socket = context.socket(zmq.REP)
      cmd_socket.setsockopt(zmq.MAXMSGSIZE, 4096)
      # Retired legacy command API: bind only to loopback; all requests are rejected.
      cmd_socket.bind(self.runtime.command_zmq_endpoint)
      poller = zmq.Poller()
      poller.register(cmd_socket, zmq.POLLIN)
      return cmd_socket, poller

    cmd_socket, poller = setup_socket()
    is_onroad_count = 0
    print("#########carrot_cmd_zmq: restricted loopback compatibility listener")
    while not self.stop_event.is_set():
      try:
        socks = dict(poller.poll(100))
        if cmd_socket in socks and socks[cmd_socket] == zmq.POLLIN:
          message = cmd_socket.recv(zmq.NOBLOCK)
          cmd_socket.send(reject_7710_request(message))
          continue

        is_onroad_count = is_onroad_count + 1 if self.params.get_bool("IsOnroad") else 0
        if is_onroad_count == 1:
          self.show_panda_debug = True
      except Exception as e:
        # Do not echo untrusted payloads, command text, or secret data to logs.
        print(f"carrot_cmd_zmq request rejected ({type(e).__name__})")
        cmd_socket.close()
        if not self.stop_event.wait(1):
          cmd_socket, poller = setup_socket()
    cmd_socket.close(linger=0)
    context.term()

  def recvall(self, sock, n):
    """n바이트를 수신할 때까지 반복적으로 데이터를 받는 함수"""
    data = bytearray()
    while len(data) < n:
      packet = sock.recv(n - len(data))
      if not packet:
        return None
      data.extend(packet)
    return data

  def receive_double(self, sock):
    double_data = self.recvall(sock, 8)  # Double은 8바이트
    return struct.unpack('!d', double_data)[0]

  def receive_float(self, sock):
    float_data = self.recvall(sock, 4)  # Float은 4바이트
    return struct.unpack('!f', float_data)[0]


  def send_routes(self, coords, from_navd=False):
    if from_navd:
      if len(coords) > 0:
        self.navi_points = [(c.longitude, c.latitude) for c in coords]
        self.navi_points_start_index = 0
        self.navi_points_active = True
        print("Received points from navd:", len(self.navi_points))
        self.navd_active = True

        # 경로수신 -> carrotman active되고 약간의 시간지연이 발생함..
        if not from_navd:
          self.carrot_serv.active_count = 80
          self.carrot_serv.active_sdi_count = self.carrot_serv.active_sdi_count_max
          self.carrot_serv.active_carrot = 2

        coords = [{"latitude": c.latitude, "longitude": c.longitude} for c in coords]
        #print("navdNaviPoints=", self.navi_points)
      else:
        print("Received points from navd: 0")
        self.navd_active = False

    msg = (self.runtime.new_message or messaging.new_message)('navRoute', valid=True)
    msg.navRoute.coordinates = coords
    self.pm.send('navRoute', msg)

  def carrot_route(self):
    delay = self.runtime.bind_retry_initial
    route_stop = self.runtime.route_stop_event
    while not self.stop_event.is_set() and not route_stop.is_set():
      try:
        with self._socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
          listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
          listener.settimeout(self.runtime.io_timeout)
          self.route_bind_attempts += 1
          listener.bind(self.runtime.route_endpoint)
          listener.listen()
          self.route_endpoint = listener.getsockname()
          self.route_error = None
          self.route_ready.set()
          delay = self.runtime.bind_retry_initial
          while not self.stop_event.is_set() and not route_stop.is_set():
            try:
              conn, _ = listener.accept()
            except socket.timeout:
              continue
            with conn:
              conn.settimeout(self.runtime.io_timeout)
              try:
                total_size_bytes = self._route_recvall(conn, 4)
                if total_size_bytes is None:
                  continue
                total_size = struct.unpack('!I', total_size_bytes)[0]
                if total_size % 8 or total_size > 8 * 100000:
                  raise ValueError('invalid route length')
                body = self._route_recvall(conn, total_size)
                if body is None:
                  continue
                points = list(struct.iter_unpack('!ff', body))
                if any(not math.isfinite(x) or not math.isfinite(y) for x, y in points):
                  raise ValueError('nonfinite route')
                coords = [Coordinate.from_mapbox_tuple(point).as_dict() for point in points]
                self.navi_points = points
                self.navi_points_start_index = 0
                self.navi_points_active = True
                self.send_routes(coords)
                if coords:
                  dest = dict(coords[-1], place_name="External Navi")
                  self.params.put("NavDestination", json.dumps(dest))
              except (OSError, ValueError, struct.error) as exc:
                self.route_error = type(exc).__name__
      except OSError as exc:
        self.route_error = type(exc).__name__ + ':' + str(exc.errno)
        if not self.stop_event.is_set() and not route_stop.is_set():
          # Finite backoff, interruptible by either lifecycle stop boundary.
          route_stop.wait(delay)
          delay = min(self.runtime.bind_retry_max, delay * 2)
      finally:
        self.route_ready.clear()

  def _route_recvall(self, conn, size):
    data = bytearray()
    deadline = self.runtime.monotonic() + self.runtime.route_read_timeout
    while len(data) < size and not self.stop_event.is_set() and not self.runtime.route_stop_event.is_set():
      if self.runtime.monotonic() >= deadline:
        return None
      try:
        chunk = conn.recv(size - len(data))
      except socket.timeout:
        # A partial peer cannot hold the worker forever, including during stop.
        continue
      if not chunk:
        return None
      data.extend(chunk)
    return bytes(data) if len(data) == size else None

  def carrot_curve_speed_params(self):
    self.autoCurveSpeedFactor = self.params.get_int("AutoCurveSpeedFactor")*0.01
    self.autoCurveSpeedAggressiveness = self.params.get_int("AutoCurveSpeedAggressiveness")*0.01

  def carrot_curve_speed(self, sm):
    self.carrot_curve_speed_params()
    # A fresh model alone cannot turn a cached vehicle speed into a valid prediction.
    if not all(sm.alive[s] and sm.valid[s] for s in ('carState', 'modelV2')):
      return 250
    return self.vturn_speed(sm['carState'], sm)

  def vturn_speed(self, CS, sm):
    TARGET_LAT_A = 1.9  # m/s^2

    modelData = sm['modelV2']
    v_ego = max(CS.vEgo, 0.1)
    # Set the curve sensitivity
    orientation_rate = np.array(modelData.orientationRate.z) * self.autoCurveSpeedFactor
    velocity = np.array(modelData.velocity.x)
    if (not math.isfinite(v_ego) or not orientation_rate.size or orientation_rate.shape != velocity.shape or
        not np.isfinite(orientation_rate).all() or not np.isfinite(velocity).all()):
      return 250

    # Get the maximum lat accel from the model
    max_index = np.argmax(np.abs(orientation_rate))
    curv_direction = np.sign(orientation_rate[max_index])
    max_pred_lat_acc = np.amax(np.abs(orientation_rate) * velocity)
    if max_pred_lat_acc <= 0:
      # Zero yaw means no predicted turn, not a signed speed of zero.
      return 250

    # Get the maximum curve based on the current velocity
    max_curve = max_pred_lat_acc / (v_ego**2)

    # Set the target lateral acceleration
    adjusted_target_lat_a = TARGET_LAT_A * self.autoCurveSpeedAggressiveness

    # Get the target velocity for the maximum curve
    #turnSpeed = max(abs(adjusted_target_lat_a / max_curve)**0.5  * 3.6, self.autoCurveSpeedLowerLimit)
    turnSpeed = max(abs(adjusted_target_lat_a / max_curve)**0.5  * 3.6, 5)
    turnSpeed = min(turnSpeed, 250)
    return turnSpeed * curv_direction



import traceback

def main():
  print("CarrotManager Started")
  #print("Carrot GitBranch = {}, {}".format(Params().get("GitBranch"), Params().get("GitCommitDate")))
  carrot_man = CarrotMan()

  print(f"CarrotMan {carrot_man}")
  threading.Thread(target=carrot_man.kisa_app_thread).start()
  while True:
    try:
      carrot_man.carrot_man_thread()
    except Exception as e:
      print(f"carrot_man error...: {e}")
      traceback.print_exc()
      time.sleep(10)


if __name__ == "__main__":
  main()
