#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nav_route_selftest.py -- 导航补全的「本地模拟器」

从 CP 根目录按包方式运行；不需要 native openpilot、车辆或 shapely/numpy。
依赖 stdlib 和本工程公共纯表；完整自测还会绑定本机固定端口，验证以下内容：

  T1 线格式      nav_route_bridge.encode <-> decode，与 carrot_man 的解码逐位对拍
  T2 端到端      起一个假 carrot_man（TCP 7709），真推一次，确认它收到的点 == 我们发的
  T3 抽稀        thin() 的间距/首尾/单调
  T4 决策        无路线 / 偏离 / 目的地变更 / 重复推送 的触发条件
  T5 坐标系      GCJ-02 与 WGS84 混用时 align_datum 能否自动选对（OSRM 原生 WGS）
  T5b 基准反向   高德原生 GCJ-02 路线 + GCJ/WGS 两种位置，能否选对并贴路
  T6 真管线      从 carrot_man.py 里抽出 get_path_after_distance / gps_to_relative_xy /
                 calculate_curvature 三个真函数，喂合成路线，验证曲率/间距/限速查表
  T7 目的地文件  /tmp/op_navigation_goal 的格式容错
  T8 高德解析    steps[].polyline 拼接、distance/duration、错误码翻译、无 polyline
  T9 高德 key    命令行 / 环境变量 / Params 参数文件的优先级，mask 不泄露
  T10 去重/截长  相邻重复点合并、60km 截断
  T11 高德端到端 假高德 -> BridgeCore -> 假 carrot_man（含 GCJ/WGS 两种位置、兜底 OSRM）
  T12 导航灯位    traffic_lights 字段自适应 / 同路口聚类 / 沿路投影 / 前方灯距 /
                 灯位必须与路线同一次基准转换（漏转会差 ~538m）

跑法：
  python3 -m tools.nav_route_selftest            # 全跑
  python3 -m tools.nav_route_selftest -v         # 带细节
"""
import argparse
import ast
import importlib.util
import json
import math
import os
import socket
import struct
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BRIDGE_PY = os.path.join(ROOT, 'selfdrive', 'carrot', 'nav_route_bridge.py')
CARROT_MAN_PY = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_man.py')

PASS, FAIL, SKIP = 'PASS', 'FAIL', 'SKIP'
results = []


def check(name, cond, detail=''):
  results.append((PASS if cond else FAIL, name, detail))
  print('  [%s] %-46s %s' % (PASS if cond else FAIL, name, detail))
  return cond


def load_bridge():
  spec = importlib.util.spec_from_file_location('nav_route_bridge', BRIDGE_PY)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


# ---------------------------------------------------------------- T1 线格式

def t1_wire(b):
  print('\nT1 线格式（encode/decode 与 carrot_man 逐位对拍）')
  coords = [(123.401593, 41.782587), (123.4021, 41.7830), (123.4029, 41.78331)]
  data = b.encode(coords)
  n = struct.unpack('!I', data[:4])[0]
  check('长度头 = 点数*8', n == len(coords) * 8, '%d vs %d' % (n, len(coords) * 8))
  check('总字节 = 4 + N*8', len(data) == 4 + n, str(len(data)))

  # 完全照抄 carrot_man.carrot_route 的解码
  total_size = struct.unpack('!I', data[:4])[0]
  all_data = data[4:4 + total_size]
  points = []
  for i in range(0, len(all_data), 8):
    x, y = struct.unpack('!ff', all_data[i:i + 8])
    points.append((x, y))
  check('carrot_man 解出的点数一致', len(points) == len(coords), '%d' % len(points))
  ok_order = all(abs(p[0] - c[0]) < 1e-4 and abs(p[1] - c[1]) < 1e-4 for p, c in zip(points, coords))
  check('顺序 = (lon, lat)，与 Coordinate.from_mapbox_tuple 一致', ok_order)
  mx = max(b.haversine(c[1], c[0], p[1], p[0]) for p, c in zip(points, coords))
  check('float32 量化误差 < 1.5 m', mx < 1.5, '最大 %.2f m' % mx)
  check('decode() 与 carrot_man 等价', b.decode(data) == points)


# ---------------------------------------------------------------- T2 端到端

class FakeCarrotMan(threading.Thread):
  """最小复刻 carrot_man.carrot_route()：listen -> 4B 长度 -> N*(lon,lat)"""

  def __init__(self, port=0):
    super().__init__(daemon=True)
    self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self.sock.bind(('127.0.0.1', port))
    self.sock.listen(1)
    self.port = self.sock.getsockname()[1]
    self.navi_points = []
    self.navi_points_active = False
    self.accepts = 0
    self.done = threading.Event()
    self.error = ''

  def recvall(self, conn, n):
    buf = b''
    while len(buf) < n:
      chunk = conn.recv(n - len(buf))
      if not chunk:
        return None
      buf += chunk
    return buf

  def run(self):
    while True:
      try:
        conn, _ = self.sock.accept()
      except OSError:
        return
      try:
        with conn:
          head = self.recvall(conn, 4)
          if not head:
            continue
          total = struct.unpack('!I', head)[0]
          body = self.recvall(conn, total)
          if body is None:
            continue
          pts = []
          for i in range(0, len(body), 8):
            x, y = struct.unpack('!ff', body[i:i + 8])
            pts.append((x, y))
          self.navi_points = pts
          self.navi_points_active = True
          self.accepts += 1
      except Exception as e:
        self.error = '%s: %s' % (type(e).__name__, e)
      finally:
        self.done.set()


def t2_end2end(b, route_file):
  print('\nT2 端到端（真 socket 推到假 carrot_man）')
  srv = FakeCarrotMan()
  srv.start()
  core = b.BridgeCore(provider='file', route_file=route_file, port=srv.port)
  got = None
  for i in range(12):
    r = core.step(time.monotonic(), 41.7800, 123.4000, (41.7920, 123.4060))
    got = r
    if r['action'] == 'push':
      break
    time.sleep(0.2)
  srv.done.wait(3.0)
  srv.sock.close()
  check('推送成功', got and got['action'] == 'push', str(got))
  check('对端收到点', len(srv.navi_points) > 5, '%d 点, err=%s' % (len(srv.navi_points), srv.error))
  check('对端 navi_points_active=True（等价 carrot_man 置位）', srv.navi_points_active)
  max_err = 0.0
  if len(srv.navi_points) == len(core.route):
    for p, c in zip(srv.navi_points, core.route):
      max_err = max(max_err, b.haversine(c[1], c[0], p[1], p[0]))
  check('收到的点 == 发出去的点（float32 量化内）',
        len(srv.navi_points) == len(core.route) and max_err < 1.5,
        '%d vs %d, 最大偏差 %.2f m' % (len(srv.navi_points), len(core.route), max_err))
  return srv.navi_points


# ---------------------------------------------------------------- T3 抽稀

def t3_thin(b):
  print('\nT3 抽稀')
  coords = [(123.40 + i * 0.00002, 41.78) for i in range(500)]  # 每点 ~1.7m
  out = b.thin(coords, 20.0)
  check('点数被压缩', len(out) < len(coords) // 3, '%d -> %d' % (len(coords), len(out)))
  check('首尾保留', out[0] == coords[0] and out[-1] == coords[-1])
  gaps = [b.haversine(out[i][1], out[i][0], out[i + 1][1], out[i + 1][0]) for i in range(len(out) - 1)]
  body = gaps[:-1] if len(gaps) > 1 else gaps
  check('间距 >= 20m（末段可能偏短）', min(body) >= 19.0, 'min %.1f max %.1f' % (min(body), max(body)))
  check('间距 < 40m', max(gaps) < 40.0, 'max %.1f' % max(gaps))


# ---------------------------------------------------------------- T4 决策

def t4_logic(b, route_file):
  print('\nT4 决策（无路线/偏离/目的地变更/重复推送）')
  srv = FakeCarrotMan()
  srv.start()
  core = b.BridgeCore(provider='file', route_file=route_file, port=srv.port)
  goal = (41.7920, 123.4060)

  r = core.step(time.monotonic(), 41.78, 123.40, None)
  check('目的地为空 -> no_goal', r['action'] == 'no_goal', str(r))
  r = core.step(time.monotonic(), 0.0, 0.0, goal)
  check('位置为空 -> no_pos', r['action'] == 'no_pos', str(r))
  r = core.step(time.monotonic(), 41.7800, 123.4000, goal)
  check('首次 -> push(no_route)', r['action'] == 'push' and r['reason'] == 'no_route', str(r))
  r = core.step(time.monotonic(), 41.7800, 123.4000, goal)
  check('同位置 -> idle', r['action'] == 'idle', str(r))
  r = core.step(time.monotonic(), 41.7900, 123.4400, goal)
  check('偏离 40m+ -> 重算', r['action'] == 'push' and 'off_route' in r['reason'], str(r))
  r = core.step(time.monotonic(), 41.7800, 123.4000, (41.8000, 123.4100))
  check('目的地变更 -> 重算', r['action'] == 'push' and r['reason'] == 'goal_changed', str(r))
  core.repush_hint = True
  core.fetched_at = time.monotonic()
  r = core.step(time.monotonic(), 41.7800, 123.4000, (41.8000, 123.4100))
  check('naviPaths 被清空 -> repush', r['action'] == 'push' and r['reason'] == 'repush', str(r))
  srv.done.wait(2.0)
  srv.sock.close()


# ---------------------------------------------------------------- T5 坐标系

def t5_datum(b):
  print('\nT5 坐标系（GCJ-02 / WGS84 混用）')
  wgs = [(123.40 + i * 0.001, 41.78 + i * 0.001) for i in range(30)]
  gcj_lat, gcj_lon = b.wgs84_to_gcj02(41.780, 123.400)
  shift = b.haversine(41.780, 123.400, gcj_lat, gcj_lon)
  check('GCJ-02 偏移量在 100~1000m', 100 < shift < 1000, '%.0f m' % shift)
  rt = b.gcj02_to_wgs84(gcj_lat, gcj_lon)
  check('gcj->wgs 反解误差 < 2m', b.haversine(41.780, 123.400, rt[0], rt[1]) < 2.0,
        '%.2f m' % b.haversine(41.780, 123.400, rt[0], rt[1]))

  # 车机给 GCJ 位置、路线是 WGS：应自动选 gcj02 版本
  coords, tag = b.align_datum(wgs, gcj_lat, gcj_lon)
  d0 = b.dist_to_path(gcj_lat, gcj_lon, wgs)
  d1 = b.dist_to_path(gcj_lat, gcj_lon, coords)
  check('自动选 gcj02', tag == 'gcj02', '%s (%.0fm -> %.0fm)' % (tag, d0, d1))
  check('纠偏后贴路', d1 < 30.0, '%.1f m' % d1)

  coords2, tag2 = b.align_datum(wgs, 41.780, 123.400)
  check('WGS 位置不乱纠偏', tag2 == 'wgs84', tag2)


def _north_wgs(lat0, lon0, length_m, step_m=2.0):
  """合成一条向北的 WGS84 折线，(lon,lat)"""
  m_per_deg_lat = 40008000.0 / 360.0
  return [(lon0, lat0 + i / m_per_deg_lat) for i in range(0, int(length_m) + 1, int(step_m))]


def _to_gcj(coords, b):
  return [(b.wgs84_to_gcj02(lat, lon)[1], b.wgs84_to_gcj02(lat, lon)[0]) for lon, lat in coords]


# ------------------------------------------------- T5b 高德原生 GCJ-02 基准

def t5b_datum_gcj(b):
  print('\nT5b 基准反方向（高德原生 GCJ-02 路线）')
  wgs = _north_wgs(41.7800, 123.4000, 400)
  gcj_route = _to_gcj(wgs, b)

  # 位置是 GCJ（App 高德 SDK 下发）-> 路线保持 GCJ，不许乱转
  p_g_lat, p_g_lon = b.wgs84_to_gcj02(41.7800, 123.4000)
  coords, tag = b.align_datum(gcj_route, p_g_lat, p_g_lon, native='gcj02')
  off = b.dist_to_path(p_g_lat, p_g_lon, coords)
  check('GCJ 位置 + GCJ 路线 -> 保持 gcj02', tag == 'gcj02', tag)
  check('贴路 < 5m', off < 5.0, '%.1f m' % off)

  # 位置是 WGS（车机 GPS 直出）-> 路线要转成 WGS 才能和位置对齐
  coords2, tag2 = b.align_datum(gcj_route, 41.7800, 123.4000, native='gcj02')
  off2 = b.dist_to_path(41.7800, 123.4000, coords2)
  check('WGS 位置 + GCJ 路线 -> 转 wgs84', tag2 == 'wgs84', tag2)
  check('转换后贴路 < 5m', off2 < 5.0, '%.1f m' % off2)

  # 点序仍是 (lon,lat)
  check('转换后不颠倒经纬', all(100 < c[0] < 140 and 15 < c[1] < 55 for c in coords2))


# ------------------------------------------------- T8 高德返回解析

def _fake_amap_json(pts, dist=1234.5, dur=300.0, steps=3):
  """把 (lon,lat) 列表揉成高德 v3 driving 的 steps[].polyline"""
  per = max(1, len(pts) // steps)
  out_steps = []
  for i in range(0, len(pts), per):
    chunk = pts[i:i + per]
    if not chunk:
      continue
    poly = ';'.join('%.6f,%.6f' % (lon, lat) for lon, lat in chunk)
    out_steps.append({'instruction': 'x', 'polyline': poly})
  return {'status': '1', 'info': 'OK', 'infocode': '10000', 'count': '1',
          'route': {'origin': 'x', 'destination': 'y',
                    'paths': [{'distance': str(dist), 'duration': str(dur), 'steps': out_steps}]}}


def t8_amap_parse(b):
  print('\nT8 高德返回解析（polyline / distance / 错误码）')
  pts = _to_gcj(_north_wgs(41.7800, 123.4000, 200, 5.0), b)
  fake = _fake_amap_json(pts)
  orig = b._get
  try:
    b._get = lambda url, timeout, retries=2: fake
    got, dist, dur, lts = b.fetch_amap(41.78, 123.4, 41.79, 123.4, 'k')
    check('steps 拼接点数正确', len(got) == len(pts), '%d vs %d' % (len(got), len(pts)))
    check('首点 == 起点', abs(got[0][0] - pts[0][0]) < 1e-6 and abs(got[0][1] - pts[0][1]) < 1e-6)
    check('distance 解析为 float', abs(dist - 1234.5) < 1e-6 and abs(dur - 300.0) < 1e-6,
          'dist=%.1f dur=%.0f' % (dist, dur))
    check('无灯位时给空表（不是 None）', lts == [], lts)

    # 错误码 -> 人话
    for code, hint in (('10009', 'Web服务'), ('10001', '无效'), ('20800', '不可达')):
      b._get = lambda url, timeout, retries=2, c=code: {'status': '0', 'info': 'x', 'infocode': c}
      try:
        b.fetch_amap(41.78, 123.4, 41.79, 123.4, 'k')
        err = 'NO-RAISE'
      except RuntimeError as e:
        err = str(e)
      check('错误码 %s 报出人话' % code, code in err and hint in err, err)

    # polyline 缺失时判失败（交给 OSRM 兜底），不许拿起终点直连凑数
    b._get = lambda url, timeout, retries=2: {'status': '1', 'route': {'paths': [{'distance': '1', 'duration': '1', 'steps': []}]}}
    try:
      b.fetch_amap(41.78, 123.4, 41.79, 123.4, 'k')
      err2 = 'NO-RAISE'
    except RuntimeError as e:
      err2 = str(e)
    check('steps 全空 -> 报错走兜底', 'polyline' in err2, err2)
  finally:
    b._get = orig


# ------------------------------------------------- T9 高德 key 取法

def t9_key(b):
  print('\nT9 高德 key 取法（命令行/环境/参数文件）')
  tmpdir = tempfile.mkdtemp(prefix='navparams_')
  key = 'a1b2c3d4e5f60718293a4b5c6d7e8f90'
  with open(os.path.join(tmpdir, 'AMapKey1'), 'wb') as f:
    f.write((key + '\x00\x00\x00').encode())      # openpilot 写参数带 \0 填充

  old_env = os.environ.get('PARAMS_DIR'), os.environ.get('AMAP_KEY')
  os.environ['PARAMS_DIR'] = tmpdir
  os.environ.pop('AMAP_KEY', None)
  try:
    got, src = b.resolve_amap_key('')
    check('参数文件兜底读到 key', got == key, '%s (%s)' % (got[:6] + '...', src))
    check('\\0 填充被剥掉', got == key and len(got) == 32, '%d 位' % len(got))
    got2, src2 = b.resolve_amap_key('cli-key-xyz')
    check('命令行优先级最高', got2 == 'cli-key-xyz' and src2 == 'cli', src2)
    os.environ['AMAP_KEY'] = 'env-key-abc'
    got3, src3 = b.resolve_amap_key('')
    check('环境变量优先于参数文件', got3 == 'env-key-abc' and src3 == 'env', src3)
    check('mask_key 不泄露', b.mask_key(key).startswith('a1b2') and key not in b.mask_key(key),
          b.mask_key(key))
  finally:
    os.environ.pop('PARAMS_DIR', None)
    if old_env[0] is None:
      os.environ.pop('PARAMS_DIR', None)
    else:
      os.environ['PARAMS_DIR'] = old_env[0]
    if old_env[1] is None:
      os.environ.pop('AMAP_KEY', None)
    else:
      os.environ['AMAP_KEY'] = old_env[1]


# ------------------------------------------------- T10 去重 / 截长

def t10_trim(b):
  print('\nT10 去重与截长（保护对端几何计算）')
  dup = [(123.4, 41.78)] * 3 + _north_wgs(41.78, 123.4, 100, 10)
  out = b.dedupe(dup)
  check('相邻重复点被合并', len(out) == 11 and len(dup) == 14, '%d -> %d' % (len(dup), len(out)))
  gaps = [b.haversine(out[i][1], out[i][0], out[i + 1][1], out[i + 1][0]) for i in range(len(out) - 1)]
  check('去重后无 <0.5m 的相邻点', min(gaps) > 0.4, 'min %.2f m' % min(gaps))

  long = _north_wgs(41.78, 123.4, 3000, 2)
  t = b.trim_len(long, 500.0)
  L = b.path_length(t)
  check('截到 500m 附近', 490 <= L <= 520, '%.0f m, %d 点' % (L, len(t)))
  check('短路线不被截', b.trim_len(long, 10000.0) == long)


# ------------------------------------------------- T11 高德端到端

def t11_amap_e2e(b):
  print('\nT11 高德端到端（假高德 -> BridgeCore -> 假 carrot_man）')
  srv = FakeCarrotMan()
  srv.start()
  # 让合成路线真的「贴」当前位置：从当前点往北 600m
  wgs = _north_wgs(41.7800, 123.4000, 600, 2)
  gcj_route = _to_gcj(wgs, b)
  fake = _fake_amap_json(gcj_route)
  orig = b._get
  b._get = lambda url, timeout, retries=2: fake
  try:
    core = b.BridgeCore(provider='amap', amap_key='x', port=srv.port)
    p_g_lat, p_g_lon = b.wgs84_to_gcj02(41.7800, 123.4000)
    r = core.step(time.monotonic(), p_g_lat, p_g_lon, (41.7900, 123.4000))
    srv.done.wait(3.0)
    check('高德路线推送成功', r['action'] == 'push', str(r))
    check('源标为 amap', r.get('src') == 'amap', str(r.get('src')))
    check('原生基准 gcj02 且输出 gcj02', r.get('native') == 'gcj02' and r.get('datum') == 'gcj02',
          'native=%s datum=%s' % (r.get('native'), r.get('datum')))
    check('偏离 < 5m', r.get('off_m', 99) < 5.0, '%s m' % r.get('off_m'))
    check('抽稀后点数合理', 20 <= len(core.route) <= 45, '%d 点 / %.0fm' % (len(core.route), core.route_len))
    check('对端收到且置位', srv.navi_points_active and len(srv.navi_points) == len(core.route),
          '%d 点' % len(srv.navi_points))

    # 位置给 WGS、高德返回 GCJ：应转 wgs84 再推，且偏离仍然小
    srv2 = FakeCarrotMan()
    srv2.start()
    core2 = b.BridgeCore(provider='amap', amap_key='x', port=srv2.port)
    r2 = core2.step(time.monotonic(), 41.7800, 123.4000, (41.7900, 123.4000))
    srv2.done.wait(3.0)
    check('WGS 位置 -> 推 wgs84 版本', r2.get('datum') == 'wgs84', str(r2.get('datum')))
    check('WGS 位置偏离 < 5m', r2.get('off_m', 99) < 5.0, '%s m' % r2.get('off_m'))
    srv2.sock.close()

    # 高德挂掉 -> OSRM 兜底（这里把 osrm 也 mock 掉，只验证分支）
    b.fetch_osrm_orig = b.fetch_osrm
    b.fetch_osrm = lambda *a, **k: (_north_wgs(41.7800, 123.4000, 600, 10), 600.0, 60.0, [])
    b._get = lambda url, timeout, retries=2: {'status': '0', 'info': 'INVALID', 'infocode': '10001'}
    srv3 = FakeCarrotMan()
    srv3.start()
    core3 = b.BridgeCore(provider='amap', amap_key='bad', port=srv3.port)
    r3 = core3.step(time.monotonic(), 41.7800, 123.4000, (41.7900, 123.4000))
    srv3.done.wait(3.0)
    check('高德失败自动兜底 OSRM', r3['action'] == 'push' and 'fallback' in str(r3.get('src')), str(r3))
    srv3.sock.close()
    b.fetch_osrm = b.fetch_osrm_orig
  finally:
    b._get = orig
    srv.sock.close()


# ---------------------------------------------------------------- T6 真管线

def load_carrot_math():
  """从 carrot_man.py 里抽出纯数学函数，不 import 整个 openpilot"""
  src = open(CARROT_MAN_PY, 'r', encoding='utf-8').read()
  tree = ast.parse(src)
  want = {'haversine', 'closest_point_on_segment', 'get_path_after_distance',
          'calculate_angle', 'gps_to_relative_xy', 'calculate_curvature'}
  nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
  got = {n.name for n in nodes}
  if got != want:
    raise RuntimeError('抽取失败，缺: %s' % (want - got))
  mod = ast.Module(body=nodes, type_ignores=[])
  ns = {'math': math}
  exec(compile(mod, CARROT_MAN_PY, 'exec'), ns)
  return ns


class LineShim:
  """shapely.geometry.LineString 的最小替身：只要 length / interpolate"""

  def __init__(self, pts):
    self.pts = list(pts)
    self.seg = []
    self.length = 0.0
    for a, b in zip(self.pts, self.pts[1:]):
      d = math.hypot(b[0] - a[0], b[1] - a[1])
      self.seg.append((self.length, d, a, b))
      self.length += d

  def interpolate(self, dist):
    dist = max(0.0, min(dist, self.length))
    for s0, d, a, b in self.seg:
      if s0 + d >= dist or (s0, d) == self.seg[-1][:2]:
        t = 0.0 if d == 0 else (dist - s0) / d
        return _P(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    return _P(self.pts[-1][0], self.pts[-1][1])


class _P:
  __slots__ = ('x', 'y')

  def __init__(self, x, y):
    self.x, self.y = x, y


def t6_pipeline(b, navi_points):
  print('\nT6 真管线（carrot_man 的几何函数 + 10m 重采样 + 曲率 + 限速表）')
  ns = load_carrot_math()
  pts = [(lon, lat) for lon, lat in navi_points]
  # 起点放在弯道前 ~150m（合成路线：0-500m 直道、500-563m 右转、其后东向直道）。
  # 注意 pts 是抽稀后的 20m 间隔，就是 carrot_man 真实收到的样子；窗口 300m 要框住弯道。
  target = 350.0
  acc = 0.0
  i0 = 0
  for i in range(len(pts) - 1):
    acc += b.haversine(pts[i][1], pts[i][0], pts[i + 1][1], pts[i + 1][0])
    if acc >= target:
      i0 = i
      break
  start = pts[i0]
  bearing = math.degrees(math.atan2(pts[i0 + 1][1] - pts[i0][1], pts[i0 + 1][0] - pts[i0][0]))
  bearing = (90.0 - bearing) % 360.0  # 数学角 -> 车头角（北=0）

  path, idx, closest = ns['get_path_after_distance'](0, pts, start, 300)
  check('窗口覆盖弯道', b.path_length([(c[0], c[1]) for c in path]) > 250,
        '起点 %.0fm, 窗口 %.0fm' % (target, b.path_length([(c[0], c[1]) for c in path])))
  check('get_path_after_distance 有输出', len(path) >= 3, '%d 点' % len(path))

  rel = ns['gps_to_relative_xy'](path, closest, bearing)
  check('gps_to_relative_xy 长度一致', len(rel) == len(path), '%d' % len(rel))
  ys = [p[0] for p in rel]
  xs = [p[1] for p in rel]
  check('纵向单调向前（y 递增）', all(b2 >= b1 - 1.0 for b1, b2 in zip(ys, ys[1:])), 'y %.0f..%.0f' % (ys[0], ys[-1]))
  check('起点横向≈0', abs(xs[0]) < 1.0, '%.2f m' % xs[0])

  line = LineShim(rel)
  res, dists = [], []
  d = 0.0
  while d <= line.length:
    p = line.interpolate(d)
    res.append((p.x, p.y))
    dists.append(d)
    d += 10.0
  check('10m 重采样点数 ≈ 长度/10', abs(len(res) - (line.length / 10 + 1)) <= 2,
        '%d 点 / 长 %.0f m' % (len(res), line.length))

  sample = 4
  curv = []
  for i in range(max(0, len(res) - sample * 2)):
    curv.append(ns['calculate_curvature'](res[i], res[i + sample], res[i + sample * 2]))
  check('曲率序列非空', len(curv) > 3, '%d' % len(curv))
  check('直道段曲率≈0', max(abs(c) for c in curv[:3]) < 0.01, 'max %.4f' % max(abs(c) for c in curv[:3]))
  check('弯道段曲率被识别', max(abs(c) for c in curv) > 0.01, 'max %.4f' % max(abs(c) for c in curv))

  # 限速查表（carrot_man 里的 V_CURVE_LOOKUP_BP / VALS）
  bp = [0., 1 / 800., 1 / 670., 1 / 560., 1 / 440., 1 / 360., 1 / 265., 1 / 190., 1 / 135., 1 / 85., 1 / 55., 1 / 30., 1 / 15.]
  val = [300, 150, 120, 110, 100, 90, 80, 70, 60, 50, 45, 35, 30]
  speeds = []
  for c in curv:
    k = abs(c)
    s = val[-1]
    for i in range(len(bp) - 1):
      if bp[i] <= k <= bp[i + 1]:
        t = (k - bp[i]) / (bp[i + 1] - bp[i])
        s = val[i] + t * (val[i + 1] - val[i])
        break
    speeds.append(s)
  check('曲率限速落在 30~300 之间', min(speeds) >= 30 and max(speeds) <= 300,
        'min %.0f max %.0f kph' % (min(speeds), max(speeds)))


# ---------------------------------------------------------------- T7 目的地文件

def t7_goal(b):
  print('\nT7 目的地文件（carrot_serv -> /tmp/op_navigation_goal -> bridge）')
  fd, path = tempfile.mkstemp(prefix='navigation_goal_')
  os.close(fd)
  cases = [
    ('41.782587,123.401593', (41.782587, 123.401593), 'lat,lon'),
    ('123.401593,41.782587', (41.782587, 123.401593), 'lon,lat 反序自动纠正'),
    ('41.200000,123.400000;', (41.2, 123.4), '尾部分号容错'),
    ('0,0', None, '零值当无效'),
    ('', None, '空文件'),
    ('abc,def', None, '非法内容'),
  ]
  for content, expect, name in cases:
    with open(path, 'w', encoding='utf-8') as f:
      f.write(content)
    got = b.read_goal(path)
    ok = (got is None and expect is None) or (
        got is not None and expect is not None and abs(got[0] - expect[0]) < 1e-6 and abs(got[1] - expect[1]) < 1e-6)
    check(name, ok, '%s -> %s' % (content or '(空)', got))
  os.unlink(path)


# ---------------------------------------------------------------- 路线生成

def make_route_file(path):
  """合成一条：北向直道 500m -> 半径 40m 右转 -> 东向直道 500m，每 2m 一个点"""
  lat0, lon0 = 41.7800, 123.4000
  m_per_deg_lat = 40008000.0 / 360.0
  m_per_deg_lon = m_per_deg_lat * math.cos(math.radians(lat0))
  pts = []

  def add(dn, de):
    pts.append((lon0 + de / m_per_deg_lon, lat0 + dn / m_per_deg_lat))

  for i in range(0, 501, 2):
    add(i, 0.0)
  r = 40.0
  for deg in range(0, 91, 1):
    a = math.radians(deg)
    add(500 + r * math.sin(a), r - r * math.cos(a))
  for i in range(2, 501, 2):
    add(500 + r, r + i)
  with open(path, 'w', encoding='utf-8') as f:
    json.dump({'coordinates': [[c[0], c[1]] for c in pts]}, f)
  return pts


# ------------------------------------------------- T12 导航灯位（位置先验）

def t12_lights(b):
  print('\nT12 导航灯位（第三源：只做位置先验，不做判色）')

  # --- 1) 字段自适应。高德不同版本/权限返回的结构不一致，不能按记忆写死。
  p = {'steps': [
    {'traffic_lights': [{'id': 'A', 'lon': '123.400000', 'lat': '41.780000'}]},
    {'traffic_lights': {'id': 'B', 'location': '123.401000,41.780000'}},   # dict 而非 list
    {'traffic_lights': [{'id': 'C', 'lon': '', 'lat': ''},                 # 空值
                        {'id': 'D'}]},                                     # 缺坐标
    {'polyline': 'only,route'},                                            # 没有灯位
    {'traffic_lights': [{'id': 'E', 'lon': '0.1', 'lat': '0.1'}]},          # 境外坐标
  ]}
  raw = b.parse_traffic_lights(p)
  check('lon/lat 与 location 两种写法都能解析',
        [x['id'] for x in raw] == ['A', 'B'], [x['id'] for x in raw])
  check('空值/缺坐标/境外坐标被跳过（不猜）',
        all(x['id'] in ('A', 'B') for x in raw) and len(raw) == 2, len(raw))

  # --- 2) 同一路口的多条记录要合并，否则前方灯数会来回跳
  near = [{'id': 'L%d' % i, 'lon': 123.4 + i * 1e-5, 'lat': 41.78, 'status': ''}
          for i in range(4)]
  far = {'id': 'X', 'lon': 123.4 + 1e-3, 'lat': 41.78, 'status': ''}
  c = b.cluster_lights(near + [far])
  check('25m 内合并为一个路口', len(c) == 2, [x['id'] for x in c])
  check('4 条记录只剩 1 条代表', c[0]['id'] == 'L0', c[0]['id'])

  # --- 3) 沿路投影 + 前方判定
  line = [(123.4, 41.78 + i * 1e-4) for i in range(11)]     # 正北，约 111m
  s0, off0 = b.project_on_path(41.7800, 123.4, line)
  check('起点投影 s≈0', s0 < 2.0 and off0 < 2.0, 's=%.1f off=%.1f' % (s0, off0))
  s_mid, _ = b.project_on_path(41.7805, 123.4, line)
  check('中点投影 s≈55m', abs(s_mid - 55.0) < 3.0, '%.1f' % s_mid)

  ls = [(30.0, 'L1'), (120.0, 'L2')]
  d, lid, n = b.ahead_light(ls, 0.0)
  check('取前方最近的一盏', abs(d - 30.0) < 1e-6 and lid == 'L1' and n == 2,
        'd=%.0f id=%s n=%d' % (d, lid, n))
  d2, lid2, n2 = b.ahead_light(ls, 100.0)
  check('过了一盏后指向下一盏', lid2 == 'L2' and abs(d2 - 20.0) < 1e-6,
        'd=%.0f id=%s' % (d2, lid2))
  d3, _, n3 = b.ahead_light(ls, 400.0)
  check('超出 horizon 不算前方', d3 is None and n3 == 0, '%s %d' % (d3, n3))
  d4, _, n4 = b.ahead_light([(5.0, 'L1')], 10.0)
  check('刚过停止线仍算「就在灯下」', d4 == 0.0 and n4 == 1, 'd=%s n=%d' % (d4, n4))
  d5, _, n5 = b.ahead_light([(5.0, 'L1')], 20.0)
  check('过 8m 以上才真正算过完', d5 is None and n5 == 0, '%s %d' % (d5, n5))

  # --- 4) 核心：灯位必须跟随路线做同一次基准转换
  # 高德给的灯位是 GCJ-02。如果车定位是 WGS84，路线会被转成 WGS84，
  # 灯位不跟着转就会和路线差几百米 —— 表现为「前方一直有灯，永远到不了」。
  base = _north_wgs(41.7800, 123.4000, 200, 5.0)          # (lon,lat)，20m 间隔
  w_lon, w_lat = base[20]                                 # 路线上 ~100m 处
  g_lat, g_lon = b.wgs84_to_gcj02(w_lat, w_lon)           # 高德口径的同一个点
  gcj_route = _to_gcj(base, b)
  coords, tag = b.align_datum(gcj_route, 41.7800, 123.4000, native='gcj02')
  check('WGS 位置 + GCJ 路线 -> 路线转 wgs84', tag == 'wgs84', tag)

  lights = [{'id': 'L', 'lon': g_lon, 'lat': g_lat, 'status': ''}]
  wrong = b.dist_to_path(g_lat, g_lon, coords)            # 没转
  fixed = b.convert_lights(lights, b.gcj02_to_wgs84)
  right = b.dist_to_path(fixed[0]['lat'], fixed[0]['lon'], coords)
  check('未转换时灯位偏出几百米（证明必须转）', wrong > 200.0, '%.0f m' % wrong)
  check('同转后灯位贴路 < 30m', right < 30.0, '%.1f m' % right)

  core = b.BridgeCore(provider='file')
  _c, datum3, _o, lights3 = core._prepare(gcj_route, 41.7800, 123.4000,
                                          'gcj02', list(lights))
  check('_prepare 端到端把灯位一起转了',
        datum3 == 'wgs84' and lights3 and
        b.dist_to_path(lights3[0]['lat'], lights3[0]['lon'], _c) < 30.0,
        '%.1f m' % (b.dist_to_path(lights3[0]['lat'], lights3[0]['lon'], _c)
                    if lights3 else -1))

  # --- 5) 落盘格式（上层 carrot_functions 与视觉都读它）
  d = tempfile.mkdtemp(prefix='tl_ahead_')
  pth = os.path.join(d, 'ahead.json')
  b.write_ahead(pth, 42.34, 2, 120.0, 3000.0, 'wgs84', 7, {'src': 'amap'})
  obj = json.load(open(pth, encoding='utf-8'))
  check('落盘字段齐全', obj['dist'] == 42.3 and obj['n'] == 2 and obj['total'] == 7
        and obj['datum'] == 'wgs84' and obj['src'] == 'amap', obj)
  check('原子写不留 .tmp', not [f for f in os.listdir(d) if f.endswith('.tmp')],
        os.listdir(d))

  b.write_ahead(os.path.join(d, 'none.json'), None, 0, None, 0.0, 'wgs84', 0)
  obj2 = json.load(open(os.path.join(d, 'none.json'), encoding='utf-8'))
  check('无灯时 dist 为 null（不是 0，0 会被当成「就在灯下」）',
        obj2['dist'] is None, obj2['dist'])

  b.write_lights(os.path.join(d, 'lights.json'), lights3 or lights, _c, datum3)
  obj3 = json.load(open(os.path.join(d, 'lights.json'), encoding='utf-8'))
  check('灯位清单带沿路里程', obj3['n'] >= 1 and 's' in obj3['lights'][0], obj3['lights'][0])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('-v', '--verbose', action='store_true')
  args = ap.parse_args()

  b = load_bridge()
  tmpdir = tempfile.mkdtemp(prefix='navroute_')
  route_file = os.path.join(tmpdir, 'route.json')
  make_route_file(route_file)

  t1_wire(b)
  srv_pts = t2_end2end(b, route_file)
  t3_thin(b)
  t4_logic(b, route_file)
  t5_datum(b)
  t5b_datum_gcj(b)
  t7_goal(b)
  t8_amap_parse(b)
  t9_key(b)
  t10_trim(b)
  t11_amap_e2e(b)
  t12_lights(b)
  if srv_pts:
    t6_pipeline(b, srv_pts)

  n_fail = sum(1 for s, _, _ in results if s == FAIL)
  print('\n' + '=' * 62)
  print('%d 项检查，%d 通过，%d 失败' % (len(results), len(results) - n_fail, n_fail))
  return 1 if n_fail else 0


if __name__ == '__main__':
  sys.exit(main())
