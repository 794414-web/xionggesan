#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nav_route_bridge.py -- 给 carrot_man 补「完整路线」(naviPaths)

为什么需要
----------
车机 App 只推 TBT 指引（下一转距离/类型/路名/限速/经纬度），不推路线几何。
于是 carrot_man.carrot_navi_route() 里 navi_points_active 恒 False，naviPaths 恒空
-> op 拿不到前方完整路径点，无法预判远端曲率、无法做路线预览。

链路（仓库里现成的入口，一行 C++ 都不用动）
--------------------------------------------
  nav_route_bridge --TCP 7709--> carrot_man.carrot_route()
      -> self.navi_points -> carrot_navi_route() -> carrot_serv.update_navi()
      -> msg.carrotMan.naviPaths

  协议（与 carrot_man.carrot_route 严格同构）：
    4 字节大端总长 + N x 8 字节（每 8 字节 = BE float32 lon, BE float32 lat）

  注意：float32 在 lon=123.4 处的量化步长约 1.5e-5 deg ~= 1.2 m，抽稀取 20 m 足够。

输入
----
  当前位置：carrotMan.xPosLat / xPosLon（App 或车机 GPS，可能是 GCJ-02 也可能是 WGS84）
  目的地  ：/tmp/op_navigation_goal（carrot_serv 从 App 的 goalPosX/Y 落盘）
            或 NavDestination 参数，或 --dest 手工指定

路线源（默认 amap）
-------------------
  amap : 高德 v3 driving（GCJ-02 输出）。key 取法见 resolve_amap_key()：
           1) --amap-key     2) 环境变量 AMAP_KEY
           3) openpilot Params 的 AMapKey1 / AMapKey2（fleet_manager「高德key」页填的那个）
           4) 直接读参数文件 /data/params/d/AMapKey1（未注册键 Param 读不到时的兜底）
         key 必须是「Web服务」类型，Web端(JS) key 会返回 10009。
  osrm : 公共 OSRM，无需 key（WGS84），amap 失败时自动兜底
  file : 离线 json（本地模拟器 / 无网用）
         支持 [[lon,lat],...] 或 {"coordinates":[[lon,lat],...]}

坐标系
------
  carrot_man 消费端拿 current_position=(vpPosPointLon, vpPosPointLat) 去和 navi_points
  比对（get_path_after_distance），所以推过去的路线必须和「当前位置」同一个基准。
  align_datum() 会用「哪个版本让当前位置更贴路线」自动判，方向由 route 的原生基准决定：
    原生 GCJ-02（高德）-> 可以选 GCJ-02（位置也是 GCJ）或转成 WGS84（位置是 WGS）
    原生 WGS84（OSRM）  -> 可以选 WGS84 或转成 GCJ-02

用法
----
  # 车上真跑（默认高德）
  .venv/bin/python -m selfdrive.carrot.nav_route_bridge
  .venv/bin/python -m selfdrive.carrot.nav_route_bridge --provider osrm
  .venv/bin/python -m selfdrive.carrot.nav_route_bridge --amap-key xxxxxxxx

  # 本地模拟器（CP 包根 + 纯 Python 公共表；完整自测使用本机端口）
  python3 -m tools.nav_route_selftest
"""
from opendbc.feature_compat import environment_value
from openpilot.selfdrive.experience.paths import FeaturePaths
import argparse
import json
import math
import os
import socket
import struct
import sys
import time
import urllib.request

ROUTE_PORT = 7709
THIN_M = 20.0          # 抽稀间隔
REROUTE_M = 40.0       # 偏离超过这个距离就重算
MAX_AGE_S = 240.0      # 路线最长复用时间
MIN_POINTS = 4         # 少于这个点数当失败
MAX_ROUTE_M = 60000.0  # 只推前 60 km，避免超长路线把对端几何计算拖慢
DEDUPE_M = 0.5         # 相邻点去重阈值

GOAL_FILE = FeaturePaths.from_environment(os.environ).navigation_goal     # carrot_serv 落盘：x,y
OSRM_URL = 'https://router.project-osrm.org/route/v1/driving/{coords}'
AMAP_URL = 'https://restapi.amap.com/v3/direction/driving'

# ---- 导航灯位（[navigation_light_prior] 第三源，只做「位置先验」，不做判色）
TL_CLUSTER_M = 25.0        # 同一路口的多条 traffic_lights 记录合并半径
TL_AHEAD_HORIZON_M = 300.0 # 只关心这么远以内的灯
TL_AHEAD_BEHIND_M = 8.0    # 刚过停止线仍算「在此灯下」，不立刻降级
_TL_DIR = '/dev/shm' if os.path.isdir('/dev/shm') else '/tmp'
TL_AHEAD_FILE = FeaturePaths.from_environment(os.environ, _TL_DIR).navigation_light_ahead
TL_LIGHTS_FILE = FeaturePaths.from_environment(os.environ, _TL_DIR).navigation_lights

# 高德 infocode -> 人话（只列真正会遇到的）
AMAP_ERRORS = {
  '10001': 'key 无效或未开通「Web服务」',
  '10002': 'key 无权限调用路径规划',
  '10003': '今日调用量已超限',
  '10004': '调用过于频繁（限速）',
  '10009': 'key 类型不匹配：这是 Web端(JS) key，必须换「Web服务」key',
  '10044': '当日配额已用完',
  '20000': '参数错误',
  '20001': '缺少必填参数',
  '20003': '坐标格式不对',
  '20800': '路径规划失败（起点离路太远/不可达）',
  '20802': '起点不可达',
  '20803': '终点不可达',
}


# ---------------------------------------------------------------- 基础几何

def haversine(lat1, lon1, lat2, lon2):
  r = 6371000.0
  p1, p2 = math.radians(lat1), math.radians(lat2)
  dp = p2 - p1
  dl = math.radians(lon2 - lon1)
  a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
  return 2 * r * math.asin(math.sqrt(a))


def path_length(coords):
  """coords = [(lon,lat), ...] -> 总长（米）"""
  total = 0.0
  for (lon1, lat1), (lon2, lat2) in zip(coords, coords[1:]):
    total += haversine(lat1, lon1, lat2, lon2)
  return total


def dist_to_path(lat, lon, coords):
  """当前点到折线的最小距离（点采样近似，够用）"""
  best = float('inf')
  for c_lon, c_lat in coords:
    d = haversine(lat, lon, c_lat, c_lon)
    if d < best:
      best = d
  return best


# ---------------------------------------------------------------- 导航灯位

def parse_traffic_lights(path_obj):
  """从高德 path 里抽灯位，返回 [{'lon','lat','id','status'}]（原基准、未聚类）。

  重要：高德 Web 服务只告诉「这个坐标有红绿灯」，**不返回实时灯色**。
  灯色是 App 端能力（私有协议），HTTP 接口拿不到。所以这里得到的是灯位，
  不是灯态 —— 由此决定它只能当位置先验，绝不能参与判红判绿。

  字段名做自适应：有的版本给 lon/lat 两个字段，有的只给 location="lon,lat"，
  有的把 traffic_lights 写成 dict 而不是 list。不猜 schema，能取到就取。
  """
  out = []
  for st in (path_obj.get('steps') or []):
    items = st.get('traffic_lights')
    if not items:
      continue
    if isinstance(items, dict):
      items = [items]
    for it in items:
      if not isinstance(it, dict):
        continue
      lon = lat = None
      try:
        lon, lat = float(it.get('lon')), float(it.get('lat'))
      except (TypeError, ValueError):
        loc = str(it.get('location') or '')
        if ',' in loc:
          try:
            a, b = loc.split(',')[:2]
            lon, lat = float(a), float(b)
          except ValueError:
            lon = lat = None
      if lon is None or lat is None:
        continue
      if not (70.0 <= lon <= 140.0 and 15.0 <= lat <= 55.0):
        continue                      # 明显不是中国境内的坐标，丢掉
      out.append({'lon': lon, 'lat': lat,
                  'id': str(it.get('id') or ''),
                  'status': str(it.get('status') or '')})
  return out


def cluster_lights(lights, eps=TL_CLUSTER_M):
  """同一路口会返回多条记录（不同方向/相位），按距离合并。

  不合并的话「一个路口 4 个灯」会让前方灯数和最近距离来回跳，
  视觉采样率跟着抖，白烧算力。
  """
  out = []
  for it in lights:
    for k in out:
      if haversine(it['lat'], it['lon'], k['lat'], k['lon']) <= eps:
        if it['status'] and not k['status']:
          k['status'] = it['status']
        break
    else:
      out.append(dict(it))
  return out


def convert_lights(lights, fn):
  """给灯位施加与路线相同的基准转换。fn(lat,lon)->(lat,lon)，同 _convert_path。"""
  out = []
  for it in lights:
    a_lat, a_lon = fn(it['lat'], it['lon'])
    out.append(dict(it, lat=a_lat, lon=a_lon))
  return out


def project_on_path(lat, lon, coords):
  """把点投到折线上，返回 (s_m, d_perp)：沿路累计里程 + 偏离量。

  用「点到线段」而不是「点到最近顶点」：路线抽稀后点间隔 20m，
  只取最近顶点会让 s 出现 ±10m 台阶 —— 表现为「过了停止线 dist 还是 0」
  并且下一盏灯要晚 20m 才出现。
  局部平面近似（几百米内误差可忽略），比逐段 haversine 快得多。
  """
  if len(coords) < 2:
    return 0.0, 0.0
  lat0, lon0 = coords[0][1], coords[0][0]
  kx = 111320.0 * math.cos(math.radians(lat0))
  ky = 110574.0
  px, py = (lon - lon0) * kx, (lat - lat0) * ky

  best_s, best_d = 0.0, float('inf')
  s_acc = 0.0
  ax = ay = 0.0
  for i in range(1, len(coords)):
    bx, by = (coords[i][0] - lon0) * kx, (coords[i][1] - lat0) * ky
    dx, dy = bx - ax, by - ay
    seg = math.hypot(dx, dy)
    if seg > 1e-6:
      t = ((px - ax) * dx + (py - ay) * dy) / (seg * seg)
      t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
      d = math.hypot(px - (ax + t * dx), py - (ay + t * dy))
      if d < best_d:
        best_d, best_s = d, s_acc + t * seg
    s_acc += seg
    ax, ay = bx, by
  return best_s, best_d


def lights_with_s(lights, coords):
  """给每个灯算它在路线上的累计里程 -> [(s_light, id)]。

  灯不在路线上的（相邻路口/辅路）会被投影到一个较远的点，距离上仍然可用：
  我们只问「前面 300m 内有没有灯」，差十几米不影响结论。
  """
  out = []
  for it in lights:
    s, _d = project_on_path(it['lat'], it['lon'], coords)
    out.append((s, it.get('id') or ''))
  return out


def ahead_light(lights_s, s_now, horizon=TL_AHEAD_HORIZON_M,
                behind=TL_AHEAD_BEHIND_M):
  """前方最近的灯。返回 (距离, id, horizon 内灯数)；没有则 (None, '', 0)。

  只认「沿路径在前方」：用路线里程判断，不用航向夹角 —— 路线点序就是前进方向，
  比算航向可靠（静止时航向是噪声）。
  """
  best, best_id, n = None, '', 0
  for s_l, lid in lights_s:
    d = s_l - s_now
    if d < -behind or d > horizon:
      continue
    n += 1
    d = max(0.0, d)              # 刚过停止线 <=0，按 0 算（「就在灯下」）
    if best is None or d < best:
      best, best_id = d, lid
  return best, best_id, n


def dedupe(coords, eps=DEDUPE_M):
  """去掉相邻重复点（高德 steps 拼接处会重复同一坐标）"""
  out = []
  for c in coords:
    if not out or haversine(out[-1][1], out[-1][0], c[1], c[0]) > eps:
      out.append(c)
  return out


def thin(coords, step=THIN_M):
  """按累计距离抽稀，首尾必留"""
  if len(coords) < 2:
    return list(coords)
  out = [coords[0]]
  acc = 0.0
  last = coords[0]          # 逐点推进的"上一个点"
  for c in coords[1:]:
    acc += haversine(last[1], last[0], c[1], c[0])   # 必须是相邻点距离，不能用固定锚点
    last = c
    if acc >= step:
      out.append(c)
      acc = 0.0
  if out[-1] != coords[-1]:
    out.append(coords[-1])
  return out


def trim_len(coords, max_m=MAX_ROUTE_M):
  """截到前 max_m 米（尾点保留一个，避免对端算出无穷远曲率）"""
  if len(coords) < 3 or path_length(coords) <= max_m:
    return list(coords)
  out = [coords[0]]
  acc = 0.0
  for a, c in zip(coords, coords[1:]):
    acc += haversine(a[1], a[0], c[1], c[0])
    out.append(c)
    if acc >= max_m:
      break
  return out


# ---------------------------------------------------------------- 坐标系
# 车机 App（高德 SDK）给的是 GCJ-02；OSM/OSRM 是 WGS84。混用会整体偏 300~500 m，
# 路线预览会错一条街，最要命的是 get_path_after_distance 找不到起点（路线整体失效）。

_A = 6378245.0
_EE = 0.00669342162296594323


def _out_of_china(lat, lon):
  return not (0.8293 <= lat <= 55.8271 and 72.004 <= lon <= 137.8347)


def _tlat(x, y):
  r = (-100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x)))
  r += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
  r += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
  r += (160.0 * math.sin(y / 12.0 * math.pi) + 320 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
  return r


def _tlon(x, y):
  r = (300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x)))
  r += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
  r += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
  r += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
  return r


def wgs84_to_gcj02(lat, lon):
  if _out_of_china(lat, lon):
    return lat, lon
  dlat = _tlat(lon - 105.0, lat - 35.0)
  dlon = _tlon(lon - 105.0, lat - 35.0)
  rad_lat = lat / 180.0 * math.pi
  magic = math.sin(rad_lat)
  magic = 1 - _EE * magic * magic
  sqrt_magic = math.sqrt(magic)
  dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrt_magic) * math.pi)
  dlon = (dlon * 180.0) / (_A / sqrt_magic * math.cos(rad_lat) * math.pi)
  return lat + dlat, lon + dlon


def gcj02_to_wgs84(lat, lon):
  """一次迭代反解，误差 < 1 m"""
  if _out_of_china(lat, lon):
    return lat, lon
  g_lat, g_lon = wgs84_to_gcj02(lat, lon)
  return lat - (g_lat - lat), lon - (g_lon - lon)


def _convert_path(coords, fn):
  out = []
  for lon_i, lat_i in coords:
    a_lat, a_lon = fn(lat_i, lon_i)
    out.append((a_lon, a_lat))
  return out


def align_datum(coords, lat, lon, native='wgs84', verbose=False):
  """把路线换到「和当前位置同一基准」，返回 (coords_out, 输出基准 tag)。

  native 是路线本来的基准：
    'wgs84' -> 候选 = 原样 / 转 GCJ-02
    'gcj02' -> 候选 = 原样 / 转 WGS84
  判据：谁让当前位置更贴路线就用谁（差值要明显才切换，避免抖动）。
  """
  d_native = dist_to_path(lat, lon, coords)
  if native == 'gcj02':
    alt = _convert_path(coords, gcj02_to_wgs84)
    alt_tag = 'wgs84'
  else:
    alt = _convert_path(coords, wgs84_to_gcj02)
    alt_tag = 'gcj02'
  d_alt = dist_to_path(lat, lon, alt)
  if verbose:
    print('datum: %s %.1fm / %s %.1fm' % (native, d_native, alt_tag, d_alt))
  if d_alt < d_native * 0.6:
    return alt, alt_tag
  return coords, native


# ---------------------------------------------------------------- 落盘（IPC）

def _atomic_write(path, text):
  """先写 .tmp 再 rename：读端永远不会读到半截 JSON。"""
  tmp = '%s.%d.tmp' % (path, os.getpid())
  with open(tmp, 'w', encoding='utf-8') as f:
    f.write(text)
  os.replace(tmp, path)


def write_ahead(path, dist, n, s_now, route_m, datum, total, extra=None):
  """前方灯距落盘（1Hz）。失败只当没写，绝不影响取路线。"""
  obj = {'ts': round(time.time(), 3),
         'dist': None if dist is None else round(float(dist), 1),
         'n': int(n), 'total': int(total),
         's': None if s_now is None else round(float(s_now), 1),
         'route_m': round(float(route_m or 0.0), 1),
         'datum': datum}
  if extra:
    obj.update(extra)
  try:
    _atomic_write(path, json.dumps(obj, ensure_ascii=False))
  except OSError:
    pass


def write_lights(path, lights, coords, datum):
  """灯位清单落盘（路线变化时才写）：复盘「这条路上到底有几个灯、在哪」。"""
  ls = lights_with_s(lights, coords)
  rows = [{'id': lid, 's': round(s, 1),
           'lon': round(it['lon'], 6), 'lat': round(it['lat'], 6)}
          for (s, lid), it in zip(ls, lights)]
  try:
    _atomic_write(path, json.dumps({'ts': round(time.time(), 3), 'datum': datum,
                                    'n': len(rows), 'lights': rows},
                                   ensure_ascii=False))
  except OSError:
    pass


# ---------------------------------------------------------------- 线格式

def encode(coords):
  """coords = [(lon,lat),...] -> carrot_man 能吃的字节流"""
  payload = bytearray()
  for lon, lat in coords:
    payload += struct.pack('!ff', float(lon), float(lat))
  return struct.pack('!I', len(payload)) + bytes(payload)


def decode(buf):
  """镜像 carrot_man.carrot_route 的解码（供本地自测对拍）"""
  if len(buf) < 4:
    return []
  total = struct.unpack('!I', buf[:4])[0]
  body = buf[4:4 + total]
  out = []
  for i in range(0, len(body) - 7, 8):
    lon, lat = struct.unpack('!ff', body[i:i + 8])
    out.append((lon, lat))
  return out


def push_route(coords, host='127.0.0.1', port=ROUTE_PORT, timeout=5.0):
  data = encode(coords)
  with socket.create_connection((host, port), timeout=timeout) as s:
    s.sendall(data)
  return len(coords)


# ---------------------------------------------------------------- 高德 key

def param_dirs():
  """openpilot 参数目录候选（PC 上是 ~/.comma/params/d，车上是 /data/params/d）"""
  dirs = []
  env = os.environ.get('PARAMS_DIR')
  if env:
    dirs.append(env)
  dirs.append('/data/params/d')
  dirs.append(os.path.expanduser('~/.comma/params/d'))
  return dirs


def read_param_text(key):
  """未在 params_keys.h 注册的键（AMapKey1 就是），Params.get 会抛 UnknownKeyName，
  所以直接读参数文件兜底。文件内容是裸字符串，尾部可能有 \\0 填充。"""
  for d in param_dirs():
    p = os.path.join(d, key)
    try:
      with open(p, 'rb') as f:
        raw = f.read()
    except OSError:
      continue
    s = raw.split(b'\x00')[0].decode('utf-8', 'ignore').strip()
    s = s.strip('"').strip()
    if s:
      return s
  return ''


def resolve_amap_key(explicit=''):
  """返回 (key, 来源)。顺序：命令行 > env AMAP_KEY > env AMAP_KEY_FILE > Params > 参数文件。"""
  if explicit:
    return explicit.strip(), 'cli'
  env = os.environ.get('AMAP_KEY', '').strip()
  if env:
    return env, 'env'
  kf = os.environ.get('AMAP_KEY_FILE', '').strip()
  if kf:
    try:
      with open(kf, 'r', encoding='utf-8') as f:
        s = f.read().strip()
      if s:
        return s, 'file:%s' % kf
    except OSError:
      pass
  # 便携路径（车上手工放 key 不用改参数）：/tmp/op_amap_key 或 ~/.amap_key
  for p in ('/tmp/op_amap_key', os.path.expanduser('~/.amap_key')):
    try:
      with open(p, 'r', encoding='utf-8') as f:
        s = f.read().strip()
      if s:
        return s, 'file:%s' % p
    except OSError:
      pass
  for k in ('AMapKey1', 'AMapKey2'):
    try:
      from openpilot.common.params import Params
      v = Params().get(k)
      if v:
        text = v.decode('utf-8') if isinstance(v, bytes) else str(v)
        return text.strip(), 'param:%s' % k
    except Exception:
      pass
    v = read_param_text(k)
    if v:
      return v, 'file:%s' % k
  return '', ''


def key_diagnose():
  """给 --show-key 用：逐目录报告 AMapKey1/2 文件是否存在"""
  lines = []
  for d in param_dirs():
    for k in ('AMapKey1', 'AMapKey2'):
      p = os.path.join(d, k)
      if os.path.exists(p):
        try:
          with open(p, 'rb') as f:
            raw = f.read()
        except OSError:
          lines.append('%s  存在但读不了' % p)
          continue
        s = raw.split(b'\x00')[0].decode('utf-8', 'ignore').strip().strip('"')
        lines.append('%s  %d 位  %s' % (p, len(s), mask_key(s)))
  return lines or ['(没找到 AMapKey1/AMapKey2 文件)']


def mask_key(key):
  if not key:
    return '(空)'
  if len(key) <= 8:
    return key[:2] + '***'
  return key[:4] + '...' + key[-2:] + ' (%d 位)' % len(key)


# ---------------------------------------------------------------- 路线源

def _get(url, timeout, retries=2):
  last = None
  for i in range(retries):
    try:
      req = urllib.request.Request(url, headers={'User-Agent': 'openpilot-nav-route-bridge/1.0'})
      with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))
    except Exception as e:      # 网络抖动 / 超时 / JSON 坏，重试一次
      last = e
      if i + 1 < retries:
        time.sleep(0.4)
  raise last


def fetch_osrm(lat1, lon1, lat2, lon2, timeout=8.0):
  """WGS84，(lon,lat) 列表，首点≈起点"""
  url = OSRM_URL.format(coords='%.6f,%.6f;%.6f,%.6f' % (lon1, lat1, lon2, lat2))
  url += '?overview=full&geometries=geojson'
  data = _get(url, timeout)
  if not data.get('routes'):
    raise RuntimeError('OSRM 无路线: %s' % json.dumps(data)[:160])
  rt = data['routes'][0]
  # OSRM 不含灯位：只有高德给。返回空表让上层逻辑不用分支。
  return ([(float(c[0]), float(c[1])) for c in rt['geometry']['coordinates']],
          rt.get('distance', 0.0), rt.get('duration', 0.0), [])


def fetch_amap(lat1, lon1, lat2, lon2, key, timeout=8.0):
  """高德 v3 driving，GCJ-02 输入输出。返回 (coords, dist, dur, lights)。"""
  # extensions=all 而不是 base：灯位在 steps 里，档位文档没写死，
  # 取超集最省事（多出的 tmcs 路况只多一点带宽）。1Hz 调用，代价可忽略。
  q = ('?origin=%.6f,%.6f&destination=%.6f,%.6f&extensions=all'
       '&strategy=0&key=%s') % (lon1, lat1, lon2, lat2, key)
  data = _get(AMAP_URL + q, timeout)
  if str(data.get('status')) != '1':
    code = str(data.get('infocode', ''))
    msg = AMAP_ERRORS.get(code) or data.get('info') or '未知错误'
    raise RuntimeError('高德 %s %s' % (code, msg))
  paths = (data.get('route') or {}).get('paths') or []
  if not paths:
    raise RuntimeError('高德无路线: %s' % json.dumps(data)[:160])
  p = paths[0]
  coords = []
  for st in p.get('steps', []):
    poly = st.get('polyline') or ''
    for pair in poly.split(';'):
      if ',' in pair:
        try:
          x, y = pair.split(',')
          coords.append((float(x), float(y)))
        except ValueError:
          continue
  if not coords:
    # steps 里没有 polyline（极少数情况）-> 直接判失败，让调用方走 OSRM 兜底。
    # 别拿「起终点直连」凑数：几公里的直线会和真实路网完全无关。
    raise RuntimeError('高德返回无 polyline（steps=%d）' % len(p.get('steps') or []))
  lights = cluster_lights(parse_traffic_lights(p))
  return (coords, float(p.get('distance', 0.0)), float(p.get('duration', 0.0)),
          lights)


def fetch_file(path):
  with open(path, 'r', encoding='utf-8') as f:
    data = json.load(f)
  lights = []
  if isinstance(data, dict):
    # 允许文件里也带灯位（离线复现路口用）：{"coords":[...], "lights":[{"lon","lat"}]}
    lights = cluster_lights([it for it in (data.get('lights') or [])
                             if isinstance(it, dict) and 'lon' in it and 'lat' in it])
    data = data.get('coordinates') or data.get('coords') or []
  return [(float(c[0]), float(c[1])) for c in data], 0.0, 0.0, lights


# ---------------------------------------------------------------- 核心逻辑

def read_goal(path=GOAL_FILE):
  """返回 (lat, lon) 或 None。

  carrot_serv 写的是 App 的 goalPosX/goalPosY，顺序不确定（X 可能是 lon 也可能 lat），
  这里按取值范围自动判：中国纬度 15~55、经度 70~140。
  """
  try:
    with open(path, 'r', encoding='utf-8') as f:
      s = f.read().strip()
  except OSError:
    return None
  if not s:
    return None
  try:
    parts = s.replace(';', ',').split(',')
    a, b = float(parts[0]), float(parts[1])
  except (ValueError, IndexError):
    return None
  if 15.0 <= a <= 55.0 and 70.0 <= b <= 140.0:
    return a, b          # (lat, lon)
  if 70.0 <= a <= 140.0 and 15.0 <= b <= 55.0:
    return b, a          # 反过来写的是 (lon, lat)
  return None


class BridgeCore:
  """纯逻辑，不碰消息。step() 返回要做的动作，方便本地自测。"""

  def __init__(self, provider='amap', amap_key='', route_file=None,
               port=ROUTE_PORT, reroute_m=REROUTE_M, max_age_s=MAX_AGE_S,
               verbose=False, fallback_osrm=True):
    self.provider = provider
    self.amap_key = amap_key
    self.route_file = route_file
    self.port = port
    self.reroute_m = reroute_m
    self.max_age_s = max_age_s
    self.verbose = verbose
    self.fallback_osrm = fallback_osrm and provider != 'file'

    self.route = None        # 已抽稀的 [(lon,lat),...]
    self.route_goal = None   # 这份路线对应的目的地
    self.fetched_at = 0.0
    self.route_len = 0.0
    self.datum = 'wgs84'     # 实际推出去的基准
    self.native = 'wgs84'    # 路线源给的基准
    self.repush_hint = False  # 外部发现 naviPaths 空 -> 置 True
    self.push_count = 0
    self.fetch_count = 0
    self.last_error = ''
    self.last_provider = ''
    self.origin_fixed = False  # 高德起点基准纠正过
    self.lights = []          # 灯位 [{lon,lat,id,status}]，已与 route 同基准
    self.lights_s = []        # [(s_light, id)]，随 route 一次性算好
    self._lights_dirty = False
    self.retry_at = 0.0
    self.retry_delay = 5.0

  # --- 取路线
  def fetch_raw(self, lat, lon, goal):
    """返回 (raw_coords, native_datum, dist, dur, lights)"""
    g_lat, g_lon = goal
    if self.provider == 'file':
      raw, dist, dur, lights = fetch_file(self.route_file)
      return raw, 'wgs84', dist, dur, lights
    if self.provider == 'amap':
      if not self.amap_key:
        return self._fallback(lat, lon, g_lat, g_lon, '没有高德 key')
      try:
        raw, dist, dur, lights = fetch_amap(lat, lon, g_lat, g_lon, self.amap_key)
        self.last_provider = 'amap'
        return raw, 'gcj02', dist, dur, lights
      except Exception as e:
        return self._fallback(lat, lon, g_lat, g_lon, '%s: %s' % (type(e).__name__, e))
    raw, dist, dur, lights = fetch_osrm(lat, lon, g_lat, g_lon)
    self.last_provider = 'osrm'
    return raw, 'wgs84', dist, dur, lights

  def _fallback(self, lat, lon, g_lat, g_lon, why):
    """高德失败 -> OSRM 兜底（免费、无需 key，但基准是 WGS84，且没有灯位）"""
    if not self.fallback_osrm:
      raise RuntimeError('高德取路线失败: %s' % why)
    print('[navbridge] amap 失败，转 OSRM 兜底: %s' % why)
    raw, dist, dur, lights = fetch_osrm(lat, lon, g_lat, g_lon)
    self.last_provider = 'osrm(fallback)'
    self.last_error = why
    return raw, 'wgs84', dist, dur, lights

  def _prepare(self, raw, lat, lon, native, lights=None):
    """基准对齐 -> 去重 -> 抽稀 -> 截长。返回 (coords, datum, off_m, lights)"""
    coords, datum = align_datum(raw, lat, lon, native=native, verbose=self.verbose)
    # 灯位必须跟着路线走同一次基准转换。高德给的灯位是 GCJ-02；
    # 若路线因车定位是 WGS84 而被转成 WGS84，而灯位没转，
    # 两者会差 400~600m —— 表现为「前方一直有灯，永远到不了」。
    if lights and datum != native:
      fn = gcj02_to_wgs84 if native == 'gcj02' else wgs84_to_gcj02
      lights = convert_lights(lights, fn)
    coords = thin(dedupe(coords), THIN_M)
    coords = trim_len(coords, MAX_ROUTE_M)
    return coords, datum, dist_to_path(lat, lon, coords), (lights or [])

  def fetch(self, lat, lon, goal):
    """取路线并归一化。高德起点基准猜错时自动纠正一次。"""
    raw, native, dist, dur, lights = self.fetch_raw(lat, lon, goal)
    if len(raw) < MIN_POINTS:
      raise RuntimeError('路线点太少: %d' % len(raw))
    coords, datum, off, lights = self._prepare(raw, lat, lon, native, lights)
    self.origin_fixed = False

    # 高德输出一定是 GCJ-02。如果当前位置按 GCJ-02 解出来离线 150m+，
    # 说明位置其实是 WGS84（车机 GPS 直出），把起点转成 GCJ 再取一次，起点才不会落到隔壁街。
    if native == 'gcj02' and off > 150.0:
      try:
        c_lat, c_lon = wgs84_to_gcj02(lat, lon)
        raw2, dist2, dur2, lights2 = fetch_amap(c_lat, c_lon, goal[0], goal[1], self.amap_key)
        if len(raw2) >= MIN_POINTS:
          coords2, datum2, off2, lights2 = self._prepare(raw2, lat, lon, 'gcj02', lights2)
          if off2 < off - 20.0:
            coords, datum, off, dist, lights = coords2, datum2, off2, dist2, lights2
            self.origin_fixed = True
            if self.verbose:
              print('[navbridge] 起点基准纠正: %.0fm -> %.0fm (%s)' % (off, off2, datum2))
      except Exception as e:
        if self.verbose:
          print('[navbridge] 起点基准纠正失败: %s' % e)

    self.route_len = dist or path_length(coords)
    self.native = native
    self.lights = lights
    # 灯位在路线上的里程只随路线变，算一次就够（每轮重算 50灯×3000点 太费）
    self.lights_s = lights_with_s(lights, coords)
    self._lights_dirty = True     # 由 step 落盘：光调 fetch 的测试不该有副作用
    return coords, datum, off

  def update_ahead(self, lat, lon, path=None):
    """算「沿路径前方最近灯距离」并落盘。返回 (dist, n, s_now)。"""
    if not self.route or lat is None or lon is None:
      return None, 0, None
    s_now, off = project_on_path(lat, lon, self.route)
    d, _lid, n = ahead_light(self.lights_s, s_now)
    write_ahead(path or TL_AHEAD_FILE, d, n, s_now, self.route_len, self.datum,
                len(self.lights), {'off_m': round(off, 1),
                                   'src': self.last_provider or self.provider})
    return d, n, s_now

  def need_fetch(self, now, lat, lon, goal):
    if self.route is None:
      return 'no_route'
    if self.route_goal is None or haversine(goal[0], goal[1], self.route_goal[0], self.route_goal[1]) > 200.0:
      return 'goal_changed'
    if now - self.fetched_at > self.max_age_s:
      return 'stale'
    off = dist_to_path(lat, lon, self.route)
    if off > self.reroute_m:
      return 'off_route(%.0fm)' % off
    return ''

  def step(self, now, lat, lon, goal):
    """返回 dict(action=..., ...)"""
    if goal is None:
      return {'action': 'no_goal'}
    if lat is None or lon is None or abs(lat) < 1.0 or abs(lon) < 1.0:
      return {'action': 'no_pos'}

    # 前方灯距每轮刷新（idle 也要刷：车在动，距离一直在变）。
    # 这是纯旁路：失败只当没写，不影响下面任何决策。
    ahead, n_ahead, _s = self.update_ahead(lat, lon)
    if self._lights_dirty and self.route:
      write_lights(TL_LIGHTS_FILE, self.lights, self.route, self.datum)
      self._lights_dirty = False

    reason = self.need_fetch(now, lat, lon, goal)
    if not reason and self.repush_hint:
      reason = 'repush'
      self.repush_hint = False

    if not reason:
      return {'action': 'idle', 'off_m': round(dist_to_path(lat, lon, self.route), 1),
              'points': len(self.route),
              'tl_m': None if ahead is None else round(ahead, 1), 'tl_n': n_ahead}

    if reason == 'repush' and self.route is not None:
      try:
        push_route(self.route, port=self.port)
        self.push_count += 1
        return {'action': 'push', 'reason': 'repush', 'points': len(self.route), 'len_m': round(self.route_len, 1)}
      except OSError as e:
        return {'action': 'push_fail', 'reason': str(e)}

    if now < self.retry_at:
      return {'action': 'retry_wait', 'retry_in': round(self.retry_at - now, 1)}
    fetch_started = time.monotonic()
    try:
      coords, datum, off = self.fetch(lat, lon, goal)
    except Exception as e:  # 网络/解析都走这里，不抛给主循环
      self.last_error = '%s: %s' % (type(e).__name__, e)
      fetch_elapsed = max(0.0, time.monotonic() - fetch_started)
      self.retry_at = now + fetch_elapsed + self.retry_delay
      self.retry_delay = min(60.0, self.retry_delay * 2.0)
      return {'action': 'fetch_fail', 'reason': self.last_error}

    self.retry_at = 0.0
    self.retry_delay = 5.0
    self.route = coords
    self.route_goal = goal
    self.fetched_at = now
    self.datum = datum
    self.fetch_count += 1

    try:
      push_route(coords, port=self.port)
      self.push_count += 1
    except OSError as e:
      self.last_error = str(e)
      return {'action': 'push_fail', 'reason': str(e), 'points': len(coords)}

    return {'action': 'push', 'reason': reason, 'points': len(coords),
            'len_m': round(self.route_len, 1), 'src': self.last_provider,
            'native': self.native, 'datum': datum,
            'fixed_origin': self.origin_fixed,
            'off_m': round(off, 1)}


# ---------------------------------------------------------------- 运行时

def carrot_position(sm, now=None, max_age=2.0):
  """Return a valid producer-timestamped position, without renewing cached messages."""
  now = time.monotonic() if now is None else now
  try:
    source_time = float(sm.logMonoTime['carrotMan']) * 1e-9
    if not (sm.alive['carrotMan'] and sm.valid['carrotMan']
            and source_time > 0 and 0.0 <= now - source_time <= max_age):
      return None
    msg = sm['carrotMan']
    lat, lon = float(msg.xPosLat), float(msg.xPosLon)
    if (not math.isfinite(lat) or not math.isfinite(lon)
        or not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0
        or (lat == 0.0 and lon == 0.0)):
      return None
    return lat, lon
  except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
    return None


def _goal_from_params():
  try:
    from openpilot.common.params import Params
    raw = Params().get('NavDestination')
    if raw:
      d = json.loads(raw)
      return (float(d['latitude']), float(d['longitude']))
  except Exception:
    pass
  return None


def run(provider='amap', amap_key='', route_file=None, dest=None, port=ROUTE_PORT,
        interval=1.0, once=False, force=False, verbose=False, fallback_osrm=True,
        fixed_pos=None):
  """车上模式：订阅 carrotMan 拿位置，1 Hz 决策。fixed_pos 只给联调时用。"""
  # fixed_pos 联调模式（--pos）不需要 carrotMan，连 cereal 都可以不 import，
  # 这样在 PC 上也能跑通整条链路（取路线 -> 编码 -> 推 7709）。
  sm = None
  if fixed_pos is None:
    import cereal.messaging as messaging  # 只在真跑时 import，本地自测不依赖
    sm = messaging.SubMaster(['carrotMan'])

  key, key_src = resolve_amap_key(amap_key)
  if provider == 'amap':
    print('[navbridge] provider=amap key=%s (%s)' % (mask_key(key), key_src or '未找到'))
    if not key:
      print('[navbridge] 警告：没有高德 key，将只能走 OSRM 兜底')
  core = BridgeCore(provider, key, route_file, port, verbose=verbose, fallback_osrm=fallback_osrm)
  fixed_goal = dest
  empty_nav = 0

  while True:
    active_carrot = 2          # 联调模式当「导航中」处理
    navi_paths_empty = False
    if sm is not None:
      sm.update(int(interval * 1000))
      m = sm['carrotMan']
      position = carrot_position(sm)
      lat, lon = position if position is not None else (None, None)
      active_carrot = int(m.activeCarrot) if position is not None else 0
      navi_paths_empty = str(m.naviPaths) == ''
    else:
      lat, lon = fixed_pos
      time.sleep(interval)

    goal = fixed_goal or read_goal() or _goal_from_params()

    # naviPaths 连续空了 3 秒：说明 carrot_man 那边把路线清了，重推一份
    if navi_paths_empty and active_carrot > 1:
      empty_nav += 1
      if empty_nav >= 3:
        core.repush_hint = True
        empty_nav = 0
    else:
      empty_nav = 0

    # 没在导航就别去调接口（省配额；停车时也不会 4 分钟一次地空转重算）
    if not force and active_carrot <= 1:
      if core.route is not None:      # 导航结束：丢掉缓存，下次开始重新取（避免拿旧目的地的路线）
        if verbose:
          print('nav ended (activeCarrot=%d), drop route' % active_carrot)
        core.route = None
      # 灯距/灯位文件也要删掉。留在那儿会变成「新鲜但 dist=null」，
      # 读端会当成「在导航、前方无灯」-> 视觉一直停在 1Hz，且护栏判据失真。
      # 删掉才等于「没有导航」，两端都会退回原速/不护栏。
      if core.lights or os.path.exists(TL_AHEAD_FILE):
        for _p in (TL_AHEAD_FILE, TL_LIGHTS_FILE):
          try:
            os.remove(_p)
          except OSError:
            pass
        core.lights = []
        core.lights_s = []
      continue

    r = core.step(time.monotonic(), lat, lon, goal)
    status = ' '.join('%s=%s' % (k, v) for k, v in r.items())
    if r['action'] not in ('idle', 'no_goal', 'no_pos', 'retry_wait'):
      print('[navbridge]', status)
    if once and r['action'] in ('push', 'fetch_fail', 'push_fail'):
      return 0 if r['action'] == 'push' else 1


def probe_lights(amap_key, pos, dest, timeout=8.0):
  """--probe-lights：打印高德实际返回的 steps / traffic_lights 结构。

  为什么需要它：高德不同版本、不同 key 权限返回的字段并不完全一致，
  按记忆写解析就是猜。上车跑一次，看真实返回。
  结论只有两种：拿到了灯位（可用作位置先验）/ 没拿到（该 key 或该城市不支持）。
  """
  key, src = resolve_amap_key(amap_key)
  if not key:
    print('[probe-lights] 没有高德 key（%s）' % (src or '未找到'))
    return 2
  lat1, lon1 = pos
  lat2, lon2 = dest
  q = ('?origin=%.6f,%.6f&destination=%.6f,%.6f&extensions=all'
       '&strategy=0&key=%s') % (lon1, lat1, lon2, lat2, key)
  print('[probe-lights] key=%s (%s)  %.5f,%.5f -> %.5f,%.5f'
        % (mask_key(key), src or '?', lat1, lon1, lat2, lon2))
  try:
    data = _get(AMAP_URL + q, timeout)
  except Exception as e:
    print('[probe-lights] 请求失败: %s: %s' % (type(e).__name__, e))
    return 1
  if str(data.get('status')) != '1':
    code = str(data.get('infocode', ''))
    print('[probe-lights] 高德返回错误 %s %s' % (code, AMAP_ERRORS.get(code) or data.get('info')))
    return 1

  paths = (data.get('route') or {}).get('paths') or []
  if not paths:
    print('[probe-lights] 没有 paths')
    return 1
  p = paths[0]
  steps = p.get('steps') or []
  keys = sorted({k for st in steps for k in st})
  with_tl = [st for st in steps if st.get('traffic_lights')]
  raw = parse_traffic_lights(p)
  clustered = cluster_lights(raw)

  print('  steps=%d  含 traffic_lights 的 step=%d  keys=%s'
        % (len(steps), len(with_tl), ','.join(keys)))
  print('  灯位：原始 %d 条，按 %.0fm 聚类后 %d 个' % (len(raw), TL_CLUSTER_M, len(clustered)))

  if with_tl:
    sample = with_tl[0]['traffic_lights']
    txt = json.dumps(sample, ensure_ascii=False)
    print('  样例: %s%s' % (txt[:300], '...' if len(txt) > 300 else ''))
    statuses = {it['status'] for it in raw if it['status']}
    if statuses:
      print('  status 字段存在：%s（仅用于事后对比，不参与判色）' % ','.join(sorted(statuses)))
  else:
    print('  结论：这个 key/城市没返回灯位。原因可能是 extensions 档位、')
    print('        key 无该数据权限、或该城市未覆盖。导航侧就没有先验可用。')

  # 顺手把灯位沿路里程打出来：直接看出「前方第几个灯、大概多少米」
  coords = []
  for st in steps:
    for pair in (st.get('polyline') or '').split(';'):
      if ',' in pair:
        try:
          a, b = pair.split(',')
          coords.append((float(a), float(b)))
        except ValueError:
          continue
  if coords:
    coords = thin(dedupe(coords), THIN_M)
    for i, (s, lid) in enumerate(lights_with_s(clustered, coords)[:5]):
      print('  #%d %7.0fm  id=%s' % (i + 1, s, lid or '-'))
    print('  路线 %.0fm，%d 点' % (path_length(coords), len(coords)))
  return 0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--provider', default='amap', choices=['amap', 'osrm', 'file'])
  ap.add_argument('--amap-key', default='', help='不给则依次读 env AMAP_KEY / Params AMapKey1')
  ap.add_argument('--file', dest='route_file', default=None, help='provider=file 时的 json 路径')
  ap.add_argument('--dest', default=None, help='手工目的地 lat,lon（覆盖 App 下发）')
  ap.add_argument('--pos', default=None, help='手工当前位置 lat,lon（联调用，绕过 carrotMan）')
  ap.add_argument('--port', type=int, default=ROUTE_PORT)
  ap.add_argument('--interval', type=float, default=1.0)
  ap.add_argument('--once', action='store_true')
  ap.add_argument('--force', action='store_true', help='没有导航也跑（调试）')
  ap.add_argument('--no-fallback', dest='fallback_osrm', action='store_false',
                  help='高德失败时不转 OSRM')
  ap.add_argument('--verbose', action='store_true')
  ap.add_argument('--show-key', action='store_true', help='打印 key 解析结果后退出')
  ap.add_argument('--probe-lights', action='store_true',
                  help='打印高德返回的灯位结构后退出（需 --pos 与 --dest）')
  args = ap.parse_args()

  if args.show_key:
    k, src = resolve_amap_key(args.amap_key)
    print('AMAP key = %s  来源: %s' % (mask_key(k), src or '未找到'))
    print('参数目录: %s' % ', '.join(param_dirs()))
    for line in key_diagnose():
      print('  ' + line)
    return 0 if k else 1

  dest = None
  if args.dest:
    a, b = args.dest.split(',')
    dest = (float(a), float(b))
  fixed_pos = None
  if args.pos:
    a, b = args.pos.split(',')
    fixed_pos = (float(a), float(b))
  if args.probe_lights:
    if not dest or not fixed_pos:
      print('--probe-lights 需要同时给 --pos lat,lon 和 --dest lat,lon')
      return 2
    return probe_lights(args.amap_key, fixed_pos, dest)
  if args.provider == 'file' and not args.route_file:
    print('provider=file 需要 --file')
    return 2

  try:
    return run(args.provider, args.amap_key, args.route_file, dest, args.port,
               args.interval, args.once, args.force, args.verbose, args.fallback_osrm,
               fixed_pos)
  except KeyboardInterrupt:
    return 0


if __name__ == '__main__':
  sys.exit(main())
