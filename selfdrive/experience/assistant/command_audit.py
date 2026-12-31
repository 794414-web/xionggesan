#!/usr/bin/env python3
"""App 命令留证：把手机侧进来的每一条命令落到 tmpfs。

要回答的问题
------------
「App 到底有没有发 DETECT（红绿灯）？」这条链上有三个入口，谁都可能收到：

  amap_navi :4211   App 常规心跳/命令（_process_single_packet）
  amap_navi :7705   兜底监听（_cmd_recv_thread）
  carrot_man :7706  App 直连主入口 -> carrot_serv.update(carrotCmd)

只在其中一处打日志，必然漏掉「App 其实走的是另一条路」这种最常见的情况。
原来的做法是 print 到 stdout，上车跑完还要在 journalctl 里翻；而且
`_cmd_recv_thread` 只认四个白名单命令，App 若把红绿灯叫成 TRAFFIC_LIGHT
就一点痕迹都不留 —— 到时候只能靠猜。

设计约束
--------
* 不刷盘：App 2Hz 心跳会带 index，逐包落盘跑 8 小时就是几十万行。
  -> 同 (src, cmd, arg) 一个窗口内只记一次，其余只累加计数；
  -> 计数挂在下一行里（`n` 字段），所以「发生了 400 次」不会丢。
* 不拖慢主线程：任何写失败（tmpfs 满 / 目录只读）一律吞掉并停写，
  绝不让业务抛栈。
* 未知命令一定留原文：字段名不同 / 拼写不同，不看原始报文永远猜不到。
"""
from openpilot.selfdrive.experience.paths import FeaturePaths
import json
import os
import threading
import time

AUDIT_DIR = FeaturePaths.from_environment(os.environ).command_audit_dir
AUDIT_FILE = os.path.join(AUDIT_DIR, 'cmds.jsonl')

MAX_BYTES = 2 * 1024 * 1024      # 单文件上限，超了滚成 .1
DEDUP_SEC = 10.0                 # 同一条命令同一秒数内只落一行
UNKNOWN_DEDUP_SEC = 60.0         # 未知命令更稀一点
FLUSH_EVERY = 10                 # 或者攒够这么多包就强制落一行（尾部计数不丢）
RAW_MAX = 240                    # 原始报文截断长度

# 已知命令（协议里出现过的）。不在表里的按 unknown 记，但仍然落盘。
KNOWN_CMDS = ('TURN', 'OVERTAKE', 'LANECHANGE', 'DETECT', 'GETINFO',
              'KEEP', 'DISPLAY')

_lock = threading.Lock()
_st = {
  'ready': None,     # None=未探测 True=可用 False=不可用
  'last': {},        # key -> {'t':上次落盘, 'since':距上次落盘几包, 'cum':累计几包}
  'n': 0,
}


def _dedupe_key(src, cmd, arg):
  """去重键。DETECT 只按颜色去重。

  DETECT 的 arg 是 "Red Light,x,y,cnf"，坐标和置信度每帧都在变。若把整串
  当键，等于没有去重 —— 2Hz 跑两小时就把 2MB 写满、真线索被冲掉。颜色才是
  判决相关的信息，灯位细节由 index/最新一行带出来。
  """
  if cmd == 'DETECT':
    return (src, cmd, arg.split(',')[0].strip().lower())
  return (src, cmd, arg)


def _ensure():
  """首次调用时建目录。失败就永久关闭（不再每次重试刷日志）。"""
  if _st['ready'] is not None:
    return _st['ready']
  try:
    os.makedirs(AUDIT_DIR, exist_ok=True)
    _st['ready'] = True
  except OSError:
    _st['ready'] = False
  return _st['ready']


def _rotate():
  try:
    if os.path.getsize(AUDIT_FILE) <= MAX_BYTES:
      return
    os.replace(AUDIT_FILE, AUDIT_FILE + '.1')
  except OSError:
    pass


def record(src, cmd, arg='', index=None, ip='', raw=None, extra=None):
  """记一条命令。src 用 'amap4211' / 'amap7705' / 'cman7706' 这种能追溯的名字。

  返回 True 表示这次真的落盘了（自测要用）。

  落盘行的 `n` 是**该键的累计包数**（不是增量）。复盘侧用差分还原每段增量，
  这样即使进程在两次落盘之间被杀，尾部也不会丢——只是最后一段没写出来而已。
  """
  if not _ensure():
    return False

  cmd = str(cmd or '')
  cu = cmd.upper()
  arg = str(arg or '')
  unknown = bool(cu) and cu not in KNOWN_CMDS
  now = time.time()
  key = _dedupe_key(src, cu, arg)

  with _lock:
    slot = _st['last'].get(key)
    if slot is None:
      slot = {'t': 0.0, 'since': 0, 'cum': 0}
      _st['last'][key] = slot
    slot['since'] += 1
    slot['cum'] += 1
    gap = now - slot['t']
    need = (slot['t'] == 0.0
            or gap >= (UNKNOWN_DEDUP_SEC if unknown else DEDUP_SEC)
            or slot['since'] >= FLUSH_EVERY)
    if not need:
      return False
    n = slot['cum']
    slot['t'] = now
    slot['since'] = 0

  rec = {'t': round(now, 3), 'src': src, 'cmd': cmd, 'arg': arg, 'n': n}
  if index is not None:
    rec['index'] = index
  if ip:
    rec['ip'] = ip
  if unknown:
    rec['unknown'] = 1
    if raw is not None:
      rec['raw'] = _trunc(raw)
  if extra:
    rec.update(extra)

  try:
    with open(AUDIT_FILE, 'a', encoding='utf-8') as f:
      f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    _st['n'] += 1
  except OSError:
    _st['ready'] = False
    return False
  _rotate()
  return True


def _trunc(raw):
  if isinstance(raw, (dict, list)):
    try:
      s = json.dumps(raw, ensure_ascii=False)
    except (TypeError, ValueError):
      s = str(raw)
  else:
    s = str(raw)
  return s if len(s) <= RAW_MAX else s[:RAW_MAX] + '...'


def record_packet(src, json_obj, ip=''):
  """从一条已解析的 App 报文里提取命令并记录。

    没有 cmd 字段的心跳也会记一行（cmd=''）：这是「Agent 在线但没发命令」
    的唯一证据，缺了它，报告里分不清「App 没连上」和「连上了但没下发」。
  """
  if not isinstance(json_obj, dict):
    return False
  cmd = json_obj.get('cmd', '')
  if not cmd and 'carrotCmd' in json_obj:
    cmd = json_obj.get('carrotCmd') or ''
  arg = json_obj.get('arg', '')
  if arg == '' and 'carrotArg' in json_obj:
    arg = json_obj.get('carrotArg') or ''
  idx = json_obj.get('index')
  if idx is None:
    idx = json_obj.get('carrotIndex')
  return record(src, cmd, arg, index=idx, ip=ip, raw=json_obj)


def stats():
  """给自测/诊断用：本进程写了多少行、认过哪些 key。"""
  with _lock:
    return {'lines': _st['n'], 'ready': _st['ready'], 'keys': len(_st['last'])}
