#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_run_log.py —— 分析 lat_lon_recorder.py 的落盘，逐环定位抽动/出线/无纵向

用法：
  python tools/analyze_run_log.py drive_logs/run_20261201_040000.jsonl
  python tools/analyze_run_log.py --latest

输出 7 节：
  A 基本量         帧数 / 时长 / 车速范围 / latActive 分布
  B 横向观测       请求、EPS 可用及激活分列；只比较同窗有效样本
  C 相邻变化       车报角 / 连续请求角 + 过零率 + latActive 翻转次数
  D 车道线概率     单侧线采样不代表车道中心
  E 纵向链路       状态和请求摘要
  F 角差最大的 20 个可比快照
  G 证据边界       快照不能证明 ECU 采纳或故障原因
"""
import argparse
from collections import Counter
import glob
import json
import math
import os
import statistics
import sys


def finite(x):
  return type(x) in (int, float) and math.isfinite(x)


def target(r):
  # Old rows contain a cached cmd even when the request bit is clear.
  obs = r.get('lateral') or {}
  ns, value = obs.get('send_ns'), obs.get('target_deg')
  if (obs.get('requested') is True and obs.get('request_bit') is True and type(ns) is int and ns > 0
      and finite(value) and abs(value) <= 720):
    return value


def request_feedback(rows):
  """Account for every high request bit, including pending, conflicted and missing evidence."""
  groups = Counter()
  codes = Counter()
  for r in rows:
    obs = r.get('lateral') or {}
    if obs.get('request_bit') is not True:
      continue
    sent, reported = obs.get('send_ns'), obs.get('eps_ns')
    av, act = obs.get('available'), obs.get('active')
    if obs.get('requested') is not True:
      groups['请求组合冲突'] += 1
    elif (type(sent) is not int or type(reported) is not int or min(sent, reported) <= 0
          or abs(sent - reported) > 20_000_000 or type(av) is not bool or type(act) is not bool):
      groups['反馈未知'] += 1
    elif av and act:
      groups['可用且激活'] += 1
    else:
      label = '仅可用' if av else '仅激活' if act else '两位均低'
      groups[label] += 1
      codes[label, obs.get('adas_abort'), obs.get('pa_abort')] += 1
  return groups, codes


def comparable(r):
  obs = r.get('lateral') or {}
  stamps = [obs.get(k) for k in ('send_ns', 'angle_ns', 'eps_ns')]
  return (target(r) is not None and obs.get('available') is True and obs.get('active') is True
          and finite(obs.get('angle_deg')) and all(type(t) is int and t > 0 for t in stamps)
          and max(stamps) - min(stamps) <= 20_000_000)


def command_steps(rows):
  changes = []
  for prev, cur in zip(rows, rows[1:]):
    x, y = target(prev), target(cur)
    if x is None or y is None:
      continue
    a, b = prev['lateral'], cur['lateral']
    if (0 < b['send_ns'] - a['send_ns'] <= 25_000_000
        and all(type(q.get('counter')) is int and 0 <= q['counter'] < 16 for q in (a, b))
        and (b['counter'] - a['counter']) % 16 == 1):
      changes.append(abs(y - x))
  return changes


def pct(xs, q):
  if not xs:
    return float("nan")
  s = sorted(xs)
  i = int(len(s) * q)
  return s[min(i, len(s) - 1)]


def load(path):
  rows = []
  with open(path, encoding="utf-8") as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      rows.append(json.loads(line))  # Never silently join snapshots across a corrupt line.
  return rows


def sec(title):
  print("\n" + "=" * 78)
  print(title)
  print("=" * 78)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("path", nargs="?", default="")
  ap.add_argument("--latest", action="store_true")
  ap.add_argument("--dir", default="drive_logs")
  a = ap.parse_args()

  path = a.path
  if a.latest or not path:
    cand = sorted(glob.glob(os.path.join(a.dir, "run_*.jsonl")))
    if not cand:
      print("没有找到 run_*.jsonl（在 %s）" % a.dir)
      return 1
    path = cand[-1]
  if not os.path.exists(path):
    print("不存在", path)
    return 1

  try:
    rows = load(path)
  except json.JSONDecodeError as exc:
    print('记录格式错误，停止分析以免跨坏行配对:', exc)
    return 1
  if len(rows) < 10:
    print("帧太少", len(rows))
    return 1

  print("文件:", path, " 帧数:", len(rows))

  # ---------- A 基本量 ----------
  sec("A 基本量")
  ts = [r["t"] for r in rows]
  dur = ts[-1] - ts[0]
  vs = [r['v'] for r in rows if finite(r.get('v'))]
  n_lat = sum(r['lat'] is True for r in rows)
  if dur <= 0 or any(b <= a for a, b in zip(ts, ts[1:])):
    print('快照时间未严格递增，停止分析')
    return 1
  print("时长 %.1fs   采样 %.1f Hz" % (dur, (len(rows) - 1) / dur))
  if vs:
    print("车速 min=%.2f max=%.2f mean=%.2f m/s (%.1f km/h max)" % (
      min(vs), max(vs), sum(vs) / len(vs), max(vs) * 3.6))
  print('latActive 快照原值 真 / 假 / 未知', n_lat, sum(r['lat'] is False for r in rows),
        sum(type(r['lat']) is not bool for r in rows))

  sec('B 横向发布与 EPS 车报（独立快照，不判定执行）')
  for key in ('requested', 'available', 'active'):
    flags = [(r.get('lateral') or {}).get(key) for r in rows]
    print(key, '真 / 假 / 未知', sum(x is True for x in flags), sum(x is False for x in flags),
          sum(type(x) is not bool for x in flags))
  groups, codes = request_feedback(rows)
  print('请求位高的快照分组（非 ECU 应答）', sum(groups.values()), dict(groups))
  if codes:
    print('非双高状态 / ADAS / PA 原码', dict(codes))
  cand = [r for r in rows if comparable(r)]
  print('可比快照', len(cand), '（请求、可用、激活均真，角度有效且已标定，源时差 ≤20 ms）')
  errs = [abs(target(r) - r['lateral']['angle_deg']) for r in cand]
  if errs:
    print("帧 %d  |cmd-b1a|  mean=%6.2f  p50=%6.2f  p90=%6.2f  p99=%6.2f  max=%6.2f 度" % (
      len(errs), sum(errs) / len(errs), pct(errs, .5), pct(errs, .9), pct(errs, .99), max(errs)))
    near = sum(1 for e in errs if e < 3.0)
    print("角差 <3 度的占比 %.1f%%   <10 度 %.1f%%" % (
      100.0 * near / len(errs),
      100.0 * sum(1 for e in errs if e < 10.0) / len(errs)))
  else:
    print('无可比角差；旧版缓存字段或证据不足不作推断')

  cmds = [x for r in rows if (x := target(r)) is not None]
  if cmds:
    print("cmd     min=%8.2f max=%8.2f span=%7.2f 度" % (min(cmds), max(cmds), max(cmds) - min(cmds)))

  sec('C 相邻快照变化（非连续总线采样）')
  dsa, dcmd = [], command_steps(rows)
  prev = None
  for r in rows:
    if prev is not None and 0 < r['t'] - prev['t'] < 0.05 and finite(r['sa']) and finite(prev['sa']):
      dsa.append(abs(r["sa"] - prev["sa"]))
    prev = r
  if dsa:
    print("|Δsa|  (车报角相邻快照变化) mean=%5.3f p90=%5.3f p99=%5.3f max=%5.3f 度/帧" % (
      sum(dsa) / len(dsa), pct(dsa, .9), pct(dsa, .99), max(dsa)))
  if dcmd:
    print("|Δcmd| (相邻有效请求角变化)   mean=%5.3f p90=%5.3f p99=%5.3f max=%5.3f 度/帧" % (
      sum(dcmd) / len(dcmd), pct(dcmd, .9), pct(dcmd, .99), max(dcmd)))

  # 过零率（方向盘角度方向翻转）
  zero = 0
  prev_s = None
  for r in rows:
    s = r["sa"]
    if finite(prev_s) and finite(s) and prev_s * s < 0 and abs(s) > 1.0:
      zero += 1
    prev_s = s
  print('车报角过零次数', zero)

  # latActive 翻转
  flips = 0
  prev_l = None
  for r in rows:
    if prev_l is not None and r['lat'] is not None and r['lat'] != prev_l:
      flips += 1
    prev_l = r["lat"]
  print('上层 latActive 快照翻转次数', flips, '（不是 EPS 激活次数）')

  sec('D 车道线概率')
  # Recorder.lo contains several y positions of ONE line, not left and right lines.
  for side, index in [('左', 1), ('右', 2)]:
    values = [r['lp'][index] for r in rows if len(r.get('lp') or []) > index and finite(r['lp'][index])]
    if values:
      print(side + '线概率 mean=%.3f min=%.3f' % (statistics.mean(values), min(values)))

  sec('E 纵向链路（状态列为快照原值，未据此推断配置或权限）')
  for key in ('cav', 'cen', 'en', 'lon', 'a_cmd_can_requested'):
    print(key, '真 / 假 / 未知', sum(r.get(key) is True for r in rows), sum(r.get(key) is False for r in rows),
          sum(type(r.get(key)) is not bool for r in rows))
  acs = [r['acm'] for r in rows if r.get('a_cmd_can_requested') is True and finite(r.get('acm'))]
  if acs:
    print('纵向请求快照 %d，范围 [%.3f, %.3f] m/s²' % (len(acs), min(acs), max(acs)))
  print('按键 0x15B 首字节取值集合:', sorted({r['key'][0] for r in rows if r.get('key')})[:8])

  sec('F 角差最大的 20 个可比快照')
  cand.sort(key=lambda r: -abs(target(r) - r['lateral']['angle_deg']))
  print('t(s)  目标(°)  车报(°)  差(°)  ADAS/PA 原码  0x08E')
  for r in cand[:20]:
    obs = r['lateral']
    cmd, angle = target(r), obs['angle_deg']
    print('%.3f  %.2f  %.2f  %+.2f  %s/%s  %s' % (r['t'], cmd, angle, cmd - angle,
          obs.get('adas_abort'), obs.get('pa_abort'), r.get('e8e') or '?'))

  sec('G 证据边界')
  print('上层激活、角度请求、EPS 可用、EPS 激活与车辆响应分开核对。')
  print('角差不是瞬时转动量；缺记录不等于退出。请按原始时标核对连续逐批记录。')
  return 0


if __name__ == "__main__":
  sys.exit(main())
