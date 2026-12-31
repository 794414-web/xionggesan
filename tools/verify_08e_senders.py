#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""观测 pandad 的 RX、RETURNED、REJECTED，按地址和总线分别报告。

从服务工作目录运行 .venv/bin/python tools/verify_08e_senders.py --addr 08E,0B2 --secs 6
或使用 --watch --win 2 按窗口显示。SubMaster 会合并批次，不能据此判定唯一发送者。
"""
import argparse
import collections
import statistics
import sys
import time
from pathlib import Path

if __package__:
  from .can_inventory_live import classify_src
else:
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  from can_inventory_live import classify_src

ADDR_NAME = {
  0x08E: "ADCS_Fr02_08E 横纵控车命令",
  0x0B2: "EPS_Fr02_0B2  ADAS_Avail/Active 回执",
  0x0B1: "EPS_Fr01_0B1  实际方向盘角/扭杆",
  0x193: "ADCS_Fr08_193 仪表显示",
  0x136: "ADCS_Fr12_136 报警语音",
}


def dec_08e(d):
  """原版 neta_s_canfd.dbc BO_ 142。只解码请求，不推断 ECU 是否执行。"""
  if len(d) != 16:
    raise ValueError('0x08E DLC: expected 16 bytes')
  b = d
  ang_raw = ((b[3] & 0x3F) << 8) | b[4]
  acc_raw = (b[13] << 3) | (b[14] >> 5)
  return {
    "LAT_REQ": b[0] & 0x01,
    "LAT_TYPE": (b[1] >> 3) & 0x0F,
    "LONG_TYPE": b[12] & 7,
    "LONG_REQ": (b[14] >> 4) & 1,
    "ANGLE": ang_raw * 0.1 - 720.0,
    "ACCEL": acc_raw * 0.0106875 - 10.9333125,
    "ENC": acc_raw,
  }


def hexs(d):
  return "".join("%02X" % x for x in d)


def open_submaster():
  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from cereal import messaging
  sm = messaging.SubMaster(["can"])
  sm.update(0)
  return sm


def collect(sm, addrs, secs):
  """以消息的单调时间统计已观测批次；不是总线硬件时间戳。"""
  cnt = collections.Counter()
  samples = collections.defaultdict(list)
  stamps = collections.defaultdict(list)
  t0 = time.monotonic()
  while time.monotonic() - t0 < secs:
    sm.update(50)
    if not sm.updated['can'] or not sm.valid['can']:
      continue
    for c in sm["can"]:
      addr = int(c.address)
      if addr not in addrs:
        continue
      src = int(c.src)
      bus, kind = classify_src(src)
      data = bytes(c.dat)
      sig = '_'.join(f'{data[i]:02X}' if i < len(data) else '--' for i in (0, 1, 5))
      sig += f'/{len(data)}'
      k = (bus, addr, kind, sig)
      cnt[k] += 1
      stamps[k].append(sm.logMonoTime['can'] * 1e-9)
      if len(samples[k]) < 3:
        samples[k].append((src, data))
  return cnt, samples, stamps


def watch(sm, addrs, win):
  print("watch mode: 每 %.0fs 刷一行。Ctrl-C 结束。" % win)
  try:
    while True:
      cnt, _, _ = collect(sm, addrs, win)
      ts = time.strftime("%H:%M:%S")
      if not cnt:
        print(ts, "未采到有效目标帧")
      totals = collections.Counter()
      for (bus, addr, kind, _), n in cnt.items():
        totals[bus, addr, kind] += n
      for bus, addr in sorted({k[:2] for k in cnt}):
        print(ts, f'bus{bus} 0x{addr:03X}', ' '.join(
          f'{kind}={totals[bus, addr, kind]}' for kind in ('RX', 'RETURNED', 'REJECTED')))
      sys.stdout.flush()
  except KeyboardInterrupt:
    print("stopped")


def snapshot(sm, addrs, secs):
  cnt, samples, stamps = collect(sm, addrs, secs)
  if not cnt:
    print("!! %.1fs 内没有收到任何目标地址（检查 OP 是否在跑 / 地址是否写错）" % secs)
    return 1

  print("")
  print("=" * 112)
  print("%-5s %-7s %-10s %-16s %-8s %-9s %s" %
        ("bus", "addr", "kind", "sig(b0_b1_b5)/B", "frames", "rate", "count"))
  print("-" * 112)
  for k in sorted(cnt, key=lambda x: (x[0], x[1], x[2], -cnt[x])):
    bus, addr, who, sig = k
    print("%-5d 0x%03X   %-10s %-16s %-8d %7.1fHz %6d" %
          (bus, addr, who, sig, cnt[k], cnt[k] / secs, cnt[k]))

  print("")
  for addr in sorted(addrs):
    for bus in sorted(set(k[0] for k in cnt if k[1] == addr)):
      groups = [k for k in cnt if k[1] == addr and k[0] == bus]

      print("-" * 112)
      print("总线 bus%d / 0x%03X   %s" % (bus, addr, ADDR_NAME.get(addr, "")))
      for k in sorted(groups, key=lambda x: -cnt[x]):
        ts = stamps[k]
        gaps = [(ts[i + 1] - ts[i]) * 1000.0 for i in range(len(ts) - 1)]
        jit = ("gap p50=%.1fms max=%.1fms" %
               (statistics.median(gaps), max(gaps))) if len(gaps) > 2 else "样本不足"
        print("  [%s] sig=%s  n=%-6d %6.1fHz  %s" %
              (k[2], k[3], cnt[k], cnt[k] / secs, jit))
        sample = samples[k][0][1]
        if addr in (0x08E, 0x0B2) and len(sample) != (16 if addr == 0x08E else 8):
          print(f"          DLC 异常：{len(sample)} 字节，不解码")
        elif addr == 0x08E:
          d = dec_08e(sample)
          print("          首帧: LAT_REQ={LAT_REQ} LAT_TYPE={LAT_TYPE} LONG_TYPE={LONG_TYPE} "
                "LONG_REQ={LONG_REQ} ANGLE={ANGLE:.2f}° ACCEL={ACCEL:+.3f} (enc={ENC})".format(**d))
        elif addr == 0x0B2 and k[2] == 'RX':
          print(f"          首帧: EPS_AVAILABLE={sample[0] & 1} EPS_ACTIVE={(sample[0] >> 1) & 1}")
        for src_, data_ in samples[k][:3]:
          print("          src=%-3d %s" % (src_, hexs(data_)))

  print("=" * 112)
  print("只统计新鲜有效批次。REJECTED 是拒绝，RETURNED 可能含转发；请对照 sendcan 和 ECU 反馈。")
  return 0


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--secs", type=float, default=6.0)
  ap.add_argument("--addr", default="08E", help="逗号分隔十六进制地址")
  ap.add_argument("--watch", action="store_true")
  ap.add_argument("--win", type=float, default=2.0, help="watch 模式每次统计窗口")
  a = ap.parse_args()

  addrs = set(int(t.strip(), 16) for t in a.addr.split(",") if t.strip())
  sm = open_submaster()
  if a.watch:
    watch(sm, addrs, a.win)
    return 0
  print("[1] listen %.1fs  (读 cereal can 流，OP 保持运行)" % a.secs)
  return snapshot(sm, addrs, a.secs)


if __name__ == "__main__":
  sys.exit(main())
