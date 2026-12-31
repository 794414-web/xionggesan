#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""can_inventory_live.py —— 订阅 OP 已发布的 cereal can 流，统计观测到的地址。

为什么要这个：`probe_bus_inventory.py` 直接开 panda，OP 运行时必 `LIBUSB_ERROR_BUSY`，
只能停掉 OP 再跑；而停掉 OP 之后 harness 的"常闭直通"继电器闭合，拓扑与行车时不一致，
于是两条总线看到的是同一份流量、只是采样点不同 ⇒ 会误判成"bus0 上有第二发送者"。
2026-12-01 实测就是这么误判过一次，所以必须只在 OP 运行时用本工具读。

按 pandad 标记区分 RX、RETURNED 和 REJECTED。回显可能来自转发，不能证明
控制器是唯一来源或 ECU 已采纳。SubMaster 会合并消息，统计是采样值。

在当前服务工作目录运行：
  .venv/bin/python tools/can_inventory_live.py --secs 6 --bus 0 --id 08E
"""
import argparse
import collections
import sys
import time
from pathlib import Path


def classify_src(src):
  """pandad/panda.h 的偏移量。拒绝标记也包含 0x80，必须先区分。"""
  if src >= 0xC0:
    return src - 0xC0, 'REJECTED'
  if src >= 0x80:
    return src - 0x80, 'RETURNED'
  return src, 'RX'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--secs", type=float, default=6.0)
  ap.add_argument("--bus", type=int, default=-1)
  ap.add_argument("--id", default="", help="只看某个十六进制地址，如 08E")
  ap.add_argument("--top", type=int, default=200)
  a = ap.parse_args()

  only_id = int(a.id, 16) if a.id else None

  sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
  from cereal import messaging
  sm = messaging.SubMaster(["can"])
  sm.update(0)

  cnt = collections.Counter()  # (bus, kind, addr) -> n
  b0s = collections.defaultdict(collections.Counter)
  invalid = 0

  t0 = time.monotonic()
  while time.monotonic() - t0 < a.secs:
    sm.update(50)
    if not sm.updated['can']:
      continue
    if not sm.valid['can']:
      invalid += 1
      continue
    for c in sm["can"]:
      addr = int(c.address)
      if only_id is not None and addr != only_id:
        continue
      bus, kind = classify_src(int(c.src))
      if a.bus >= 0 and bus != a.bus:
        continue
      k = (bus, kind, addr)
      cnt[k] += 1
      d = bytes(c.dat)
      if d:
        b0s[k][d[0]] += 1

  print(f"仅统计新鲜有效批次，跳过无效批次 {invalid}；采样回显不等于 ECU 采纳。")
  if not cnt:
    print("!! 未采到符合筛选条件的有效帧。")
    return 1

  for bus in sorted(set(k[0] for k in cnt)):
    print("")
    print("=" * 104)
    totals = collections.Counter()
    for (b, kind, _), n in cnt.items():
      if b == bus:
        totals[kind] += n
    print(f"bus{bus}  RX={totals['RX']}  RETURNED={totals['RETURNED']}  REJECTED={totals['REJECTED']}")
    print("-" * 104)
    print("%-8s %-10s %-7s %-9s %s" % ("addr", "kind", "frames", "rate", "b0 分布"))
    print("-" * 104)
    for k in sorted([k for k in cnt if k[0] == bus], key=lambda x: (x[1] != 'REJECTED', -cnt[x]))[:a.top]:
      _, kind, addr_ = k
      dist = " ".join("%02X:%d" % (b, n) for b, n in b0s[k].most_common(6))
      print("0x%03X    %-10s %-7d %6.1fHz  %s"
            % (addr_, kind, cnt[k], cnt[k] / a.secs, dist))

  print("")
  print("=" * 104)
  for bus, kind, addr in sorted(cnt):
    if kind == 'RX' and cnt[bus, 'RETURNED', addr]:
      print(f"  bus{bus} 0x{addr:03X} 同时采到 RX 和 RETURNED；需核对转发和 sendcan。")
  return 0


if __name__ == "__main__":
  sys.exit(main())
