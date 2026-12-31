#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""patch_carrot_xs_debug.py —— 给 carrot_functions.update 尾部插一段 xState 调试打印

用途：查清 xState 到底被哪一条分支推到 5(e2eStopped)。
文件里含 cp949 乱码注释，必须用字节模式读写，不能按 utf-8 解码。

用法：
  python3 tools/patch_carrot_xs_debug.py --check
  python3 tools/patch_carrot_xs_debug.py           # 插入
  python3 tools/patch_carrot_xs_debug.py --revert  # 移除
"""
import argparse
import os
import shutil
import sys
import time

TARGET = "selfdrive/carrot/carrot_functions.py"

MARK_BEGIN = b"    # >>> CARROT_XS_DEBUG_BEGIN"
MARK_END = b"    # <<< CARROT_XS_DEBUG_END"
ANCHOR = b"    self.v_cruise = v_cruise"
STOP_ANCHOR = b"    self.stop_dist = stop_dist"

BLOCK_LINES = [
  b"    # >>> CARROT_XS_DEBUG_BEGIN",
  b"    if not hasattr(self, '_dbg_last'):",
  b"      self._dbg_last = None",
  b"    _dbg_now = (self.xState, self.trafficState)",
  b"    if _dbg_now != self._dbg_last:",
  b"      print('CARROT_XS %s->%s trf=%s soft=%s ustop=%.1f vK=%.1f cnt=%.1f stopcnt=%d act=%.1f' % (",
  b"        self._dbg_last, _dbg_now, self.trafficState, self.soft_hold_active,",
  b"        self.user_stop_distance, v_ego * CV.MS_TO_KPH, self.stopping_count,",
  b"        self.stopSignCount, self.actual_stop_distance), flush=True)",
  b"      self._dbg_last = _dbg_now",
  b"    # <<< CARROT_XS_DEBUG_END",
]


def build_block(nl):
  return nl.join(BLOCK_LINES) + nl


def read_b(path):
  with open(path, "rb") as f:
    return f.read()


def write_b(path, data):
  with open(path, "wb") as f:
    f.write(data)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--check", action="store_true")
  ap.add_argument("--revert", action="store_true")
  args = ap.parse_args()

  if not os.path.isfile(TARGET):
    print("ERROR: 找不到 %s" % os.path.abspath(TARGET))
    return 2

  data = read_b(TARGET)
  nl = b"\r\n" if b"\r\n" in data else b"\n"
  has = MARK_BEGIN in data
  anchor_full = ANCHOR + nl + STOP_ANCHOR + nl
  n_anchor = data.count(anchor_full)
  print("文件      : %s" % os.path.abspath(TARGET))
  print("已插入    : %s" % ("是" if has else "否"))
  print("锚点命中  : %d" % n_anchor)

  if args.revert:
    if not has:
      print("无需回滚")
      return 0
    if args.check:
      print("CHECK: 可回滚")
      return 0
    i = data.index(MARK_BEGIN)
    j = data.index(MARK_END) + len(MARK_END)
    if data[j:j + 2] == b"\r\n":
      j += 2
    elif data[j:j + 1] == b"\n":
      j += 1
    bak = TARGET + ".bak_xsdbg_" + time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(TARGET, bak)
    write_b(TARGET, data[:i] + data[j:])
    print("已移除调试打印，备份 %s" % bak)
    return 0

  if has:
    print("幂等：已插入")
    return 0
  if n_anchor != 1:
    print("ERROR: 锚点命中 %d 处（应为 1），中止" % n_anchor)
    return 2
  if args.check:
    print("CHECK: 可以插入")
    return 0

  bak = TARGET + ".bak_xsdbg_" + time.strftime("%Y%m%d_%H%M%S")
  shutil.copy2(TARGET, bak)
  write_b(TARGET, data.replace(anchor_full, build_block(nl) + anchor_full))
  print("已插入调试打印，备份 %s" % bak)
  print("还原: cp -f %s %s" % (bak, TARGET))
  return 0


if __name__ == "__main__":
  sys.exit(main())
