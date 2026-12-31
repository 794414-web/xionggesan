#!/usr/bin/env python3
"""
patch_logger_e08.py —— 修正 q8b_drive_logger.py 的 0x08E 解析与统计口径

两个 bug:
  1. e08lat 取 (b1>>2)&1 —— 错位。DBC ADCS2_ADAS_EPSAngleReqSt 在 b0.bit0。
  2. e08tx 取窗口内"第一个" src>=128 的 0x08E —— 若同一窗口里混入了 panda
     转发的原车帧(b0=6)与我们主动发的帧(b0=7)，会随机抓到原车帧，导致
     latActive=True 却看到 reqSt=0 的假象。

改为:
  - 遍历窗口内**所有** src>=128 的 0x08E，统计 b0 分布
  - e08tx 取 b0 bit0 最大的那一帧（优先带请求位）
  - 新增 e08ntx(窗口内 TX 0x08E 帧数)、e08b0cnt(b0 分布)、e08req_any(是否出现过请求位)
  - e08lat 改为 e08tx[0] & 1

用法:
  python3 patch_logger_e08.py --check
  python3 patch_logger_e08.py            # 应用(自动备份 .bak_e08_<ts>)
  python3 patch_logger_e08.py --restore  # 回滚到最近一次备份
"""
import argparse
import glob
import os
import shutil
import sys
import time

TARGET = "/home/sxq/q8b_deploy_20261127_2325/probe/q8b_drive_logger.py"

OLD_LOOP = """    e08tx = None
    e08src = -1
    e08rx = None
    b02 = None
    b15b = None
    for c in sm['can']:
      a = c.address
      if a == 0x08E:
        if 128 <= c.src < 192:
          e08tx = bytes(c.dat)
          e08src = int(c.src)
        elif c.src < 128 and e08rx is None:
          e08rx = bytes(c.dat)
"""

NEW_LOOP = """    e08tx = None
    e08src = -1
    e08rx = None
    b02 = None
    b15b = None
    e08_tx_cnt = 0
    e08_b0_cnt = {}
    for c in sm['can']:
      a = c.address
      if a == 0x08E:
        if 128 <= c.src < 192:
          _d = bytes(c.dat)
          e08_tx_cnt += 1
          e08_b0_cnt[_d[0]] = e08_b0_cnt.get(_d[0], 0) + 1
          if e08tx is None or (_d[0] & 1) > (e08tx[0] & 1):
            e08tx = _d
            e08src = int(c.src)
        elif c.src < 128 and e08rx is None:
          e08rx = bytes(c.dat)
"""

OLD_FIELDS = """        'e08b0': e08tx[0],
        'e08b1': e08tx[1],
        'e08lat': (e08tx[1] >> 2) & 1,
        'e08type': (e08tx[1] >> 3) & 0x0F,
      })
"""

NEW_FIELDS = """        'e08b0': e08tx[0],
        'e08b1': e08tx[1],
        'e08lat': e08tx[0] & 1,
        'e08type': (e08tx[1] >> 3) & 0x0F,
        'e08ntx': e08_tx_cnt,
        'e08b0cnt': {str(k): v for k, v in sorted(e08_b0_cnt.items())},
        'e08req_any': 1 if any((k & 1) for k in e08_b0_cnt) else 0,
      })
"""


def read(p):
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def write(p, s):
    with open(p, "w", encoding="utf-8") as f:
        f.write(s)


def find_backup():
    baks = sorted(glob.glob(TARGET + ".bak_e08_*"))
    return baks[-1] if baks else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--file", default=TARGET)
    args = ap.parse_args()

    target = args.file
    if not os.path.exists(target):
        print(f"[错误] 找不到 {target}")
        return 2

    if args.restore:
        bak = find_backup()
        if not bak:
            print("[错误] 没有 .bak_e08_* 备份可回滚")
            return 2
        shutil.copy2(bak, target)
        print(f"[OK] 已回滚: {target} <- {bak}")
        return 0

    src = read(target)
    has_loop = OLD_LOOP in src
    has_fields = OLD_FIELDS in src
    already = "e08ntx" in src and "'e08lat': e08tx[0] & 1" in src

    print(f"目标: {target}")
    print(f"  旧 e08 循环块存在      : {has_loop}")
    print(f"  旧 e08 字段块存在      : {has_fields}")
    print(f"  已是新版本(e08ntx存在) : {already}")

    if args.check:
        return 0 if (has_loop and has_fields) else 1

    if already:
        print("[跳过] 已是修正后的版本，无需改动。")
        return 0
    if not has_loop or not has_fields:
        print("[错误] 待替换段落未精确命中，未改动。请人工核对 175-235 行。")
        return 3

    bak = target + ".bak_e08_" + time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(target, bak)
    print(f"[备份] {bak}")

    src = src.replace(OLD_LOOP, NEW_LOOP, 1).replace(OLD_FIELDS, NEW_FIELDS, 1)
    write(target, src)
    print(f"[OK] 已写入 {target}")

    # 语法校验
    import py_compile
    try:
        py_compile.compile(target, doraise=True)
        print("[OK] 语法校验通过")
    except Exception as e:
        shutil.copy2(bak, target)
        print(f"[失败] 语法错误，已回滚: {e}")
        return 4
    print("[下一步] sudo systemctl restart q8b-drive-logger.service")
    return 0


if __name__ == "__main__":
    sys.exit(main())
