#!/usr/bin/env python3
"""
patch_dxs_lcc_fields.py -- 给 8894 仪表板补 3 个控车验证必需字段

背景：dxs.py 的 carState 序列化是手写挑字段，漏了 cruiseState 里的
lccButton / epsActive / gearPos。这三项是 S1（下按一次进 ACC+LCC）和
S2（EPS 是否接管转向）的关键判据，页面上看不到就只能盯终端。

本脚本做 3 处插入，全部按「整行唯一匹配」定位，幂等：
  1. 后端序列化：'cruiseAvailable' 行后插入 lccButton / epsActive / gearPos
  2. 前端卡片：latEnabled 卡片后插入 lccButton / epsActive 两个卡片
  3. 前端赋值：setText('latEnabled') 行后插入两行 setText
另附 mock 分支补 3 个默认值，让 --mock 模式不读到 undefined。

用法（车上）：
  cd /home/sxq/zuixin && .venv/bin/python tools/patch_dxs_lcc_fields.py --check
  .venv/bin/python tools/patch_dxs_lcc_fields.py
  .venv/bin/python tools/patch_dxs_lcc_fields.py --restore

退出码：0 成功/已打过；1 锚点不命中；2 校验失败已自动回滚
"""
from __future__ import annotations

import argparse
import glob
import os
import py_compile
import shutil
import sys
import time

TARGET = "selfdrive/carrot/dxs.py"

# (锚点整行, 插入内容)
PATCHES = [
    (
        "    'cruiseAvailable': _boolean(cruise.available) if cruise else False,  # 巡航是否可用",
        [
            "    'lccButton': _boolean(cruise.lccButton) if cruise else False,   # 原厂 LCC 按钮状态（carstate ACC 状态机输出）",
            "    'epsActive': _boolean(cruise.epsActive) if cruise else False,   # EPS 是否已被接管转向",
            "    'gearPos': _num(cruise.gearPos) if cruise else 0.0,             # 拨杆位置原始值（5 = 下按）",
        ],
    ),
    (
        '      <div class="card"><div class="label">latEnabled</div><div class="value" id="latEnabled">--</div></div>',
        [
            '      <div class="card"><div class="label">lccButton</div><div class="value" id="lccButton">--</div></div>',
            '      <div class="card"><div class="label">epsActive</div><div class="value" id="epsActive">--</div></div>',
        ],
    ),
    (
        "  setText('latEnabled', cs.latEnabled ? 'YES' : 'NO');",
        [
            "  setText('lccButton', cs.lccButton ? 'YES' : 'NO');",
            "  setText('epsActive', cs.epsActive ? 'YES' : 'NO');",
        ],
    ),
    (
        "          'cruiseEnabled': True, 'cruiseSpeed': 20.0, 'cruiseAvailable': True,",
        [
            "          'lccButton': True, 'epsActive': True, 'gearPos': 5,",
        ],
    ),
]


def find_latest_backup():
    cands = sorted(glob.glob(TARGET + ".bak_lccfields_*"))
    return cands[-1] if cands else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查锚点，不写文件")
    ap.add_argument("--restore", action="store_true", help="还原到最近一次备份")
    args = ap.parse_args()

    if not os.path.exists(TARGET):
        print("[FAIL] 找不到 %s（请先 cd 到 /home/sxq/zuixin）" % TARGET)
        return 1

    if args.restore:
        bak = find_latest_backup()
        if not bak:
            print("[FAIL] 没有找到备份 %s.bak_lccfields_*" % TARGET)
            return 1
        shutil.copy2(bak, TARGET)
        print("[OK] 已还原 %s <- %s" % (TARGET, bak))
        return 0

    with open(TARGET, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # 幂等检查：第二个锚点的插入内容出现即视为已打过
    already = any("id=\"lccButton\"" in ln for ln in lines)
    if already:
        print("[SKIP] %s 里已经有 lccButton 卡片，补丁已应用" % TARGET)
        return 0

    # 锚点校验
    problems = []
    for anchor, _ in PATCHES:
        cnt = sum(1 for ln in lines if ln.rstrip("\n") == anchor)
        if cnt != 1:
            problems.append("锚点命中 %d 次（应为 1）：%s" % (cnt, anchor.strip()[:70]))
    if problems:
        print("[FAIL] 锚点不匹配，未做任何改动：")
        for p in problems:
            print("   " + p)
        return 1

    if args.check:
        print("[OK] 4 个锚点各命中 1 次，可以应用")
        return 0

    # 备份
    bak = TARGET + ".bak_lccfields_" + time.strftime("%Y%m%d_%H%M%S")
    shutil.copy2(TARGET, bak)
    print("[OK] 备份 -> %s" % bak)

    # 逐行重建
    by_anchor = {a: ins for a, ins in PATCHES}
    out = []
    for ln in lines:
        out.append(ln)
        key = ln.rstrip("\n")
        if key in by_anchor:
            for ins in by_anchor[key]:
                out.append(ins + "\n")

    with open(TARGET, "w", encoding="utf-8", newline="") as f:
        f.writelines(out)

    # 语法校验，失败自动回滚
    try:
        py_compile.compile(TARGET, doraise=True)
        print("[OK] py_compile 通过")
    except py_compile.PyCompileError as e:
        shutil.copy2(bak, TARGET)
        print("[FAIL] 语法校验失败，已自动回滚：%s" % e)
        return 2

    print("[OK] 已写入 4 处（后端 3 字段 + 前端 2 卡片 + 2 赋值 + mock 3 值）")
    print("     下一步：只重启 dxs 进程，不要重启整个 openpilot")
    print("     PID=$(pgrep -f 'selfdrive.carrot.dxs' | head -1) && sudo kill $PID")
    return 0


if __name__ == "__main__":
    sys.exit(main())
