#!/usr/bin/env python3
"""幂等注册 dxs 常驻进程，并补齐 dxs.py 的 __main__ 守卫。

改动内容：
  1. system/manager/process_config.py 里插入
     PythonProcess("dxs", "selfdrive.carrot.dxs", always_run)
  2. selfdrive/carrot/dxs.py 末尾确保存在
     if __name__ == "__main__":\n  main()

两处都已存在时不做任何改动（可反复执行）。每次真正改动前先备份，备份名带时间戳。

用法：
  python3 tools/patch_register_dxs.py --check          # 只检查，不改
  python3 tools/patch_register_dxs.py                  # 默认 root = 本脚本上两级目录
  python3 tools/patch_register_dxs.py --root /home/sxq/zuixin
  python3 tools/patch_register_dxs.py --restore        # 还原最近一次备份
"""

import argparse
import os
import re
import shutil
import sys
import time

PROC_REL = os.path.join('system', 'manager', 'process_config.py')
DXS_REL = os.path.join('selfdrive', 'carrot', 'dxs.py')

ENTRY_NAME = 'dxs'
ENTRY_LINE = '  PythonProcess("dxs", "selfdrive.carrot.dxs", always_run),'

# 插入锚点，按优先级排列：在锚点行之后插入，缩进与锚点一致
ANCHORS = [
  'PythonProcess("us", "selfdrive.carrot.us", always_run)',
  'PythonProcess("carrot_man", "selfdrive.carrot.carrot_man", always_run)',
  'PythonProcess("lane", "selfdrive.carrot.lane", only_onroad)',
]

MAIN_GUARD_RE = re.compile(r'if\s+__name__\s*==\s*[\'"]__main__[\'"]\s*:')
PROCS_END_RE = re.compile(r'^managed_processes\s*=', re.M)


def read_text(path):
  with open(path, 'r', encoding='utf-8') as f:
    return f.read()


def write_text(path, text):
  with open(path, 'w', encoding='utf-8', newline='') as f:
    f.write(text)


def backup(path):
  ts = time.strftime('%Y%m%d_%H%M%S')
  dst = f'{path}.bak_dxs_{ts}'
  shutil.copy2(path, dst)
  return dst


def restore_latest(path):
  d = os.path.dirname(path)
  base = os.path.basename(path)
  cands = [f for f in os.listdir(d) if f.startswith(base + '.bak_dxs_')]
  if not cands:
    print(f'[FAIL] 没有找到备份：{path}.bak_dxs_*')
    return False
  cands.sort()
  src = os.path.join(d, cands[-1])
  shutil.copy2(src, path)
  print(f'[OK] 已还原 {path} <- {src}')
  return True


def dxs_registered(text):
  # 未注释掉的 dxs 注册行才算
  for line in text.splitlines():
    s = line.strip()
    if s.startswith('#'):
      continue
    if re.search(r'PythonProcess\(\s*[\'"]dxs[\'"]', s):
      return True
  return False


def patch_process_config(path, check):
  text = read_text(path)
  if dxs_registered(text):
    print(f'[SKIP] 已注册 dxs：{path}')
    return 0

  lines = text.splitlines(keepends=True)
  insert_at = None
  for anchor in ANCHORS:
    for i, line in enumerate(lines):
      s = line.strip()
      if s.startswith('#'):
        continue
      if anchor in line:
        insert_at = i + 1
        break
    if insert_at is not None:
      break

  if insert_at is None:
    m = PROCS_END_RE.search(text)
    if m is None:
      print(f'[FAIL] 无法定位插入点（既没有 carrot 锚点，也找不到 managed_processes）：{path}')
      return 2
    # 在 managed_processes 之前，找最近的 "]" 行
    idx = text.rfind('\n]', 0, m.start())
    if idx < 0:
      print(f'[FAIL] procs 列表结束符定位失败：{path}')
      return 2
    lines = text.splitlines(keepends=True)
    # 换算字符位置到行号
    line_no = text.count('\n', 0, idx + 1)
    insert_at = line_no

  if insert_at is None:
    print(f'[FAIL] 插入点为空：{path}')
    return 2

  if check:
    print(f'[TODO] 需要插入第 {insert_at + 1} 行：{ENTRY_LINE.strip()}')
    return 1

  bak = backup(path)
  lines.insert(insert_at, ENTRY_LINE + '\n')
  write_text(path, ''.join(lines))
  print(f'[OK] 已插入 dxs 注册（第 {insert_at + 1} 行），备份：{bak}')
  return 0


def ensure_main_guard(path, check):
  text = read_text(path)
  if MAIN_GUARD_RE.search(text):
    print(f'[SKIP] 已有 __main__ 守卫：{path}')
    return 0
  if check:
    print(f'[TODO] 需要在 {path} 末尾追加 __main__ 守卫')
    return 1
  bak = backup(path)
  tail = '' if text.endswith('\n') else '\n'
  write_text(path, text + tail + '\n\nif __name__ == "__main__":\n  main()\n')
  print(f'[OK] 已追加 __main__ 守卫，备份：{bak}')
  return 0


def syntax_check(path):
  try:
    with open(path, 'r', encoding='utf-8') as f:
      compile(f.read(), path, 'exec')
  except SyntaxError as e:
    print(f'[FAIL] 语法检查失败 {path}:{e.lineno} {e.msg}')
    return False
  return True


def main():
  ap = argparse.ArgumentParser(description='幂等注册 dxs 常驻进程')
  default_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
  ap.add_argument('--root', default=default_root, help='openpilot 运行树根目录')
  ap.add_argument('--check', action='store_true', help='只检查，不修改')
  ap.add_argument('--restore', action='store_true', help='还原最近一次备份')
  args = ap.parse_args()

  proc = os.path.join(args.root, PROC_REL)
  dxs = os.path.join(args.root, DXS_REL)

  if not os.path.isfile(proc):
    print(f'[FAIL] 找不到 {proc}')
    return 2
  if not os.path.isfile(dxs):
    print(f'[FAIL] 找不到 {dxs}')
    return 2

  print(f'root = {args.root}')
  print(f'proc = {proc}')
  print(f'dxsp = {dxs}')

  if args.restore:
    ok = restore_latest(proc) and restore_latest(dxs)
    return 0 if ok else 2

  rc = 0
  rc |= patch_process_config(proc, args.check)
  rc |= ensure_main_guard(dxs, args.check)

  if not args.check:
    if not syntax_check(proc):
      print('[FAIL] process_config.py 语法错误，请用 --restore 回滚')
      return 2
    if not syntax_check(dxs):
      print('[FAIL] dxs.py 语法错误，请用 --restore 回滚')
      return 2
    print('[OK] 语法检查通过')
  print('done, rc =', rc)
  return 0


if __name__ == '__main__':
  sys.exit(main())
