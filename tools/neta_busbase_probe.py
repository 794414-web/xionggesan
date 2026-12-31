#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""neta_busbase_probe.py -- 查「本车到底按哪套总线基准在跑」（只读，不发帧）

为什么单独做一个探针
--------------------
原版 CanBus 用 `/data/data/redpanda.txt` 的内容判 c3l：
  c3l -> offset 4（pt/a/cam = 4/5/6）
  其他/读不到 -> offset 0（0/1/2）
而读文件用的 `read_dbc_file` 里 `os.utime()` 需要「文件属主或 root」，
属主不是跑 openpilot 的用户就抛 PermissionError 返回 None -> 悄悄按 0/1/2 跑。
于是出现「文件写着 c3l，实际按非 c3l 跑，车能动」这种靠异常在维持的状态：
任何人把属主改对（或换成 root 跑），总线立刻变 4/5/6，而 safety_neta.h 的表是 0/2,
帧全被白名单拒掉，车当场不动。

本探针把这条链的每一环单独打印出来：属主 / utime 能不能用 / redpanda 内容 /
CanBus 实际值 / safety 侧对照，最后给结论。执意要 `sudo -u` 跑是没意义的，
必须用**跑 openpilot 的同一个用户**执行，否则 uid 变了结论就变了。

用法（车上）:
  cd /home/sxq/zuixin && .venv/bin/python tools/neta_busbase_probe.py
  cd /home/sxq/zuixin && .venv/bin/python tools/neta_busbase_probe.py --raw   # 只看原始事实

退出码: 0 = 总线基准与 safety 一致（0/1/2）  1 = 不一致（4/5/6，会拒帧）  2 = 探针跑不全
"""
import argparse
import hashlib
import os
import sys

TREE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, TREE)

REDPANDA = '/data/data/redpanda.txt'
TESTMD = '/data/data/test.md'
BUS_OFFSET_FILE = '/data/data/neta_bus_offset'
SAFETY_NETA_TX = 'safety_neta.h: {0x08E,0,16} {0x193,0,64} ，fwd_hook bus0<->bus2，rx_hook bus==0'

rows = []


def row(name, value, ok=None, note=''):
  mark = '' if ok is None else ('  OK' if ok else '  !!')
  rows.append((name, value, ok, note))
  print('  %-26s %-34s%s%s' % (name, value, mark, ('  ' + note) if note else ''))


def _getuid():
  return getattr(os, 'getuid', lambda: -1)()   # Windows 上没有 getuid


def human_uid(uid):
  try:
    import pwd
    return '%s(%d)' % (pwd.getpwuid(uid).pw_name, uid)
  except Exception:
    return str(uid)


def section(title):
  print('\n' + title)
  print('-' * 78)


def check_files():
  section('[1] 开关文件：属主 / 权限 / 内容')
  for p in (REDPANDA, TESTMD, BUS_OFFSET_FILE):
    if not os.path.exists(p):
      row(os.path.basename(p), '不存在', None, '(文件缺失也算一种状态)')
      continue
    st = os.stat(p)
    mode = oct(st.st_mode & 0o777)
    row(os.path.basename(p),
        'owner=%s mode=%s size=%d' % (human_uid(st.st_uid), mode, st.st_size))
    try:
      with open(p, 'r', errors='replace') as f:
        content = f.read()
      row('  content', repr(content[:64]))
    except Exception as e:
      row('  content', 'READ_ERR %s' % type(e).__name__)


def check_utime():
  """复刻 read_dbc_file 的失败点：utime 只要没权限就整条回 None。"""
  section('[2] read_dbc_file 的隐式依赖：os.utime 能不能用')
  uid = _getuid()
  print('  当前进程 uid=%s' % human_uid(uid))
  for p in (REDPANDA, TESTMD):
    if not os.path.exists(p):
      row(os.path.basename(p) + '.utime', '跳过（文件不存在）', None)
      continue
    st = os.stat(p)
    try:
      os.utime(p, (st.st_atime, st.st_mtime))
      row(os.path.basename(p) + '.utime', 'OK（属主或 root）', True,
          '老代码能读到内容 -> 会按 c3l 判')
    except Exception as e:
      row(os.path.basename(p) + '.utime', 'FAIL %s' % type(e).__name__, False,
          '老代码返回 None -> 静默按非 c3l 跑')

  try:
    from opendbc.car.neta.values import read_dbc_file
    got = read_dbc_file(REDPANDA)
    row('read_dbc_file(redpanda)', repr(got), None,
        'None 就是「读不到」，不是「内容为空」')
  except Exception as e:
    row('read_dbc_file(redpanda)', 'IMPORT_ERR %s' % type(e).__name__, None, str(e))


def check_canbus():
  section('[3] CanBus 实际值（真正决定发哪条总线）')
  from cereal import car
  cp = None
  try:
    from openpilot.common.params import Params
    raw = Params().get('CarParams')
    if raw:
      cp = car.CarParams.from_bytes(raw)
      row('CarParams', '来自 Params，%s' % cp.carFingerprint)
  except Exception as e:
    row('CarParams', 'Params 读不到，用空消息兜底（%s）' % type(e).__name__)

  if cp is None:
    cp = car.CarParams.new_message()

  from opendbc.car.neta.values import CanBus, neta_bus_offset
  row('neta_bus_offset()', str(neta_bus_offset()),
      None, '0 = 不偏移（本车正确值）')
  cb = CanBus(cp)
  row('CanBus.pt/a/cam', '%d/%d/%d' % (cb.pt, cb.a, cb.cam), cb.pt == 0 and cb.cam == 2,
      '期望 0/1/2')
  row('CanBus.offset', str(getattr(cb, 'offset', '?')), getattr(cb, 'offset', -1) == 0)
  row('redpanda(诊断字段)', repr(getattr(cb, 'redpanda', None)), None, '不参与判据')
  return cb


def check_serial():
  section('[4] test.md（原版门禁的期望指纹）')
  if not os.path.exists(TESTMD):
    row('test.md', '不存在', None)
    return
  with open(TESTMD, 'rb') as f:
    raw = f.read()
  content = raw.decode('utf-8', 'ignore').strip()
  row('test.md 内容', content)
  row('test.md 自 md5', hashlib.md5(raw).hexdigest(), None, '文件本身的校验和，不是判据')
  try:
    from opendbc.car.neta.values import get_combined_serial_md5
    cur = get_combined_serial_md5()
    row('本机序列号 md5', cur, None)
    ok = (cur == content)
    row('与原版期望值一致', 'YES' if ok else 'NO', ok,
        '一致=原版门禁会放行；不一致=这台机器不是写这个文件的那台'
        if not ok else '')
  except Exception as e:
    row('get_combined_serial_md5', 'ERR %s' % type(e).__name__, None, str(e))


def verdict(cb):
  section('[5] 结论')
  if cb is None:
    print('  探针没跑到 CanBus，无法判定。')
    return 2
  if cb.pt == 0 and cb.cam == 2:
    print('  总线基准 = 0/1/2，与 safety 侧一致：')
    print('    ' + SAFETY_NETA_TX)
    print('  -> 现在这套配置能控车。判定已改为显式（neta_bus_offset，默认 0），')
    print('     不再依赖 redpanda.txt 能否 utime；chown 不会再把车搞停。')
    return 0
  print('  总线基准 = %d/%d/%d，与 safety 侧 0/2 不一致：' % (cb.pt, cb.a, cb.cam))
  print('    ' + SAFETY_NETA_TX)
  print('  -> 我方 TX 会全被白名单拒掉（safety_tx_blocked 涨、车不动）。')
  print('     处理：删掉/改 0 /data/data/neta_bus_offset，或同步改 safety_neta.h 的表。')
  return 1


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--raw', action='store_true', help='只打印原始事实，不给结论')
  args = ap.parse_args()

  check_files()
  check_utime()
  cb = None
  try:
    cb = check_canbus()
  except Exception as e:
    print('  [3] 段失败: %s: %s' % (type(e).__name__, e))
  check_serial()
  if args.raw:
    return 0
  return verdict(cb)


if __name__ == '__main__':
  sys.exit(main())
