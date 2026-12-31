#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""experience_params.py —— 读写本机的 Param（公共功能调试开关）。

用法：
  .venv/bin/python -m tools.experience_params --list                 # 列出 功能/Carrot 开关 + 本项目的几个未注册键
  .venv/bin/python -m tools.experience_params --get Neta193ForceRequest
  .venv/bin/python -m tools.experience_params --set Neta193ForceRequest 1
  .venv/bin/python -m tools.experience_params --del Neta193ForceRequest
  .venv/bin/python -m tools.experience_params --set Neta193ForceRequest=1 Neta193FrequencyHz=20

六项公共调试/视觉配置已注册为 native PERSISTENT，无 native 默认值。
它们保留直读写文件兼容，离线工具与运行时都按 public presence-first 读取；
空值/非法公共文件不会退回旧键。其他未注册键仍按既有文件兼容处理。

所以本工具对未注册键自动降级为「直读写参数文件」，和运行时完全同一套路径：
  ~/.comma/params/d/<key>   （小主机）
  /data/params/d/<key>      （comma 设备）
写文件时不带换行、不带 \\0 —— 这两样会让 Params 读出来多一个字节，
比较时永远不相等，是现场最常见的坑。
"""
from opendbc.feature_compat import environment_value
import argparse
from opendbc.feature_compat import PUBLIC_PARAM_KEYS
from openpilot.selfdrive.experience.config import read_parameter
import os
import sys

try:
  from common.params import Params  # noqa: E402
except Exception:                    # 家用 PC 没编 openpilot 时也要能用
  Params = None

# 未注册键 -> (类型, 说明, 合法范围)。仅用于 --list 展示和 --set 校验，不做拦截。
UNREGISTERED = {
  "TLAuditEnable":   ("int", "留证开关 0=关 1=写 /tmp/op_traffic_light_audit", (0, 1)),
  "AMapKey1":        ("str", "高德 Web服务 key（导航路线用）", None),
  "AMapKey2":        ("str", "高德备用 key", None),
}

# Registered persistent keys with explicit raw-file compatibility (no defaults).
PERSISTENT_FILE_COMPAT = {
  "DbcDebugEnabled": ("int", "DBC诊断 0=关 1=过滤 2=名称", None),
  "DbcDebugSignalFilter": ("str", "DBC诊断信号过滤文本", None),
  "TrafficLightVisionEnabled":  ("int", "车载视觉推理开关 0=待命 1=开", (0, 1)),
  "TrafficLightVisionFrequencyHz":      ("float", "视觉推理频率 Hz", (0.5, 10.0)),
  "TrafficLightFusionMode":    ("int", "双源融合 0=仅App 1=AND判红 2=OR 3=仅视觉", (0, 3)),
  "TrafficLightVisionModelPath":   ("str", "模型路径（留空用默认 best.onnx）", None),
}


def param_dirs():
  """顺序与运行时代码一致（trafficlight_vision.param_dirs）。"""
  out = []
  for p in (environment_value("OP_PARAM_DIR", os.environ), os.path.expanduser("~/.comma/params/d"),
            "/data/params/d", "/cache/params/d"):
    if p and p not in out:
      out.append(p)
  return out


def file_get(key):
  if key in PERSISTENT_FILE_COMPAT:
    return read_parameter(key, param_dirs())
  for d in param_dirs():
    try:
      with open(os.path.join(d, key), "rb") as f:
        v = f.read().strip().rstrip(b"\x00").decode("utf-8", "ignore").strip()
      if v:
        return v
    except OSError:
      pass
  return None


def file_put(key, value):
  """写第一个可写目录，写完回读校验（防写错目录 / 写进不可写挂载点）。"""
  for d in param_dirs():
    try:
      os.makedirs(d, exist_ok=True)
      if not os.access(d, os.W_OK):
        continue
      path = os.path.join(d, key)
      with open(path, "wb") as f:
        f.write(str(value).encode("utf-8"))
      got = file_get(key)
      if got != str(value):
        print("!! 回读不一致（写入 %r 读到 %r），可能被别的进程覆盖" % (str(value), got))
        return False
      category = "已注册持久键兼容" if key in PERSISTENT_FILE_COMPAT else "未注册键"
      print("   （%s，已写参数文件 %s）" % (category, path))
      return True
    except OSError as e:
      print("!! 写 %s 失败: %s" % (d, e))
  return False


def show(v):
  """INT 类型键 get 回来是 int，STRING 类型是 bytes，统一成可打印形式。"""
  if v is None:
    return "None"
  if isinstance(v, bytes):
    return v.decode("utf-8", "replace")
  return repr(v)


def safe_get(p, key):
  """未注册键不抛异常，直接回落到文件。"""
  if key in PERSISTENT_FILE_COMPAT:
    return file_get(key)
  if p is not None:
    try:
      return p.get(key)
    except Exception:
      pass
  return file_get(key)


def validate(key, value):
  spec = PERSISTENT_FILE_COMPAT.get(key, UNREGISTERED.get(key))
  if spec is None:
    return ""
  kind, _desc, rng = spec
  if kind == "str":
    return "" if value else "值不能为空"
  try:
    f = float(value)
  except ValueError:
    return "%s 需要数字，收到 %r" % (key, value)
  if rng and not (rng[0] <= f <= rng[1]):
    return "%s 应在 %s..%s，收到 %s" % (key, rng[0], rng[1], value)
  return ""


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--list", action="store_true")
  ap.add_argument("--get", default=None)
  ap.add_argument("--set", nargs="*", default=None)
  ap.add_argument("--del", dest="delete", default=None)
  args = ap.parse_args()
  p = Params() if Params is not None else None
  if p is None:
    print("(本机没装 openpilot 的 common.params，只读写参数文件)")

  if args.list:
    keys = list(PERSISTENT_FILE_COMPAT)
    if p is not None:
      try:
        names = [k.decode("utf-8") if isinstance(k, bytes) else k for k in p.all_keys()]
        keys = sorted(set(keys) | {k for k in names if k in PUBLIC_PARAM_KEYS or k.startswith("Carrot")})
      except Exception:
        keys = list(PERSISTENT_FILE_COMPAT)
    for k in sorted(keys):
      print("%-28s = %s" % (k, show(safe_get(p, k))))
    print("(已注册 %d 个)" % len(keys))
    print()
    print("未注册键（直读参数文件）：")
    for k in sorted(UNREGISTERED):
      _, desc, _rng = UNREGISTERED[k]
      v = file_get(k)
      print("  %-18s = %-10s %s" % (k, v if v not in (None, "") else "(默认)", desc))
    return 0

  if args.get:
    print("%s = %s" % (args.get, show(safe_get(p, args.get))))
    return 0

  if args.set is not None:
    if len(args.set) == 2 and "=" not in args.set[0]:
      pairs = [(args.set[0], args.set[1])]
    else:
      pairs = []
      for item in args.set:
        if "=" not in item:
          print("!! --set 需要 key=value 形式: %s" % item)
          return 2
        k, v = item.split("=", 1)
        pairs.append((k, v))

    rc = 0
    for k, v in pairs:
      warn = validate(k, v)
      if warn:
        print("!! %s（仍写入，但请确认）" % warn)
      # 未注册键：Params.put 会抛 UnknownKeyName，直接走文件
      if k in PERSISTENT_FILE_COMPAT or k in UNREGISTERED:
        if not file_put(k, v):
          rc = 3
          continue
        print("set %s = %s (file)" % (k, v))
        continue
      if p is None:
        if file_put(k, v):
          print("set %s = %s (file)" % (k, v))
        else:
          rc = 3
        continue
      try:
        # INT 类型的键必须写 int，写 bytes 会抛 Type mismatch。
        p.put(k, int(v))
        print("set %s = %d (int)" % (k, int(v)))
        continue
      except Exception:
        pass
      try:
        p.put(k, v.encode("utf-8"))
        print("set %s = %s (string)" % (k, v))
        continue
      except Exception as e:
        # 走到这里基本就是「键没注册」；文件兜底是唯一可行路径
        if not file_put(k, v):
          print("!! set %s 失败：%s" % (k, e))
          rc = 3
        else:
          print("set %s = %s (file，键未注册)" % (k, v))
    return rc

  if args.delete:
    if p is not None and args.delete not in PERSISTENT_FILE_COMPAT:
      try:
        p.remove(args.delete)
        print("removed %s" % args.delete)
        return 0
      except Exception:
        pass
    d = None
    for cand in param_dirs():
      if os.path.exists(os.path.join(cand, args.delete)):
        d = cand
        break
    if d is None:
      print("%s 本来就不存在" % args.delete)
      return 0
    try:
      os.remove(os.path.join(d, args.delete))
      print("removed %s (%s)" % (args.delete, os.path.join(d, args.delete)))
    except OSError as e:
      print("!! 删除失败: %s" % e)
      return 3
    return 0

  ap.print_help()
  return 0


if __name__ == "__main__":
  sys.exit(main())
