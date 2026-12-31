#!/usr/bin/env python3
"""
preflight.py -- NETA 开车验证前的静态体检（只读，不发任何 CAN，不动任何文件）

在出发前跑一遍，把「控车能不能进入 enabled」的前置条件全部判掉。
任何一项 [!!] 都会让 OP 永远进不了 enabled，白跑一趟。

用法（车上）：
  cd /home/sxq/zuixin && .venv/bin/python tools/preflight.py
  .venv/bin/python tools/preflight.py --wait 20    # 等 topic 就绪最长 20s

退出码：0 = 全部通过可以出发；1 = 存在阻断项；2 = 关键 topic 收不到
"""
from __future__ import annotations

import argparse
import sys
import time

import cereal.messaging as messaging

try:
    from common.params_pyx import Params
except ImportError:
    from openpilot.common.params_pyx import Params


OK, BAD, INFO = "[OK]", "[!!]", "[--]"


def g(obj, name, default=None):
    try:
        return getattr(obj, name)
    except Exception:
        return default


def pget(p, key, default=None):
    """Params.get，未注册的键返回 default 而不是抛 UnknownKeyName。"""
    try:
        return p.get(key)
    except Exception:
        return default


def pbool(p, key, default=None):
    try:
        return p.get_bool(key)
    except Exception:
        return default


class Report:
    def __init__(self):
        self.rows = []
        self.blockers = 0

    def add(self, tag, name, value, note=""):
        self.rows.append((tag, name, value, note))
        if tag == BAD:
            self.blockers += 1

    def show(self):
        w = max(len(r[1]) for r in self.rows) if self.rows else 20
        for tag, name, value, note in self.rows:
            line = "%s %-*s = %s" % (tag, w, name, value)
            if note:
                line += "    # " + note
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=12.0, help="等待 topic 就绪的秒数")
    args = ap.parse_args()

    r = Report()
    p = Params()

    # ---------------- 1. Params 静态项 ----------------
    cp_raw = pget(p, "CarParams")
    cp_len = 0 if cp_raw is None else len(cp_raw)
    if cp_len > 0:
        try:
            from cereal import car as car_mod
            cpr = car_mod.CarParams.from_bytes(cp_raw)
            cp = cpr.__enter__() if hasattr(cpr, "__enter__") else cpr
            r.add(OK, "CarParams", "%s (%dB)" % (cp.carFingerprint, cp_len))
            r.add(OK if cp.openpilotLongitudinalControl else BAD,
                  "openpilotLongitudinalControl", str(cp.openpilotLongitudinalControl),
                  "True 才会发控制报文" if cp.openpilotLongitudinalControl else "False 时 carcontroller 一条报文都不发")
            r.add(INFO, "mass / wheelbase / steerRatio",
                  "%.1f / %.3f / %.3f" % (cp.mass, cp.wheelbase, cp.steerRatio))
        except Exception as e:
            r.add(BAD, "CarParams", "反序列化失败: %s" % type(e).__name__)
    else:
        r.add(BAD, "CarParams", "空（%dB）" % cp_len, "车型没识别，card 还没跑过一轮")

    tog = pbool(p, "OpenpilotEnabledToggle")
    tog_on = tog is True
    r.add(OK if tog_on else BAD, "OpenpilotEnabledToggle", str(tog), "总开关，False 时 OP 不启动")

    off = pbool(p, "IsOffroad")
    r.add(INFO, "IsOffroad", str(off), "False = 已进场，进程全在跑")
    onroad = pbool(p, "IsOnroad")
    r.add(INFO, "IsOnroad", str(onroad))

    dclick = pbool(p, "DoublePressLaneChangeEnabled")
    if dclick is None:
        r.add(BAD, "DoublePressLaneChangeEnabled", "读不到", "params_keys.h 未注册或 .so 未重编")
    else:
        r.add(INFO, "DoublePressLaneChangeEnabled", str(dclick),
              "False = 单次下按即 ACC+LCC（与改动前一致）" if not dclick else "True = 单击只 ACC，双击才 LCC")

    # ---------------- 2. 订阅实时 topic ----------------
    sm = messaging.SubMaster(["pandaStates", "liveCalibration", "deviceState", "carState", "selfdriveState"])
    need = {"pandaStates", "liveCalibration", "carState", "selfdriveState", "deviceState"}
    seen = set()
    t0 = time.time()
    while time.time() - t0 < args.wait and not need.issubset(seen):
        sm.update(200)
        for k in need:
            if sm.updated[k]:
                seen.add(k)

    if "pandaStates" in seen and len(sm["pandaStates"]):
        ps = sm["pandaStates"][0]
        safety = str(g(ps, "safetyModel", "NA"))
        faults = list(g(ps, "faults", []) or [])
        allowed = g(ps, "controlsAllowed", None)
        txovf = int(g(ps, "txBufferOverflow", 0) or 0)
        rxovf = int(g(ps, "rxBufferOverflow", 0) or 0)
        ign = g(ps, "ignitionLine", None)
        volt = float(g(ps, "voltage", 0.0) or 0.0)
        r.add(OK if safety == "neta" else BAD, "panda.safetyModel", safety,
              "neta 已挂载" if safety == "neta" else "不是 neta，safety 没生效")
        r.add(OK if not faults else BAD, "panda.faults", str(faults) if faults else "[]")
        r.add(OK if allowed is not False else INFO, "panda.controlsAllowed", str(allowed),
              "停车时 True/False 都可，行车中必须能翻 True")
        r.add(OK if txovf == 0 else BAD, "panda.txBufferOverflow", str(txovf),
              "0 才能保证控制帧不丢" if txovf == 0 else "发帧积压，控制会滞后")
        r.add(INFO, "panda.rxBufferOverflow", str(rxovf), "冷启动一次性积压，之后不增长即可")
        r.add(OK if ign is True else INFO, "panda.ignitionLine", str(ign), "点火线")
        # pandaStates.voltage 的标度随固件版本变化（曾见 4.2 / 3146 / 2860 三种量级），
        # 只作参考不再当阻断项判定。
        r.add(INFO, "panda.voltage", "raw=%s" % volt, "标度随固件变化，仅参考；以车内电压表为准")
    else:
        r.add(BAD, "pandaStates", "收不到", "pandad 没跑或 panda 没接")

    if "liveCalibration" in seen:
        lc = sm["liveCalibration"]
        status = str(g(lc, "calStatus", "NA"))
        perc = float(g(lc, "calPerc", 0.0) or 0.0)
        blocks = int(g(lc, "validBlocks", 0) or 0)
        rpy = g(lc, "rpyCalib", None)
        rpy_s = "NA"
        try:
            rpy_s = "[%.2f, %.2f, %.2f]" % (rpy[0], rpy[1], rpy[2])
        except Exception:
            pass
        cal_ok = status in ("calibrated", "recalibrating") and perc >= 1.0
        r.add(OK if cal_ok else BAD, "calibration.calStatus", "%s  calPerc=%.2f  validBlocks=%d" % (status, perc, blocks),
              "已校准" if cal_ok else "未完成 -> 先直路开 1~2km 让它学完，否则 OP 不 enable")
        r.add(INFO, "calibration.rpyCalib", rpy_s, "roll/pitch/yaw 弧度")
    else:
        r.add(BAD, "liveCalibration", "收不到", "calibrationd 没跑")

    if "carState" in seen:
        cs = sm["carState"]
        r.add(INFO, "gearShifter", str(g(cs, "gearShifter", "NA")))
        r.add(INFO, "vEgo", "%.2f m/s (%.1f kph)" % (float(g(cs, "vEgo", 0.0) or 0.0),
                                                     float(g(cs, "vEgo", 0.0) or 0.0) * 3.6))
        cruise = g(cs, "cruiseState", None)
        if cruise is not None:
            r.add(INFO, "cruiseState",
                  "avail=%s en=%s spd=%.1f lcc=%s epsAct=%s gP=%s" % (
                      g(cruise, "available"), g(cruise, "enabled"),
                      (g(cruise, "speed", 0.0) or 0.0) * 3.6,
                      g(cruise, "lccButton"), g(cruise, "epsActive"), g(cruise, "gearPos")))
    else:
        r.add(BAD, "carState", "收不到", "card 没跑")

    if "selfdriveState" in seen:
        sds = sm["selfdriveState"]
        r.add(INFO, "selfdriveState",
              "enabled=%s active=%s state=%s" % (g(sds, "enabled"), g(sds, "active"), g(sds, "state")))
        alert = str(g(sds, "alertText", "") or "")
        r.add(OK if not alert else BAD, "selfdriveState.alertText", alert if alert else "(无)")

    if sm.updated["deviceState"] or sm.seen["deviceState"]:
        ds = sm["deviceState"]
        free = float(g(ds, "freeSpacePercent", 100.0) or 100.0)
        mem = float(g(ds, "memoryUsagePercent", 0.0) or 0.0)
        therm = str(g(ds, "thermalStatus", "NA"))
        r.add(OK if free > 3.0 else BAD, "device.freeSpacePercent", "%.1f%%" % free,
              "空间不足会导致 rlog 写不进" if free <= 3.0 else "")
        r.add(INFO, "device.memoryUsagePercent", "%.1f%%" % mem)
        r.add(INFO, "device.thermalStatus", therm)

    # ---------------- 9. 本地服务安全门禁（静态） ----------------
    # 7000 面板的 /api/tools 能 git reset --hard / 删录像；时区同步曾把网络来的
    # 字符串直接拼进 sudo 命令。这两条都只看文件，不依赖 topic，随时可查。
    import os as _os
    root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    carrot = _os.path.join(root, "selfdrive", "carrot")

    auth_py = _os.path.join(carrot, "api_auth.py")
    r.add(OK if _os.path.isfile(auth_py) else BAD, "api_auth.py", "存在" if _os.path.isfile(auth_py) else "缺失",
          "" if _os.path.isfile(auth_py) else "口令门禁文件没了，/api/tools 会回到裸网段判断")

    try:
        srv = open(_os.path.join(carrot, "carrot_server.py"), encoding="utf-8").read()
        r.add(OK if "authorize_tools(" in srv else BAD, "api_tools 口令门禁",
              "已接" if "authorize_tools(" in srv else "未接",
              "" if "authorize_tools(" in srv else "破坏性动作无口令保护")
    except OSError as e:
        r.add(BAD, "carrot_server.py", str(e))

    try:
        serv = open(_os.path.join(carrot, "carrot_serv.py"), encoding="utf-8").read()
        injected = 'os.system(f"sudo timedatectl' in serv or "date -s '" in serv
        r.add(BAD if injected else OK, "时区命令拼接",
              "仍存在" if injected else "已改为列表参数",
              "网络来的时区/时间直接进 shell = 同网段可 root 执行" if injected else "")
    except OSError as e:
        r.add(BAD, "carrot_serv.py", str(e))

    tok = pget(p, "CarrotApiToken")
    if isinstance(tok, (bytes, bytearray)):
        tok = bytes(tok).decode("utf-8", "ignore")
    tok = (tok or "").strip() if isinstance(tok, str) else ""
    if len(tok) >= 8:
        r.add(OK, "CarrotApiToken", "已设置（%d 位）" % len(tok))
    else:
        r.add(INFO, "CarrotApiToken", "未设置或过短",
              "不设口令时 git reset/checkout/sync 与批量删除会被拒绝（git pull 照常）")

    print("=" * 96)
    print("NETA 开车验证 · 出发前体检")
    print("=" * 96)
    r.show()
    print("=" * 96)
    if r.blockers:
        print("结论：%d 项阻断，先解决再上车。" % r.blockers)
    else:
        print("结论：全部通过，可以出发。")
    return 0 if r.blockers == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
