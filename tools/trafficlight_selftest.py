#!/usr/bin/env python3
"""红绿灯链路本地模拟器（不连车、不依赖 cereal）。

思路：用 ast 从真实源文件里抽出函数与常量，注入假的 time/numpy 后直接跑，
因此测的是车上真正会执行的那段代码，而不是复制出来的副本。

覆盖：
  T1 颜色规范化        App 各种大小写/中文写法都能归一
  T2 DETECT 解析       4 元素 / 少元素 / 非法数字 / 空 arg
  T3 保鲜窗口          原来的「5 帧=0.25s」不再掉 0
  T4 灯态状态机        持续红 / 红→绿 / 红→左转 / 坐标容差
  T5 视觉去抖          单帧 stopSign 不再判红，0.5s 才判
  T6 外部灯判据        red/green 叠加、过期失效、mode 0、高速、转角
  T7 命令入口          amap_navi DETECT 的 arg 不被 upper
  T8 端到端            20Hz 循环 4 秒，模拟 App 2Hz 发红灯再放手

用法：python tools/trafficlight_selftest.py
退出码 0 = 全通过。
"""
import ast
import math
import json
import os
import sys
import tempfile
import textwrap
import traceback
from enum import Enum

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SERV = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_serv.py')
FUNC = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_functions.py')
NAVI = os.path.join(ROOT, 'selfdrive', 'carrot', 'amap_navi.py')

PASS = 0
FAIL = []


def check(name, cond, detail=''):
    global PASS
    if cond:
        PASS += 1
        print('  PASS %s' % name)
    else:
        FAIL.append(name)
        print('  FAIL %s   %s' % (name, detail))


def seg(src, node):
    return textwrap.dedent(ast.get_source_segment(src, node) or '')


def load(path, ns, funcs=(), methods=(), classes=(), assigns=()):
    """把指定的顶层函数/类/赋值、以及类里的指定方法，exec 进 ns。"""
    src = open(path, encoding='utf-8').read()
    tree = ast.parse(src)
    funcs, methods, classes, assigns = (set(funcs), set(methods), set(classes), set(assigns))
    got = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & assigns:
                exec(seg(src, node), ns)
                got |= names & assigns
        elif isinstance(node, ast.FunctionDef) and node.name in funcs:
            exec(seg(src, node), ns)
            got.add(node.name)
        elif isinstance(node, ast.ClassDef):
            if node.name in classes:
                exec(seg(src, node), ns)
                got.add(node.name)
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name in methods:
                    exec(seg(src, sub), ns)
                    got.add(sub.name)
    return got


# ---------------------------------------------------------------- 假环境
class FakeTime(object):
    """可控时钟：代码里所有 time.monotonic() 都走这里。"""
    t = 1000.0

    @classmethod
    def monotonic(cls):
        return cls.t

    @classmethod
    def sleep(cls, s):
        cls.t += s

    @classmethod
    def time(cls):
        return cls.t


class FakeNumpy(object):
    @staticmethod
    def interp(x, xp, fp):
        if x <= xp[0]:
            return fp[0]
        if x >= xp[-1]:
            return fp[-1]
        for i in range(1, len(xp)):
            if x <= xp[i]:
                r = (x - xp[i - 1]) / float(xp[i] - xp[i - 1])
                return fp[i - 1] + r * (fp[i] - fp[i - 1])
        return fp[-1]

    @staticmethod
    def sqrt(x):
        return x ** 0.5

    @staticmethod
    def interp_(x, xp, fp):
        return FakeNumpy.interp(x, xp, fp)


class FakeCV(object):
    MS_TO_KPH = 3.6
    KPH_TO_MS = 1.0 / 3.6


class Obj(object):
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---------------------------------------------------------------- 加载真代码
def build():
    ns_serv = {'time': FakeTime, 'math': math, 'np': FakeNumpy, 'read_parameter': lambda key: '1'}
    load(SERV, ns_serv,
         funcs=('normalize_traffic_color',),
         methods=('_clear_traffic_light', 'traffic_light', '_handle_detect_command', '_update_cmd'),
         assigns=('_TL_COLOR_CANON', 'TL_HOLD_SEC'))

    ns_func = {'time': FakeTime, 'np': FakeNumpy, 'CV': FakeCV, 'DT_MDL': 0.05, 'Enum': Enum,
               'TL_VIS_STATE_PATH': os.path.join(ROOT, '.tl_vis_unused'),
               'TL_NAV_AHEAD_PATH': os.path.join(ROOT, '.tl_ahead_unused'),
               'OP_PARAM_DIR': os.path.join(ROOT, '.tl_param_unused')}
    load(FUNC, ns_func,
         funcs=('_read_kv_file', '_param_file_int'),
         methods=('check_model_stopping', '_apply_ext_traffic_state', '_read_vision_state',
                  '_read_nav_tl', '_tl_gate', '_reset_green_confirmation', '_update_carrot_man'),
         classes=('TrafficState', 'XState', 'DrivingMode'),
         assigns=('TL_RED_CONFIRM_SEC', 'TL_EXT_STALE_SEC',
                  'TL_VIS_STALE_SEC', 'TL_VIS_READ_INTERVAL', 'TL_FUSION_DEFAULT',
                  'TL_VIS_MIN_CONF',
                  'TL_NAV_STALE_SEC', 'TL_NAV_READ_INTERVAL', 'TL_NAV_GUARD_M',
                  'TL_NAV_BLIND_M', 'TL_NAV_GREEN_CONFIRM_SEC', 'TL_NAV_BLIND_SEC',
                  'TL_NAV_BLIND_LOG_SEC', 'TL_TURN_MIN_SPEED_KPH',
                  'TL_TURN_ANGLE_DEG', 'TL_GATE_WARMUP_SEC'))

    ns_navi = {'time': FakeTime, 'lock': __import__('threading').Lock(),
               'cloudlog': Obj(info=lambda message: None)}
    load(NAVI, ns_navi, methods=('_update_command',))
    return ns_serv, ns_func, ns_navi


def make_serv(ns_serv):
    s = Obj(command=(0, '', '', 0.0), params=Obj(get_int=lambda key: 2),
            _last_detect_index=None, _last_detect_arg=None, _traffic_modes=None,
            _traffic_point=None, traffic_light_until=0.0, traffic_state=0)
    s._clear_traffic_light = lambda **kw: ns_serv['_clear_traffic_light'](s, **kw)
    s.traffic_light = lambda *args: ns_serv['traffic_light'](s, *args)
    s._handle_detect_command = lambda *args: ns_serv['_handle_detect_command'](s, *args)
    s._update_cmd = lambda: ns_serv['_update_cmd'](s)
    return s


class AppTick(dict):
    def __init__(self, serv):
        index, command, _, _ = serv.command
        super().__init__(carrotMan=Obj(carrotCmdIndex=index, carrotCmd=command, trafficState=serv.traffic_state,
                                       atcType='', activeCarrot=0, xDistToTurn=0, desiredSpeed=80),
                         carState=Obj(leftBlinker=False))
        self.logMonoTime = {'carrotMan': int(FakeTime.t * 1e9) - 1}
        self.valid = self.alive = {'carrotMan': True}


def make_planner(ns_func):
    p = Obj(trafficState=ns_func['TrafficState'].off,
            xState=ns_func['XState'].e2eCruise,
            stopSignCount=0, startSignCount=0,
            stopping_count=0, soft_hold_active=0,
            trafficLightDetectMode=2,
            myDrivingMode=ns_func['DrivingMode'].Normal,
            extTrafficState=0, extTrafficStateT=-1e9,
            trafficState_carrot=0, _tlAppFreshAfter=0.0, _tlAppStart=None,
            _tlAppLastDetectIndex=None, _tlAppNeedsBaseline=False, _tlAppConsumedT=0.0,
            _tlAppGreenFirstSourceT=None, _tlVisionFreshAfterNs=0, _visionWatermark=None,
            _visionPayloadCache={},
            # 视觉源字段。默认「无视觉」：visTrafficT 远古 + ReadT 等于当前时间，
            # _read_vision_state 会被 0.2s 节流挡住不读文件，等价于视觉掉线。
            visTrafficState=0, visTrafficConf=0.0, visTrafficT=-1e9,
            visTrafficReadT=1e18, visTrafficSeen=False, tlConflict=0,
            tlFusionMode=ns_func['TL_FUSION_DEFAULT'],
            _tlVisionGreenFirstSourceNs=None,
            # [navigation_light_prior] 导航先验默认关闭：ReadT 在远古，节流挡住读文件，
            # navTlDist 恒为 None —— 等价于「没导航」，即改动前的行为。
            navTlDist=None, navTlN=0, navTlReadT=1e18,
            navBlindT=0.0, navBlindLogT=-1e9,
            vFilter=Obj(process=lambda v: v),
            tlHighway=False, tlGateReason='', tlGateOpenPrev=True, _tlWarmupPending=False,
            v_cruise=0.0, comfort_brake=1.0)
    p._apply_ext_traffic_state = lambda cs, v=0.0: ns_func['_apply_ext_traffic_state'](p, cs, v)
    p._reset_green_confirmation = lambda: ns_func['_reset_green_confirmation'](p)
    p._update_carrot_man = lambda serv: ns_func['_update_carrot_man'](p, AppTick(serv), 0., 90.)
    p._tl_gate = lambda cs, v=0.0: ns_func['_tl_gate'](p, cs, v)
    # T6/T8 exercise the App source. For T10, manually populated visual fields
    # stand in for a fresh camera observation; the real producer is covered by
    # the separate vision contracts and need not touch Linux files here.
    def _fake_vision(**kwargs):
      state = getattr(p, 'visTrafficState', 0)
      conf = getattr(p, 'visTrafficConf', 0.0)
      if state in (1, 2) and conf >= 0.45:
        return Obj(fusion_state=state,
                   watermark=Obj(confirmed=True, source_time_ns=int(FakeTime.t * 1e9)),
                   confirmed=True, source_kind='camera_live', new_observation=True,
                   confidence=conf, source_age_s=0.0)
      return Obj(fusion_state=0, watermark=None, confirmed=False,
                 source_kind='unknown', new_observation=False,
                 confidence=0.0, source_age_s=None)
    p._read_vision_state = _fake_vision
    p._read_nav_tl = lambda: ns_func['_read_nav_tl'](p)
    p.check_model_stopping = lambda vc, v, ve, ae, mx, y, dr: ns_func['check_model_stopping'](
        p, vc, v, ve, ae, mx, y, dr)
    return p


def cs(steer=0.0):
    return Obj(steeringAngleDeg=steer)


# ---------------------------------------------------------------- T1
def t1_colors(ns_serv):
    print('\n[T1] 颜色规范化')
    norm = ns_serv['normalize_traffic_color']
    cases = [
        ('Red Light', 'Red Light'), ('red light', 'Red Light'), ('RED LIGHT', 'Red Light'),
        ('red', 'Red Light'), ('红灯', 'Red Light'), (' Red Light ', 'Red Light'),
        ('Green Light', 'Green Light'), ('green', 'Green Light'), ('绿灯', 'Green Light'),
        ('Yellow Light', 'Yellow Light'), ('yellow light', 'Yellow Light'), ('黄灯', 'Yellow Light'),
        ('Left turn', 'Left turn'), ('left', 'Left turn'), ('左转', 'Left turn'),
    ]
    for raw, want in cases:
        got = norm(raw)
        check('norm(%r) -> %s' % (raw, want), got == want, 'got %r' % got)
    check('未知颜色原样保留', norm('purple') == 'purple', norm('purple'))


# ---------------------------------------------------------------- T2
def t2_detect(ns_serv):
    print('\n[T2] DETECT 解析')
    s = make_serv(ns_serv)

    # 设计上要「同位置、同颜色连续 2 包」才下结论：首包只入队。
    # 这是刻意的去抖——单帧误判成红灯会让车无故急刹（12-09 实车投诉过）。
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    check('首包只入队，不立刻判红', s.traffic_state == 0, s.traffic_state)
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    check('第 2 包 -> 红', s.traffic_state == 1, s.traffic_state)
    check('保鲜窗口被写', s.traffic_light_until > FakeTime.t, s.traffic_light_until)

    s2 = make_serv(ns_serv)
    s2._handle_detect_command('red light,0.5,0.3,0.9')
    s2._handle_detect_command('RED LIGHT,0.5,0.3,0.9')
    check('大小写混发也能累计 -> 红', s2.traffic_state == 1, s2.traffic_state)

    s3 = make_serv(ns_serv)
    s3._handle_detect_command('Green Light,0.5,0.3,0.9')
    check('绿灯但无历史 -> 不判红', s3.traffic_state != 1, s3.traffic_state)

    s4 = make_serv(ns_serv)
    before = s4.traffic_light_until
    s4._handle_detect_command('Red Light,0.5,0.3')          # 只有 3 元素
    check('少元素被忽略', s4.traffic_light_until == before, s4.traffic_light_until)

    s5 = make_serv(ns_serv)
    before = s5.traffic_light_until
    s5._handle_detect_command('Red Light,a,b,c')            # 数字非法
    check('非法数字不崩且被忽略', s5.traffic_light_until == before, s5.traffic_light_until)

    s6 = make_serv(ns_serv)
    try:
      s6._handle_detect_command('')
      ok = True
    except Exception as e:
      ok = False
      print('    exc:', e)
    check('空 arg 不崩', ok)


# ---------------------------------------------------------------- T3
def t3_hold(ns_serv):
    print('\n[T3] 保鲜窗口（原实现 20Hz 下只有 0.25s）')
    s = make_serv(ns_serv)
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    check('收到红灯', s.traffic_state == 1, s.traffic_state)

    # 模拟 0.25s：原逻辑 5 帧后归 0，新逻辑必须还在 1
    for _ in range(5):
        FakeTime.t += 0.05
        s._update_cmd()
    check('0.25s 后仍是红（老逻辑此处会掉 0）', s.traffic_state == 1, s.traffic_state)

    # 再走到 1.4s：仍在保鲜期
    while FakeTime.t < 1000.0 + 1.4:
        FakeTime.t += 0.05
        s._update_cmd()
    check('1.4s 后仍在保鲜期', s.traffic_state == 1, s.traffic_state)

    # 超过 1.5s：应归 0
    FakeTime.t += 0.2
    s._update_cmd()
    check('1.6s 后归 0', s.traffic_state == 0, s.traffic_state)

    # App 2Hz 连续发，状态不应在包间抖动（先预热 2 包进红）
    s2 = make_serv(ns_serv)
    FakeTime.t = 2000.0
    s2._handle_detect_command('Red Light,0.5,0.3,0.9')
    s2._handle_detect_command('Red Light,0.5,0.3,0.9')
    check('预热 2 包进红', s2.traffic_state == 1, s2.traffic_state)
    drops = 0
    for i in range(60):                     # 3 秒，20Hz 帧
        FakeTime.t += 0.05
        if (i % 10) == 0:                   # 每 10 帧 = 0.5s = 2Hz
            s2._handle_detect_command('Red Light,0.5,0.3,0.9')
        s2._update_cmd()
        if s2.traffic_state != 1:
            drops += 1
    check('2Hz 连发 3 秒零掉帧', drops == 0, '掉 %d 帧' % drops)


# ---------------------------------------------------------------- T4
def t4_state(ns_serv):
    print('\n[T4] 灯态状态机')
    FakeTime.t = 3000.0
    s = make_serv(ns_serv)
    for _ in range(4):
        s._handle_detect_command('Red Light,0.5,0.3,0.9')
        FakeTime.t += 0.5
    check('持续红灯 -> 1', s.traffic_state == 1, s.traffic_state)

    s._handle_detect_command('Green Light,0.5,0.3,0.9')
    after1 = s.traffic_state
    check('红->绿（历史红点足够）单包即切', after1 == 2, after1)
    s._handle_detect_command('Green Light,0.5,0.3,0.9')
    s._handle_detect_command('Green Light,0.5,0.3,0.9')
    check('持续绿保持 2', s.traffic_state == 2, s.traffic_state)

    FakeTime.t = 4000.0
    s = make_serv(ns_serv)
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    check('先红', s.traffic_state == 1, s.traffic_state)
    s._handle_detect_command('Left turn,0.5,0.3,0.9')
    s._handle_detect_command('Left turn,0.5,0.3,0.9')
    s._handle_detect_command('Left turn,0.5,0.3,0.9')
    check('红->左转 -> 3', s.traffic_state == 3, s.traffic_state)

    FakeTime.t = 5000.0
    s = make_serv(ns_serv)
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    check('异位测试前先确认红', s.traffic_state == 1, s.traffic_state)
    red_until = s.traffic_light_until
    FakeTime.t += 0.1
    # 横向偏 0.25 > 0.2 容差：第一包绿在队列里找不到同位历史点，不应被当成"红变绿"
    s._handle_detect_command('Green Light,0.75,0.3,0.9')
    check('单包异位绿不切换', s.traffic_state == 1, s.traffic_state)
    check('异位绿不延长旧红灯期限', s.traffic_light_until == red_until, s.traffic_light_until)
    # 已知行为：队列里同色同位置攒到 2 包即放行，不区分"这是另一盏灯"（原实现如此）。
    s._handle_detect_command('Green Light,0.75,0.3,0.9')
    print('    (信息) 异位绿连发 2 包 -> state=%d（原实现不按灯位分灯，属已知行为）'
          % s.traffic_state)

    FakeTime.t = 6000.0
    s = make_serv(ns_serv)
    s._handle_detect_command('Red Light,0.5,0.3,0.9')
    for _ in range(3):
        s._handle_detect_command('Green Light,0.55,0.32,0.9')   # 容差内
    check('同一灯位可切绿', s.traffic_state == 2, s.traffic_state)

    for color in ('Red Light', 'Yellow Light', 'Green Light', 'Left turn'):
        s = make_serv(ns_serv)
        for index in (1, 2):
            FakeTime.t += 0.1
            s.command = (index, 'DETECT', 'Green Light,0.50,0.3,0.9', FakeTime.t)
            s._update_cmd()
        check('异位前先确认绿', s.traffic_state == 2, s.traffic_state)
        FakeTime.t += 0.1
        s.command = (3, 'DETECT', color + ',0.75,0.3,0.9', FakeTime.t)
        s._update_cmd()
        check('异位 %s 立即撤回旧绿且不续期' % color,
              s.traffic_state == 0 and s.traffic_light_until == 0.0, s.traffic_state)

    s._handle_detect_command('Green Light,0.75,0.3,0.9')
    s._handle_detect_command('Yellow Light,0.75,0.3,0.9')
    check('同位黄灯立即替换绿灯', s.traffic_state == 1, s.traffic_state)
    s.params.get_int = lambda key: 1
    s._update_cmd()
    check('检测切换清空旧灯和坐标，不重放当前序号', s.traffic_state == 0 and s._traffic_point is None)


# ---------------------------------------------------------------- T5
def t5_debounce(ns_func):
    print('\n[T5] 视觉 stopSign 去抖')
    T = ns_func['TrafficState']
    p = make_planner(ns_func)

    # v_ego=0 -> v_ego_kph=0 <1.0 分支：stopSign = model_x<20 and model_v<10
    p.check_model_stopping(0.0, [0.0], 0.0, 0.0, 10.0, [0.0], 1000.0)
    check('单帧 stopSign 不判红（原来是立刻红）', p.trafficState != T.red, p.trafficState)
    check('stopSignCount 已计 1', p.stopSignCount == 1, p.stopSignCount)

    for _ in range(9):
        p.check_model_stopping(0.0, [0.0], 0.0, 0.0, 10.0, [0.0], 1000.0)
    check('10 帧(0.50s) 仍不红（边界）', p.trafficState != T.red, '%s cnt=%d' % (p.trafficState, p.stopSignCount))

    p.check_model_stopping(0.0, [0.0], 0.0, 0.0, 10.0, [0.0], 1000.0)
    check('11 帧(0.55s) 判红', p.trafficState == T.red, '%s cnt=%d' % (p.trafficState, p.stopSignCount))

    # 恢复无信号 -> 计数归零、状态回 off
    p.check_model_stopping(0.0, [0.0], 0.0, 0.0, 200.0, [0.0], 1000.0)
    check('无 stopSign 立刻清计数', p.stopSignCount == 0, p.stopSignCount)
    check('无 stopSign 回 off', p.trafficState == T.off, p.trafficState)


# ---------------------------------------------------------------- T6
def t6_ext(ns_func):
    print('\n[T6] 外部灯判据叠加')
    T = ns_func['TrafficState']
    D = ns_func['DrivingMode']
    STALE = ns_func['TL_EXT_STALE_SEC']

    FakeTime.t = 7000.0

    p = make_planner(ns_func)
    p.extTrafficState = 1
    p.extTrafficStateT = FakeTime.t
    p._apply_ext_traffic_state(cs())
    check('ext=红 -> trafficState=red', p.trafficState == T.red, p.trafficState)

    p = make_planner(ns_func)
    p.trafficState = T.red
    p.extTrafficState = 2
    p.extTrafficStateT = FakeTime.t
    p._apply_ext_traffic_state(cs())
    check('ext=绿 且当前红 -> green', p.trafficState == T.green, p.trafficState)

    p = make_planner(ns_func)
    p.trafficState = T.off
    p.extTrafficState = 2
    p.extTrafficStateT = FakeTime.t
    p._apply_ext_traffic_state(cs())
    check('ext=绿 但当前 off -> 不改写', p.trafficState == T.off, p.trafficState)

    p = make_planner(ns_func)
    p.trafficState = T.red
    p.extTrafficState = 3
    p.extTrafficStateT = FakeTime.t
    p._apply_ext_traffic_state(cs())
    check('ext=左转 且当前红 -> green', p.trafficState == T.green, p.trafficState)

    p = make_planner(ns_func)
    p.extTrafficState = 1
    p.extTrafficStateT = FakeTime.t - STALE - 0.01
    p.trafficState = T.off
    p._apply_ext_traffic_state(cs())
    check('信号过期不生效', p.trafficState == T.off, p.trafficState)

    p = make_planner(ns_func)
    p.trafficLightDetectMode = 0
    p.extTrafficState = 1
    p.extTrafficStateT = FakeTime.t
    p.trafficState = T.off
    p._apply_ext_traffic_state(cs())
    check('mode=0 整体不生效', p.trafficState == T.off, p.trafficState)

    p = make_planner(ns_func)
    p.myDrivingMode = D.High
    p.extTrafficState = 1
    p.extTrafficStateT = FakeTime.t
    p.trafficState = T.off
    p._apply_ext_traffic_state(cs())
    check('高速模式不生效', p.trafficState == T.off, p.trafficState)

    p = make_planner(ns_func)
    p.extTrafficState = 1
    p.extTrafficStateT = FakeTime.t
    p.trafficState = T.off
    p._apply_ext_traffic_state(cs(steer=25.0), 3.0)
    check('行驶转弯(3km/h且>20°)不生效', p.trafficState == T.off, p.trafficState)


# ---------------------------------------------------------------- T7
def t7_entry(ns_navi):
    print('\n[T7] amap_navi 命令入口')
    sd = Obj(cmd_index=0, remote_cmd='', remote_arg='')
    nav = Obj(shared_data=sd)

    ns_navi['_update_command'](nav, {'cmd': 'DETECT', 'arg': 'Red Light,0.5,0.3,0.9', 'index': 7}, '1.2.3.4')
    check('DETECT 被接收', sd.remote_cmd == 'DETECT', sd.remote_cmd)
    check('arg 未被 upper', sd.remote_arg == 'Red Light,0.5,0.3,0.9', sd.remote_arg)
    check('cmd_index 被刷新', sd.cmd_index == 7, sd.cmd_index)

    nav2 = Obj(shared_data=Obj(cmd_index=5, remote_cmd='X', remote_arg='Y'))
    ns_navi['_update_command'](nav2, {'cmd': 'detect', 'arg': 'Green Light,0.1,0.2,0.8', 'index': 9}, '1.2.3.4')
    check('小写 detect 也认', nav2.shared_data.remote_cmd == 'DETECT', nav2.shared_data.remote_cmd)
    check('小写时 arg 仍原样', nav2.shared_data.remote_arg == 'Green Light,0.1,0.2,0.8', nav2.shared_data.remote_arg)

    nav3 = Obj(shared_data=Obj(cmd_index=5, remote_cmd='X', remote_arg='Y'))
    ns_navi['_update_command'](nav3, {'cmd': 'DETECT', 'arg': '', 'index': 10}, '1.2.3.4')
    check('空 arg 不写入', nav3.shared_data.remote_cmd == 'X', nav3.shared_data.remote_cmd)

    nav4 = Obj(shared_data=Obj(cmd_index=0, remote_cmd='', remote_arg=''))
    ns_navi['_update_command'](nav4, {'cmd': 'TURN', 'arg': 'LEFT', 'index': 11}, '1.2.3.4')
    check('TURN 仍映射成 LANECHANGE', nav4.shared_data.remote_cmd == 'LANECHANGE', nav4.shared_data.remote_cmd)

    nav5 = Obj(shared_data=Obj(cmd_index=0, remote_cmd='', remote_arg=''))
    ns_navi['_update_command'](nav5, {'cmd': 'TURN', 'arg': 'KEEP', 'index': 12}, '1.2.3.4')
    check('KEEP 仍不下发（index 不动）', nav5.shared_data.cmd_index == 0, nav5.shared_data.cmd_index)

    # App 若把 index 当「结果序号」，同一盏红灯会一直用同一个 index。
    # 下游 carrot_man / carrot_serv 都是「index 变了才处理」，不强制单调就等于
    # 只有第一包生效，1.5s 保鲜一过红灯消失 -> 路口起步。
    nav6 = Obj(shared_data=Obj(cmd_index=7, remote_cmd='X', remote_arg='Y'))
    ns_navi['_update_command'](nav6, {'cmd': 'DETECT', 'arg': 'Red Light,0.5,0.3,0.9', 'index': 7}, '1.2.3.4')
    check('重复 index 被推进', nav6.shared_data.cmd_index > 7, nav6.shared_data.cmd_index)
    check('重复 index 时命令仍送达', nav6.shared_data.remote_cmd == 'DETECT', nav6.shared_data.remote_cmd)

    nav7 = Obj(shared_data=Obj(cmd_index=500, remote_cmd='X', remote_arg='Y'))
    ns_navi['_update_command'](nav7, {'cmd': 'DETECT', 'arg': 'Green Light,0.1,0.2,0.8', 'index': 3}, '1.2.3.4')
    check('App 重启后 index 回退也能推进', nav7.shared_data.cmd_index > 500, nav7.shared_data.cmd_index)

    # 连续两包要能连上：第二包必须再次推进（否则保鲜窗口接不住）
    _a = nav7.shared_data.cmd_index
    ns_navi['_update_command'](nav7, {'cmd': 'DETECT', 'arg': 'Green Light,0.1,0.2,0.8', 'index': 3}, '1.2.3.4')
    check('连续两包 index 逐包推进', nav7.shared_data.cmd_index > _a, nav7.shared_data.cmd_index)


# ---------------------------------------------------------------- T8
def t8_e2e(ns_serv, ns_func):
    print('\n[T8] 端到端：20Hz 循环，App 2Hz 报红灯 2 秒后放手')
    T = ns_func['TrafficState']
    FakeTime.t = 9000.0

    s = make_serv(ns_serv)
    p = make_planner(ns_func)
    p.extTrafficStateT = -1e9

    dt = 0.05
    steps = int(4.0 / dt)
    red_steps = int(2.0 / dt)
    red_frames = 0
    off_after_red = 0
    release_frame = None
    last_detect = -999.0

    for i in range(steps):
        FakeTime.t += dt

        # --- App 侧（2Hz 发 DETECT） ---
        if i < red_steps and (FakeTime.t - last_detect) >= 0.5:
            last_detect = FakeTime.t
            s.command = (s.command[0] + 1, 'DETECT', 'Red Light,0.50,0.30,0.90', FakeTime.t)
        s._update_cmd()                       # 20Hz

        # --- carrot_man 侧搬运 ---
        p._update_carrot_man(s)

        # --- planner 每帧 ---
        # 路口无车、无视觉停止线：模型 x 很远 -> stopSign False
        p.check_model_stopping(0.0, [3.0], 0.0, 0.0, 200.0, [0.0], 1000.0)
        p._apply_ext_traffic_state(cs())

        if i < red_steps:
            if p.trafficState == T.red:
                red_frames += 1
        else:
            if release_frame is None and p.trafficState != T.red:
                release_frame = i

    # 前 0.5s 是等第一包，之后应该一直红
    expected_min = red_steps - int(0.6 / dt)
    check('红灯期间绝大多数帧为 red', red_frames >= expected_min,
          'red %d / 期望 >= %d' % (red_frames, expected_min))
    check('放手后能自动脱离 red', release_frame is not None,
          'release_frame=%s 末态=%s' % (release_frame, p.trafficState))
    if release_frame is not None:
        check('脱离发生在 1.5s 内（不粘死）', release_frame <= red_steps + int(1.5 / dt),
              'release_frame=%d' % release_frame)


# ---------------------------------------------------------------- T9
def t9_fullchain(ns_serv, ns_func, ns_navi):
    print('\n[T9] 全链路：7705 JSON -> amap_navi -> carrot_man 搬运 -> carrot_serv -> planner')
    T = ns_func['TrafficState']
    FakeTime.t = 10000.0

    sd = Obj(cmd_index=0, remote_cmd='', remote_arg='')
    nav = Obj(shared_data=sd)
    serv = make_serv(ns_serv)
    p = make_planner(ns_func)
    shared_idx_last = 0

    def one_packet(i, arg):
        """App 发一包 -> 搬运 -> carrot_serv 跑 0.5s -> planner 跑一帧。"""
        nonlocal shared_idx_last
        ns_navi['_update_command'](nav, {'cmd': 'DETECT', 'arg': arg, 'index': 100 + i}, '1.2.3.4')
        if shared_idx_last != sd.cmd_index:          # carrot_man.get_data_amap_navi
            shared_idx_last = sd.cmd_index
            serv.command = (sd.cmd_index, sd.remote_cmd, sd.remote_arg, FakeTime.t)
        for _ in range(10):                          # 20Hz x 0.5s
            FakeTime.t += 0.05
            serv._update_cmd()
        p._update_carrot_man(serv)
        p.check_model_stopping(0.0, [3.0], 0.0, 0.0, 200.0, [0.0], 1000.0)
        p._apply_ext_traffic_state(cs())

    one_packet(0, 'Red Light,0.42,0.31,0.88')
    one_packet(1, 'Red Light,0.42,0.31,0.88')

    check('到达 carrot_serv 的 arg 全程未变形',
          serv.command[2] == 'Red Light,0.42,0.31,0.88', serv.command[2])
    check('carrot_serv 判出红', serv.traffic_state == 1, serv.traffic_state)
    check('planner 叠加出 red', p.trafficState == T.red, p.trafficState)

    # 停发 2 秒：serv 保鲜超时应归 0，planner 每帧重算后应脱离 red
    for _ in range(40):
        FakeTime.t += 0.05
        serv._update_cmd()
        p._update_carrot_man(serv)
        p.check_model_stopping(0.0, [3.0], 0.0, 0.0, 200.0, [0.0], 1000.0)
        p._apply_ext_traffic_state(cs())
    check('停发 2 秒后 serv 归 0', serv.traffic_state == 0, serv.traffic_state)
    check('停发 2 秒后 planner 脱离 red', p.trafficState != T.red, p.trafficState)


# ---------------------------------------------------------------- main
# ---------------------------------------------------------------- T10
def t10_nav(ns_func):
  print('\n[T10] 导航灯位先验（位置源，绝不产生红）')
  T = ns_func['TrafficState']
  DT = 0.05
  CONF = ns_func['TL_NAV_GREEN_CONFIRM_SEC']
  NEED = max(1, int(round(CONF / DT)))

  d = tempfile.mkdtemp(prefix='navigation_light_')
  path = os.path.join(d, 'ahead.json')
  ns_func['TL_NAV_AHEAD_PATH'] = path
  FakeTime.t = 9000.0

  def put(obj):
    with open(path, 'w', encoding='utf-8') as f:
      json.dump(obj, f)

  def fresh(dist, n=1, age=0.0):
    put({'ts': FakeTime.t - age, 'dist': dist, 'n': n, 'total': 3,
         's': 100.0, 'route_m': 2000.0, 'datum': 'gcj02'})

  # --- 文件读取：正常 / 过期 / null / 缺失
  p = make_planner(ns_func)
  p.navTlReadT = 0.0
  fresh(42.0)
  p._read_nav_tl()
  check('读到前方 42m', p.navTlDist == 42.0, p.navTlDist)

  p.navTlReadT = 0.0
  fresh(42.0, age=ns_func['TL_NAV_STALE_SEC'] + 1.0)
  p._read_nav_tl()
  check('过期 -> 无先验', p.navTlDist is None, p.navTlDist)

  p.navTlReadT = 0.0
  fresh(None)
  p._read_nav_tl()
  check('dist=null（有导航但前方无灯）-> None', p.navTlDist is None, p.navTlDist)

  p.navTlReadT = 0.0
  os.remove(path)
  p._read_nav_tl()
  check('文件不存在 -> 无先验（不报错）', p.navTlDist is None, p.navTlDist)
  fresh(10.0)

  # --- 最关键的一条：导航说有灯，绝不能变成「红」
  p = make_planner(ns_func)
  p.navTlDist = 20.0            # 就在灯下
  p.trafficState = T.off
  p._apply_ext_traffic_state(cs())
  check('导航说有灯 ≠ 判红', p.trafficState == T.off, p.trafficState)

  # --- 护栏：近处有灯 + 只有一路说绿 -> 要连续确认
  p = make_planner(ns_func)
  p.navTlDist = 40.0
  p.trafficState = T.red
  p.extTrafficState = 2
  first = FakeTime.t
  p.extTrafficStateT = first
  p._apply_ext_traffic_state(cs())
  check('单源绿 + 近处有灯 -> 首帧不放行', p.trafficState == T.red, p.trafficState)
  for i in range(1, NEED):
    FakeTime.t = first + i * DT
    p.extTrafficStateT = FakeTime.t
    p._apply_ext_traffic_state(cs())
  check('未满 %.1fs 仍不放行' % CONF, p.trafficState == T.red, p.trafficState)
  FakeTime.t = first + CONF
  p._apply_ext_traffic_state(cs())
  check('只重读旧绿灯不算满时长', p.trafficState == T.red, p.trafficState)
  p.extTrafficStateT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('新观测满 %.1fs 放行' % CONF, p.trafficState == T.green, p.trafficState)

  # --- 没有先验时行为必须和改动前一模一样（零回归）
  p = make_planner(ns_func)
  p.trafficState = T.red
  p.extTrafficState = 2
  p.extTrafficStateT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('无先验 -> 单源绿立即放行（原行为不变）', p.trafficState == T.green, p.trafficState)

  # --- 灯在护栏范围外 / 双源都绿 / 用户关了融合 -> 都不护栏
  p = make_planner(ns_func)
  p.navTlDist = ns_func['TL_NAV_GUARD_M'] + 20.0
  p.trafficState = T.red
  p.extTrafficState = 2
  p.extTrafficStateT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('灯在 %.0fm 外 -> 不护栏' % ns_func['TL_NAV_GUARD_M'],
        p.trafficState == T.green, p.trafficState)

  p = make_planner(ns_func)
  p.navTlDist = 40.0
  p.trafficState = T.red
  p.extTrafficState = 2
  p.extTrafficStateT = FakeTime.t
  p.visTrafficState = 2
  p.visTrafficConf = 0.9
  p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('双源都绿 -> 不护栏（不拖起步）', p.trafficState == T.green, p.trafficState)

  p = make_planner(ns_func)
  p.tlFusionMode = 0
  p.navTlDist = 40.0
  p.trafficState = T.red
  p.extTrafficState = 2
  p.extTrafficStateT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('融合关闭(mode=0) -> 不护栏（尊重用户设置）',
        p.trafficState == T.green, p.trafficState)

  # --- 盲区诊断：导航说有灯、视觉沉默 -> 计时累积；看见了 -> 清零
  p = make_planner(ns_func)
  p.navTlDist = 30.0
  for _ in range(int(1.0 / DT)):
    p._apply_ext_traffic_state(cs())
  check('导航有灯但视觉沉默 -> 盲区计时累积', p.navBlindT > 0.9, p.navBlindT)

  p.visTrafficState = 2
  p.visTrafficConf = 0.9
  p.visTrafficT = FakeTime.t
  p._apply_ext_traffic_state(cs())
  check('视觉看见了 -> 盲区计时清零', p.navBlindT == 0.0, p.navBlindT)

  p = make_planner(ns_func)
  p.navTlDist = None
  for _ in range(10):
    p._apply_ext_traffic_state(cs())
  check('没有先验 -> 不做盲区诊断', p.navBlindT == 0.0, p.navBlindT)


def main():
    try:
        ns_serv, ns_func, ns_navi = build()
    except Exception:
        traceback.print_exc()
        print('!! 抽取真代码失败')
        return 2

    # 源码级断言：7705 白名单和 _update_command 都必须放 DETECT
    nav_src = open(NAVI, encoding='utf-8').read()
    check('7705 命令白名单含 DETECT',
          '("TURN", "OVERTAKE", "LANECHANGE", "DETECT")' in nav_src,
          '未找到含 DETECT 的白名单元组')

    # 留证必须三个入口都挂上，否则「App 到底发没发 DETECT」还是答不了
    serv_src = open(SERV, encoding='utf-8').read()
    check('4211 入口有命令留证', "record_packet('amap4211'" in nav_src)
    check('7705 入口有命令留证', "record_packet('amap7705'" in nav_src)
    check('7706 入口有命令留证', "record_packet('cman7706'" in serv_src)

    t1_colors(ns_serv)
    t2_detect(ns_serv)
    t3_hold(ns_serv)
    t4_state(ns_serv)
    t5_debounce(ns_func)
    t6_ext(ns_func)
    t7_entry(ns_navi)
    t8_e2e(ns_serv, ns_func)
    t9_fullchain(ns_serv, ns_func, ns_navi)
    t10_nav(ns_func)

    print('\n%d 项检查，%d 通过，%d 失败' % (PASS + len(FAIL), PASS, len(FAIL)))
    if FAIL:
        for f in FAIL:
            print('  - %s' % f)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
