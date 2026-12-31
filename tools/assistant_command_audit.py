#!/usr/bin/env python3
"""App 命令留证复盘：一条命令回答「App 到底发没发 DETECT」。

配套 selfdrive/experience/assistant/command_audit.py（三个入口都会往 /tmp/op_command_audit/cmds.jsonl
追加）。上车跑一段后：

    python3 -m tools.assistant_command_audit --report
    python3 -m tools.assistant_command_audit --tail 30
    python3 -m tools.assistant_command_audit --selftest

报告要能把三种「红绿灯不动」的原因分开，因为修法完全不同：
  A. 一条命令都没有        -> App 没连上 OP
  B. 有心跳无 DETECT      -> App 在线但没下发（App 侧没开红绿灯，或字段名不同）
  C. 有 DETECT 但颜色/坐标离谱 -> OP 侧融合或坐标问题
不谈这个，上车就只能靠猜。
"""
from opendbc.feature_compat import environment_value
import argparse
import datetime as dt
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DEFAULT_DIR = environment_value('OP_COMMAND_AUDIT_DIR', os.environ) or '/tmp/op_command_audit'

COLOR_ALIASES = {
  'red': 'red', 'red light': 'red', 'redlight': 'red', '红灯': 'red',
  'green': 'green', 'green light': 'green', 'greenlight': 'green', '绿灯': 'green',
  'yellow': 'yellow', 'yellow light': 'yellow', '黄灯': 'yellow',
  'left turn': 'left', 'left': 'left', '左转': 'left',
  'none': 'none', '': 'none',
}


def norm_color(s):
  return COLOR_ALIASES.get(str(s).strip().lower(), str(s).strip().lower() or 'none')


def read_rows(path):
  """读 JSONL，坏行跳过（掉电会留半行）。"""
  rows = []
  try:
    with open(path, encoding='utf-8', errors='ignore') as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        try:
          obj = json.loads(line)
        except ValueError:
          continue
        if isinstance(obj, dict) and 't' in obj:
          rows.append(obj)
  except OSError:
    pass
  rows.sort(key=lambda r: r['t'])
  return rows


def _dw(text):
  """终端显示宽度：中日韩字符占 2 列，否则 %-10s 会歪。"""
  import unicodedata
  return sum(2 if unicodedata.east_asian_width(c) in ('W', 'F') else 1
             for c in str(text))


def _pad(text, width):
  text = str(text)
  return text + ' ' * max(0, width - _dw(text))


def _pct(vals, q):
  if not vals:
    return 0.0
  v = sorted(vals)
  i = min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))
  return float(v[i])


def _mono(by_src):
  """每个入口内部 index 是否严格递增（去重后）。None = 样本不足。"""
  seen = False
  for v in by_src.values():
    if len(v) > 1:
      seen = True
      if v != sorted(set(v)):
        return False
  return True if seen else None


def _agg_key(r):
  """与 cmd_audit._dedupe_key 对齐：DETECT 按颜色分段，其余按整串。"""
  src = str(r.get('src', '?'))
  cmd = str(r.get('cmd', '')).upper()
  arg = str(r.get('arg', ''))
  if cmd == 'DETECT':
    return (src, cmd, norm_color(arg.split(',')[0] if arg else ''))
  return (src, cmd, arg)


def delta_rows(rows):
  """把「累计 n」还原成「本段增量 _d」。

  进程被杀时最后一段没写出来，所以总量会略少于真实；但不会像按增量写那样
  在两次落盘之间整段丢失。
  """
  prev = {}
  out = []
  for r in rows:
    k = _agg_key(r)
    cum = int(r.get('n') or 1)
    base = prev.get(k, 0)
    d = cum - base if cum > base else 1
    prev[k] = max(base, cum)
    rr = dict(r)
    rr['_d'] = d
    out.append(rr)
  return out


def summarize(rows):
  """把留证行聚成结论。返回纯 dict，渲染与断言都基于它。"""
  out = {'rows': len(rows), 'by_src': {}, 'detect': None, 'unknown': {},
         'span': None, 'verdict': ''}
  if not rows:
    out['verdict'] = 'no_packets'
    return out

  rows = delta_rows(rows)
  t0, t1 = rows[0]['t'], rows[-1]['t']
  out['span'] = (t0, t1)

  per = {}
  for r in rows:
    src = str(r.get('src', '?'))
    cmd = str(r.get('cmd', '')).upper() or '(心跳)'
    key = (src, cmd)
    d = per.setdefault(key, {'n': 0, 'first': r['t'], 'last': r['t'], 'unknown': 0})
    d['n'] += r['_d']
    d['last'] = max(d['last'], r['t'])
    if r.get('unknown'):
      d['unknown'] += 1
  out['by_src'] = per

  # ---- DETECT 明细
  det = [r for r in rows if str(r.get('cmd', '')).upper() == 'DETECT']
  if det:
    colors, confs, ips = {}, [], set()
    idxs_by_src = {}
    npkt = 0
    for r in det:
      w = r['_d']
      npkt += w
      parts = [p.strip() for p in str(r.get('arg', '')).split(',')]
      c = norm_color(parts[0] if parts else '')
      colors[c] = colors.get(c, 0) + w
      if len(parts) >= 4:
        try:
          confs.extend([float(parts[3])] * min(w, 20))   # 权重化，别把列表撑爆
        except ValueError:
          pass
      if r.get('index') is not None:
        try:
          idxs_by_src.setdefault(str(r.get('src', '?')), []).append(int(r['index']))
        except (TypeError, ValueError):
          pass
      if r.get('ip'):
        ips.add(str(r['ip']))
    span = max(1e-6, (det[-1]['t'] - det[0]['t']))
    out['detect'] = {
      'packets': npkt,
      'first': det[0]['t'], 'last': det[-1]['t'],
      'rate_hz': round(npkt / span, 2) if len(det) > 1 and span > 1.0 else None,
      'colors': colors,
      'conf_med': round(_pct(confs, 0.5), 2),
      'conf_p10': round(_pct(confs, 0.1), 2),
      'conf_p90': round(_pct(confs, 0.9), 2),
      # 分入口判：DETECT 可能同时来自 4211 和 7706，混在一起比较必然「乱序」
      'index_monotonic': _mono(idxs_by_src),
      'index_flat': [k for k, v in idxs_by_src.items()
                     if len(v) > 1 and v != sorted(set(v))],
      'index_n': sum(len(v) for v in idxs_by_src.values()),
      'ips': sorted(ips),
    }

  # ---- 未知命令
  unk = {}
  for r in rows:
    if r.get('unknown'):
      k = str(r.get('cmd', ''))
      unk.setdefault(k, {'n': 0, 'sample': r.get('raw', '')})
      unk[k]['n'] += r['_d']
  out['unknown'] = unk

  # ---- 结论：三种「红绿灯不动」分得开才有用
  hb = sum(d['n'] for (s, c), d in per.items() if c == '(心跳)')
  total = sum(d['n'] for d in per.values())
  if not out['detect']:
    if total <= 0:
      out['verdict'] = 'no_packets'
    elif unk:
      out['verdict'] = 'unknown_cmd_only'
    elif hb >= total * 0.99:
      out['verdict'] = 'heartbeat_only'
    else:
      out['verdict'] = 'cmds_no_detect'
  elif out['detect']['colors'].get('red', 0) == 0 and \
          out['detect']['colors'].get('green', 0) == 0:
    out['verdict'] = 'detect_but_no_color'
  else:
    out['verdict'] = 'detect_ok'
  return out


VERDICT_TEXT = {
  'no_packets': [
    '✗ 一条 App 报文都没有。',
    '  -> App 没连上 OP（同一 WiFi？App 里设备 IP 对不对？4211 是否被防火墙挡）',
    '  -> 这份留证是空的，任何红绿灯结论都不能下。'],
  'unknown_cmd_only': [
    '✗ 收到了命令，但一个都不认识（见上面「未知命令」）。',
    '  -> App 用的字段名和 OP 的解析不一致，这基本就是「红绿灯不生效」的第一因。',
    '  -> 把 sample 原文贴出来，按它改白名单即可，不用再猜。'],
  'heartbeat_only': [
    '✗ App 在线，但一条业务命令都没发（全是心跳）。',
    '  -> App 侧没开启红绿灯识别 / 没开启下发，不是 OP 侧的问题。',
    '  -> OP 的白名单和解析根本没机会执行，改 OP 无用。'],
  'cmds_no_detect': [
    '✗ 收到变道类命令，但没有 DETECT。',
    '  -> App 在正常通信（链路 OK），只是没发红绿灯结果。',
    '  -> 大概率是 App 里「红绿灯识别」没打开；也可能手机相机没权限。'],
  'detect_but_no_color': [
    '△ DETECT 有包，但颜色全是 none/未知。',
    '  -> App 识别到灯了但没给颜色（或格式不是 "颜色,x,y,cnf"）。',
    '  -> 看下面颜色分布里那个陌生取值，按它补 normalize_traffic_color。'],
  'detect_ok': [
    '✓ App 在正常发 DETECT，链路是通的。',
    '  -> 若实车仍不停车，问题在下游：TrafficLightFusionMode / 坐标是否落在画面内 / 保鲜窗口。',
    '  -> 可直接对照 /tmp/op_traffic_light_audit 的视觉留证，看两路是否对得上。'],
}


def render(s):
  L = []
  L.append('=' * 66)
  L.append('App 命令留证复盘')
  L.append('=' * 66)
  if not s['rows']:
    L.append('没有读到任何记录（文件不存在或为空）。')
    for line in VERDICT_TEXT['no_packets']:
      L.append(line)
    return '\n'.join(L)

  t0, t1 = s['span']
  fmt = lambda t: dt.datetime.fromtimestamp(t).strftime('%m-%d %H:%M:%S')
  L.append('记录 %d 行，覆盖 %s ~ %s（%s）'
           % (s['rows'], fmt(t0), fmt(t1), _dur(t1 - t0)))
  L.append('')
  L.append('-- 入口 × 命令 --')
  L.append('%s %s %6s  %s %s' % (_pad('入口', 10), _pad('命令', 12), '包数',
                                 _pad('首次', 9), _pad('末次', 9)))
  for (src, cmd), d in sorted(s['by_src'].items(),
                              key=lambda kv: (-kv[1]['n'], kv[0])):
    L.append('%s %s %6d  %s %s'
             % (_pad(src, 10), _pad(cmd, 12), d['n'],
                _pad(fmt(d['first'])[6:], 9), _pad(fmt(d['last'])[6:], 9)))

  if s['detect']:
    d = s['detect']
    L.append('')
    L.append('-- DETECT 明细 --')
    L.append('  包数 ≥%d   频率 %s   中位置信度 %.2f (p10 %.2f / p90 %.2f)'
             % (d['packets'],
                ('%.2f Hz' % d['rate_hz']) if d['rate_hz'] else '单包',
                d['conf_med'], d['conf_p10'], d['conf_p90']))
    L.append('  颜色   ' + '  '.join('%s=%d' % (k, v)
                                     for k, v in sorted(d['colors'].items(), key=lambda x: -x[1])))
    if d['index_monotonic'] is False:
      L.append('  index  有重复（%s）→ 已由 feature history 强制单调，不影响判决'
               % ', '.join(d.get('index_flat') or ['?']))
    elif d['index_monotonic'] is True:
      L.append('  index  单调递增')
    if d['ips']:
      L.append('  来源   ' + ', '.join(d['ips']))

  L.append('')
  L.append('-- 未知命令 --')
  if s['unknown']:
    for k, v in sorted(s['unknown'].items(), key=lambda kv: -kv[1]['n']):
      L.append('  %-16s ×%-4d  %s' % (k, v['n'], str(v['sample'])[:120]))
  else:
    L.append('  （无）')

  L.append('')
  L.append('-- 结论 --')
  for line in VERDICT_TEXT.get(s['verdict'], ['?']):
    L.append(line)
  return '\n'.join(L)


def _dur(sec):
  sec = int(max(0, sec))
  if sec < 60:
    return '%d 秒' % sec
  if sec < 3600:
    return '%d 分 %d 秒' % (sec // 60, sec % 60)
  return '%d 时 %d 分' % (sec // 3600, sec % 3600 // 60)


def report(path):
  rows = read_rows(path)
  s = summarize(rows)
  print(render(s))
  print('')
  print('文件 %s' % path)
  try:
    print('大小 %.1f KB' % (os.path.getsize(path) / 1024.0))
  except OSError:
    pass
  return s


# ---------------------------------------------------------------- 自测

def selftest():
  """验证留证本身的三个性质：不刷盘、未知命令留原文、结论分得开。"""
  import tempfile
  tmp = tempfile.mkdtemp(prefix='cmdaud_')
  os.environ['OP_COMMAND_AUDIT_DIR'] = tmp
  from openpilot.selfdrive.experience.assistant import command_audit as cmd_audit
  cmd_audit.AUDIT_DIR = tmp
  cmd_audit.AUDIT_FILE = os.path.join(tmp, 'cmds.jsonl')
  cmd_audit._st['ready'] = None
  cmd_audit._st['last'] = {}
  cmd_audit._st['n'] = 0

  fails = []

  def ck(name, cond, detail=''):
    if cond:
      print('  PASS %s' % name)
    else:
      fails.append(name)
      print('  FAIL %s  %s' % (name, detail))

  class T:
    v = 1000.0

    @classmethod
    def time(cls):
      return cls.v

  real_time = cmd_audit.time
  cmd_audit.time = T

  print('[A1] 去重：2Hz 心跳不能刷盘')
  for i in range(40):
    T.v += 0.5
    cmd_audit.record('amap4211', '', '', index=i, ip='1.2.3.4')
  rows = read_rows(cmd_audit.AUDIT_FILE)
  ck('40 包 20 秒 -> 行数远少于包数', 2 <= len(rows) <= 6, '%d 行' % len(rows))
  s1 = summarize(rows)
  got = s1['by_src'].get(('amap4211', '(心跳)'), {}).get('n')
  # 尾部最多丢 FLUSH_EVERY-1 包（进程被杀时最后一段没写出来），这是设计取舍
  ck('计数基本没丢（≥ 40-9）', got is not None and got >= 31, got)

  print('\n[A2] 未知命令保留原文')
  ok = cmd_audit.record_packet('amap7705', {'cmd': 'TRAFFIC_LIGHT', 'arg': 'red',
                                            'index': 3}, '5.6.7.8')
  ck('未知命令被落盘', bool(ok))
  rows = read_rows(cmd_audit.AUDIT_FILE)
  u = [r for r in rows if r.get('unknown')]
  ck('标了 unknown', len(u) == 1, len(u))
  ck('原文可回溯', u and 'TRAFFIC_LIGHT' in str(u[0].get('raw', '')), u)

  print('\n[A3] DETECT 聚合与结论')
  for i in range(24):
    T.v += 0.5
    cmd_audit.record('amap4211', 'DETECT', 'Red Light,0.5,0.3,%.2f' % (0.8 + i * 0.01),
                     index=100 + i, ip='1.2.3.4')
  cmd_audit.record('amap4211', 'DETECT', 'Green Light,0.5,0.3,0.9', index=200, ip='1.2.3.4')
  s = summarize(read_rows(cmd_audit.AUDIT_FILE))
  ck('结论 detect_ok', s['verdict'] == 'detect_ok', s['verdict'])
  ck('包数统计', s['detect'] and s['detect']['packets'] >= 22,
     s['detect'] and s['detect']['packets'])
  ck('颜色分布', s['detect']['colors'].get('red', 0) >= 20 and
     s['detect']['colors'].get('green', 0) == 1, s['detect']['colors'])
  ck('频率算得出', s['detect']['rate_hz'] is not None, s['detect']['rate_hz'])

  print('\n[A4] 只有心跳 -> 不能误报成「App 在发命令」')
  os.environ['OP_COMMAND_AUDIT_DIR'] = os.path.join(tmp, 'hb')
  cmd_audit.AUDIT_DIR = os.environ['OP_COMMAND_AUDIT_DIR']
  cmd_audit.AUDIT_FILE = os.path.join(cmd_audit.AUDIT_DIR, 'cmds.jsonl')
  cmd_audit._st['ready'] = None
  cmd_audit._st['last'] = {}
  cmd_audit._st['n'] = 0
  for _ in range(20):
    T.v += 0.5
    cmd_audit.record('amap4211', '', '', index=1, ip='1.2.3.4')
  s = summarize(read_rows(cmd_audit.AUDIT_FILE))
  ck('判为 heartbeat_only', s['verdict'] == 'heartbeat_only', s['verdict'])
  ck('没有被当成 DETECT', s['detect'] is None)

  print('\n[A5] 空目录不炸')
  s = summarize(read_rows(os.path.join(tmp, 'nope', 'none.jsonl')))
  ck('rows=0', s['rows'] == 0, s['rows'])
  ck('结论 no_packets', s['verdict'] == 'no_packets', s['verdict'])
  ck('渲染不抛异常', '没有读到任何记录' in render(s))

  print('\n[A6] 坏行跳过（掉电留半行）')
  p = os.path.join(tmp, 'broken.jsonl')
  with open(p, 'w', encoding='utf-8') as f:
    f.write('{"t":1,"src":"x","cmd":"DETECT","arg":"Red Light,1,2,0.9","n":1}\n')
    f.write('{"t":2,"src":"x","cmd":"DET\n')
  ck('只留完整行', len(read_rows(p)) == 1, len(read_rows(p)))

  cmd_audit.time = real_time
  print('')
  if fails:
    print('%d 项失败: %s' % (len(fails), fails))
    return 1
  print('全部通过')
  return 0


def main():
  ap = argparse.ArgumentParser(description='App 命令留证复盘')
  ap.add_argument('--report', nargs='?', const=DEFAULT_DIR, default=None,
                  help='分析留证文件（默认 /tmp/op_command_audit）')
  ap.add_argument('--file', default='', help='直接指定 jsonl')
  ap.add_argument('--tail', type=int, default=0, help='打印最后 N 条原始记录')
  ap.add_argument('--json', action='store_true', help='报告以 JSON 输出')
  ap.add_argument('--selftest', action='store_true')
  a = ap.parse_args()

  if a.selftest:
    return selftest()

  path = a.file or (os.path.join(a.report, 'cmds.jsonl') if a.report else
                    os.path.join(DEFAULT_DIR, 'cmds.jsonl'))
  if a.tail:
    rows = read_rows(path)
    for r in rows[-a.tail:]:
      print(json.dumps(r, ensure_ascii=False))
    return 0 if rows else 2

  s = report(path)
  if a.json:
    print(json.dumps(s, ensure_ascii=False, default=str, indent=2))
  return 0 if s['rows'] else 2


if __name__ == '__main__':
  sys.exit(main())
