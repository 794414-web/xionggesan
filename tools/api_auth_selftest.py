#!/usr/bin/env python3
"""安全加固自测：/api/tools 的口令门禁 + 时间同步的输入校验。

两处都是「上游继承来的、同网段即可触发」的真实风险：
  * POST /api/tools 只判私有网段就能 git reset --hard / checkout -f / 删录像
  * {"timezone": ...} 直接拼进 sudo timedatectl，同网段伪造一个包即 root 命令注入

本脚本不连车、不起服务，只测纯函数与源码形态：
  S1  private_peer       RFC1918 判定边界
  S2  口令门禁           未设/过短/正确/错误/只读/非私网
  S3  口令不外泄         error 文本里不出现口令本身
  S4  时区白名单         合法通过、穿越/元字符/不存在/软链出根 一律拒绝
  S5  时间戳范围         2000..2100，非法输入不抛异常
  S6  源码形态          不再出现 shell=True / os.system 拼时区 / 裸网段判断

用法：python tools/api_auth_selftest.py
退出码 0 = 全通过。
"""
import ast
import os
import re
import sys
import tempfile
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
AUTH = os.path.join(ROOT, 'selfdrive', 'carrot', 'api_auth.py')
SERV = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_serv.py')
SERVER = os.path.join(ROOT, 'selfdrive', 'carrot', 'carrot_server.py')

PASS = 0
FAIL = []


def check(name, cond, detail=''):
  global PASS
  if cond:
    PASS += 1
  else:
    FAIL.append(name + ((' :: ' + str(detail)) if detail else ''))


# --------------------------------------------------------------------------
# 加载
# --------------------------------------------------------------------------
def load_module(path):
  """api_auth 只依赖 stdlib，直接按文件路径加载。"""
  import importlib.util
  spec = importlib.util.spec_from_file_location('api_auth_under_test', path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


_EXTRA_NAMES = ('_TZ_RE', '_TZ_ROOT', '_MIN_EPOCH', '_MAX_EPOCH')


def load_time_helpers(path):
  """carrot_serv 依赖 cereal/opendbc，太重；只抽时间校验那几个定义。"""
  src = open(path, encoding='utf-8').read()
  tree = ast.parse(src)
  keep = []
  for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in ('_safe_timezone', '_safe_epoch'):
      keep.append(node)
    elif isinstance(node, ast.Assign):
      targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
      if targets & set(_EXTRA_NAMES):
        keep.append(node)
  module = ast.Module(body=keep, type_ignores=[])
  ast.fix_missing_locations(module)
  ns = {'re': re, 'os': os, '__name__': 'carrot_serv_time'}
  exec(compile(module, path, 'exec'), ns)
  return ns, src


class FakeParams:
  def __init__(self, value):
    self.value = value

  def get(self, _key):
    if isinstance(self.value, Exception):
      raise self.value
    return self.value


class FakeRequest:
  def __init__(self, remote='192.168.1.5', headers=None, query=None):
    self.remote = remote
    self.headers = headers or {}
    self.query = query or {}


# --------------------------------------------------------------------------
# S1 private_peer
# --------------------------------------------------------------------------
def s1_private_peer(auth):
  yes = ['10.0.0.1', '10.255.255.254', '192.168.1.5', '192.168.199.3',
         '172.16.0.1', '172.20.5.5', '172.31.255.255',
         '127.0.0.1', '::1', '::ffff:192.168.1.7', 'localhost']
  no = ['8.8.8.8', '172.15.0.1', '172.32.0.1', '1.1.1.1',
        '', None, 'not-an-ip', '192.168.1', '192.168.1.1.1', '10.0.0.256',
        '0.0.0.0', '255.255.255.255']
  for ip in yes:
    check('S1 私网应通过 %r' % ip, auth.private_peer(ip) is True, ip)
  for ip in no:
    check('S1 非私网应拒绝 %r' % ip, auth.private_peer(ip) is False, ip)


# --------------------------------------------------------------------------
# S2/S3 口令门禁
# --------------------------------------------------------------------------
def decide(auth, params, action, request):
  return auth.authorize(request, params, action)


def s2_token_gate(auth):
  good = 'a' * 16
  short = 'abcd'
  no_token = FakeParams(None)
  has_token = FakeParams(good)
  short_token = FakeParams(short)
  broken = FakeParams(RuntimeError('param store gone'))
  peer = FakeRequest()

  # 未设口令：破坏性全拒，日常放行
  for action in sorted(auth.PROTECTED_ACTIONS):
    got = decide(auth, no_token, action, peer)
    check('S2 未设口令拒绝 %s' % action, got is not None and got[0] == 403, got)
  check('S2 敏感动作已纳入保护',
        set(auth.SENSITIVE_ACTIONS) <= set(auth.PROTECTED_ACTIONS), auth.SENSITIVE_ACTIONS)
  for action in ('backup_settings', 'params_restore', 'shell_cmd', 'reboot'):
    check('S2 敏感动作受保护 %s' % action, action in auth.PROTECTED_ACTIONS)
  check('S2 未设口令放行 git_pull', decide(auth, no_token, 'git_pull', peer) is None)
  check('S2 未设口令放行 git_branch_list', decide(auth, no_token, 'git_branch_list', peer) is None)

  # 口令过短：按未设处理
  got = decide(auth, short_token, 'git_reset', peer)
  check('S2 过短口令拒绝 git_reset', got is not None and got[0] == 403, got)
  got = decide(auth, short_token, 'git_reset', FakeRequest(headers={'X-Carrot-Token': short}))
  check('S2 过短口令即使带对也不放行', got is not None and got[0] == 403, got)

  # 已设口令：必须带对
  got = decide(auth, has_token, 'git_reset', peer)
  check('S2 已设口令但未带 -> 401', got is not None and got[0] == 401, got)
  check('S2 已设口令带对 -> 放行',
        decide(auth, has_token, 'git_reset', FakeRequest(headers={'X-Carrot-Token': good})) is None)
  got = decide(auth, has_token, 'git_reset', FakeRequest(headers={'X-Carrot-Token': 'b' * 16}))
  check('S2 已设口令带错 -> 401', got is not None and got[0] == 401, got)
  check('S2 query 口令同样接受',
        decide(auth, has_token, 'delete_all_logs', FakeRequest(query={'token': good})) is None)
  check('S2 已设口令放行 git_pull',
        decide(auth, has_token, 'git_pull', FakeRequest(headers={'X-Carrot-Token': good})) is None)

  # 非私网一律拒绝，哪怕带对口令
  got = decide(auth, has_token, 'git_reset', FakeRequest(remote='8.8.8.8', headers={'X-Carrot-Token': good}))
  check('S2 非私网带对口令仍拒', got is not None and got[0] == 403, got)
  got = decide(auth, no_token, 'git_pull', FakeRequest(remote='8.8.8.8'))
  check('S2 非私网连 git_pull 也拒', got is not None and got[0] == 403, got)

  # Params 读不出来 -> 当作未设
  got = decide(auth, broken, 'git_reset', peer)
  check('S2 Params 异常按未设处理', got is not None and got[0] == 403, got)
  check('S2 Params 异常时 git_pull 仍放行', decide(auth, broken, 'git_pull', peer) is None)
  check('S2 read_token 异常返回空串', auth.read_token(broken) == '')

  # bytes 形式的 Param
  check('S2 bytes 口令可读', auth.read_token(FakeParams(good.encode())) == good)


def s3_no_leak(auth):
  good = 'Zq7' * 5 + 'x'
  got = decide(auth, FakeParams(good), 'git_reset', FakeRequest(headers={'X-Carrot-Token': 'wrong'}))
  text = ' '.join(str(v) for v in got) if got else ''
  check('S3 错误信息不含真实口令', good not in text, text)
  status = auth.token_status(FakeParams(good))
  check('S3 状态接口不返回口令值', good not in str(status), status)
  check('S3 状态接口报告已配置', status.get('configured') is True, status)
  check('S3 空口令状态为未配置', auth.token_status(FakeParams('')).get('configured') is False)


# --------------------------------------------------------------------------
# S4 时区白名单
# --------------------------------------------------------------------------
def s4_timezone(ns, tmpdir):
  ns['_TZ_ROOT'] = tmpdir
  os.makedirs(os.path.join(tmpdir, 'Asia'), exist_ok=True)
  for name in ('Asia/Shanghai', 'Asia/Seoul', 'UTC'):
    with open(os.path.join(tmpdir, name), 'w') as fp:
      fp.write('stub')
  check('S4 合法时区通过', ns['_safe_timezone']('Asia/Shanghai') is not None)
  check('S4 合法时区(UTC)通过', ns['_safe_timezone']('UTC') is not None)
  check('S4 前后空格容忍', ns['_safe_timezone'](' Asia/Shanghai ') is not None)
  check('S4 末尾换行被 strip 后合法', ns['_safe_timezone']('Asia/Shanghai\n') is not None)

  for bad, why in [
    ('../../etc/passwd', '路径穿越'),
    ('Asia/../../etc/passwd', '穿越'),
    ('Asia/../../..', '上跳'),
    ('/etc/passwd', '绝对路径'),
    ('Asia; rm -rf /', '命令分隔'),
    ('$(id)', '命令替换'),
    ('`id`', '反引号'),
    ('Asia/Shanghai\nid', '换行后接命令'),
    ('Asia Shanghai', '空格'),
    ('', '空串'),
    (None, 'None'),
    (123, '非字符串'),
    ('Asia/Nowhere', '不存在的时区'),
    ('a' * 200, '超长'),
  ]:
    check('S4 拒绝时区 %r(%s)' % (bad, why), ns['_safe_timezone'](bad) is None, bad)

  # 软链跳到根外必须拒
  outside = os.path.join(os.path.dirname(tmpdir), 'outside_tz_file')
  with open(outside, 'w') as fp:
    fp.write('x')
  link = os.path.join(tmpdir, 'Asia', 'Escape')
  try:
    if os.path.lexists(link):
      os.remove(link)
    os.symlink(outside, link)
    check('S4 拒绝软链出根', ns['_safe_timezone']('Asia/Escape') is None)
  except (OSError, NotImplementedError):
    pass
  finally:
    try:
      os.remove(outside)
    except OSError:
      pass


# --------------------------------------------------------------------------
# S5 时间戳
# --------------------------------------------------------------------------
def s5_epoch(ns):
  check('S5 正常时间戳通过', ns['_safe_epoch'](1700000000) == 1700000000)
  check('S5 字符串数字通过', ns['_safe_epoch']('1700000000') == 1700000000)
  for bad in (0, -1, 946684799, 4102444801, 'abc', None, float('nan'), 1e20):
    check('S5 拒绝时间戳 %r' % (bad,), ns['_safe_epoch'](bad) is None, bad)


# --------------------------------------------------------------------------
# S6 源码形态（防回归）
# --------------------------------------------------------------------------
def s6_source(src_serv, src_server):
  check('S6 不再有 os.system 拼时区', "os.system(f\"sudo timedatectl" not in src_serv)
  check('S6 不再有 date -s 的 shell=True', "date -s '" not in src_serv)
  check('S6 _update_system_time 不再 import os.system 路径',
        'timedatectl", "set-timezone"' in src_serv, '未找到列表参数形式')
  check('S6 set_time 使用白名单', 'zoneinfo_path = _safe_timezone(timezone)' in src_serv)

  tree = ast.parse(src_server)
  body = None
  for node in ast.walk(tree):
    if isinstance(node, ast.AsyncFunctionDef) and node.name == 'api_tools':
      body = ast.get_source_segment(src_server, node) or ''
      break
  check('S6 api_tools 存在', bool(body))
  if body:
    check('S6 api_tools 走 authorize_tools', 'authorize_tools(' in body)
    check('S6 api_tools 不再裸判网段', 'startswith("192.168.")' not in body)
    check('S6 api_tools 不再自己拼 forbidden', 'error": "forbidden"' not in body)


# --------------------------------------------------------------------------
def main():
  try:
    auth = load_module(AUTH)
    ns, src_serv = load_time_helpers(SERV)
    src_server = open(SERVER, encoding='utf-8').read()

    s1_private_peer(auth)
    s2_token_gate(auth)
    s3_no_leak(auth)
    with tempfile.TemporaryDirectory() as tmpdir:
      s4_timezone(ns, tmpdir)
    s5_epoch(ns)
    s6_source(src_serv, src_server)
  except Exception:
    traceback.print_exc()
    print('\n异常中断')
    return 2

  print('\n' + '=' * 62)
  total = PASS + len(FAIL)
  print('%d 项检查，%d 通过，%d 失败' % (total, PASS, len(FAIL)))
  if FAIL:
    for f in FAIL:
      print('  FAIL: %s' % f)
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main())
