"""Operator token for local-tool actions serviced by carrot_server (port 7000).

`POST /api/tools` can rewrite the git checkout (`reset --hard`, `checkout -f`,
`branch -D`) and bulk-delete recorded routes. Its only historical gate was
"the peer address looks private", which every device on the same Wi-Fi/hotspot
satisfies, so the gate protected nothing.

Policy (fail closed, never fail open):

  * the peer must still be loopback or RFC1918 -- unchanged baseline
  * token unset  -> destructive actions are REFUSED, conveniences still work
  * token set    -> every non-read-only action must present it
  * a token shorter than MIN_TOKEN_LEN counts as not configured for destructive
    actions, because it would not survive one guess
  * comparison is constant time and the token is never echoed back

The token is a Param (`CarrotApiToken`) so it survives reboots and can be
rotated from the settings page without touching code. An unreadable Param is
treated as "no token", never as "authorised" -- the same rule zoompilot applies
to SignalAssistMode (`read_mode` returns 0 on any exception).
"""
from __future__ import annotations

import hmac

TOKEN_PARAM = 'CarrotApiToken'
TOKEN_HEADER = 'X-Carrot-Token'
MIN_TOKEN_LEN = 8

# Actions that can destroy local state. These require a token even though the
# peer is private: a lost checkout or a wiped realdata is not recoverable by
# re-running the action.
DESTRUCTIVE_ACTIONS = frozenset({
  'git_reset',
  'git_checkout',
  'git_sync',
  'delete_all_videos',
  'delete_all_logs',
})

# Actions that leak or rewrite state wholesale rather than destroying files:
# `backup_settings` exports every Param (including the token itself), and
# `params_restore` writes every Param back, which can undo this hardening.
SENSITIVE_ACTIONS = frozenset({
  'backup_settings',
  'params_restore',
  'shell_cmd',
  'reboot',
})

PROTECTED_ACTIONS = DESTRUCTIVE_ACTIONS | SENSITIVE_ACTIONS

# Actions that only read. Allowed from a private peer with no token.
READ_ONLY_ACTIONS = frozenset({
  'git_branch_list',
})


def private_peer(remote: str) -> bool:
  """Loopback or RFC1918 IPv4. Anything unparsable is not private."""
  ip = (remote or '').strip()
  if ip.startswith('::ffff:'):
    ip = ip[len('::ffff:'):]
  if ip in ('127.0.0.1', '::1', 'localhost'):
    return True
  parts = ip.split('.')
  if len(parts) != 4:
    return False
  try:
    a, b, _c, _d = (int(p) for p in parts)
  except ValueError:
    return False
  if not all(0 <= v <= 255 for v in (a, b, _c, _d)):
    return False
  if a == 10 or a == 127:
    return True
  if a == 192 and b == 168:
    return True
  if a == 172 and 16 <= b <= 31:
    return True
  return False


def read_token(params) -> str:
  """Current operator token, or '' when unset/unreadable."""
  if params is None:
    return ''
  try:
    value = params.get(TOKEN_PARAM)
  except Exception:
    return ''
  if value is None:
    return ''
  if isinstance(value, (bytes, bytearray)):
    try:
      value = bytes(value).decode('utf-8', 'ignore')
    except Exception:
      return ''
  return str(value).strip()


def _supplied_token(request) -> str:
  try:
    value = request.headers.get(TOKEN_HEADER, '') or ''
  except Exception:
    value = ''
  if not value:
    try:
      value = request.query.get('token', '') or ''
    except Exception:
      value = ''
  return str(value).strip()


def authorize(request, params, action: str):
  """Return None when allowed, else (http_status, message)."""
  if not private_peer(getattr(request, 'remote', '') or ''):
    return 403, 'forbidden'

  if action in READ_ONLY_ACTIONS:
    return None

  token = read_token(params)
  configured = len(token) >= MIN_TOKEN_LEN

  if not configured:
    if action in PROTECTED_ACTIONS:
      reason = 'unset' if not token else 'too short (min %d)' % MIN_TOKEN_LEN
      return 403, ('%s refused: %s is %s; set a token in Settings > Tools'
                   % (action, TOKEN_PARAM, reason))
    return None

  supplied = _supplied_token(request)
  if not supplied or not hmac.compare_digest(supplied, token):
    return 401, 'missing or wrong %s header' % TOKEN_HEADER
  return None


def token_status(params) -> dict:
  """Non-secret description of the current token state, for the settings page."""
  token = read_token(params)
  return {
    'configured': len(token) >= MIN_TOKEN_LEN,
    'min_length': MIN_TOKEN_LEN,
    'header': TOKEN_HEADER,
    'protected_actions': sorted(PROTECTED_ACTIONS),
    'destructive_actions': sorted(DESTRUCTIVE_ACTIONS),
  }
