"""Fail-closed compatibility response for the retired 7710 remote command API."""
import json

MAX_REQUEST_BYTES = 4096


def reject_7710_request(message):
  """Return a bounded generic rejection; never reflect or execute client data."""
  if not isinstance(message, (bytes, bytearray)):
    error = 'invalid_request'
  elif len(message) > MAX_REQUEST_BYTES:
    error = 'request_too_large'
  else:
    try:
      payload = json.loads(bytes(message).decode('utf-8'))
      error = 'remote_commands_disabled' if isinstance(payload, dict) else 'invalid_request'
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
      error = 'invalid_request'
  return json.dumps({'ok': False, 'error': error}, separators=(',', ':')).encode('utf-8')
