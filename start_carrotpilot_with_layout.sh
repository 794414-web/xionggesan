#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")" && pwd -P)
source "$ROOT/tools/op_service.sh"
check_op_service "$ROOT" || { echo "当前目录与正式服务或运行实例不匹配，拒绝启动" >&2; exit 1; }
sudo systemctl start openpilot.service
systemctl is-active --quiet openpilot.service

# Window placement is optional on headless Q8B systems.
[[ -n ${DISPLAY:-} ]] && command -v wmctrl >/dev/null || exit 0
for ((i = 0; i < 30; i++)); do
  if wmctrl -r ui -e 0,720,60,2160,1080; then
    wmctrl -a ui
    break
  fi
  sleep 1
done
