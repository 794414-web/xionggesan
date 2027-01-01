#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "$(realpath -e -- "${BASH_SOURCE[0]}")")" && pwd -P)
source "$ROOT/tools/op_service.sh"
check_op_service "$ROOT" || { echo "当前目录与正式服务或运行实例不匹配，拒绝重启" >&2; exit 1; }
sudo systemctl restart openpilot.service
systemctl is-active --quiet openpilot.service
