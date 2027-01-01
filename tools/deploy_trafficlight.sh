#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "用法：ROOT=/path/to/OP $0 HOST [--upload] [--enable] [--restart]"
  echo "仅 --upload 上传；仅 --enable 设置检测模式为 2；不执行独立自测。"
}
if (( $# < 2 )) || [[ $1 == --help ]]; then usage; exit 0; fi
HOST=$1
shift
UPLOAD=0; RESTART=0; ENABLE=0
for opt in "$@"; do
  case $opt in
    --help) usage; exit 0 ;;
    --upload) UPLOAD=1 ;;
    --enable) ENABLE=1 ;;
    --restart) RESTART=1 ;;
    *) usage >&2; exit 2 ;;
  esac
done
SRC="$(cd "$(dirname "$0")/.." && pwd -P)"
source "$SRC/tools/op_service.sh"
check_deploy_args
files=(selfdrive/carrot/{carrot_functions,carrot_man,carrot_serv,amap_navi}.py
       tools/{trafficlight_selftest,trafficlight_probe}.py)
check_remote_op verify
if (( UPLOAD )); then
  upload_op_files trafficlight "${files[@]}"
fi
if (( ENABLE )); then
  check_remote_op verify "${files[@]}"
  ssh "$HOST" "cd $ROOT && .venv/bin/python -B -" <<'PY'
from openpilot.common.params import Params
Params().put_int("TrafficLightDetectMode", 2)
PY
fi
if (( RESTART )); then
  check_remote_op restart "${files[@]}"
fi
