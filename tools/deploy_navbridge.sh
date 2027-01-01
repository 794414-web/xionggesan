#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "用法 $0 HOST OPTIONS"
  echo "OPTIONS --upload --probe-lights --restart"
  echo "仅 --upload 上传。必须设置 ROOT 为同版正式服务工作目录。单独查询不上传、不重启。"
}
invalid() { usage >&2; exit 2; }
if (( $# == 0 )) || [[ $1 == --help ]]; then usage; exit 0; fi
HOST=$1
shift
if (( $# == 0 )); then usage; exit 0; fi
UPLOAD=0; RESTART=0
PROBE=0
for opt in "$@"; do
  case $opt in
    --help) usage; exit 0 ;;
    --upload) UPLOAD=1 ;;
    --restart) RESTART=1 ;;
    --probe-lights) PROBE=1 ;;
    *) invalid ;;
  esac
done
SRC="$(cd "$(dirname "$0")/.." && pwd -P)"
source "$SRC/tools/op_service.sh"
check_deploy_args
nav_coordinate() {
  python3 -IB - "$1" <<'PYTHON'
import os, re, sys
value = os.environ.get(sys.argv[1], '')
if value:
    if not re.fullmatch(r'[+-]?[0-9]+(?:[.][0-9]+)?,[+-]?[0-9]+(?:[.][0-9]+)?', value):
        raise SystemExit('Expected decimal lat,lon for ' + sys.argv[1])
    lat, lon = map(float, value.split(','))
    if abs(lat) > 90 or abs(lon) > 180:
        raise SystemExit('Out of range: ' + sys.argv[1])
print(value)
PYTHON
}
if (( PROBE )); then
  POS="$(nav_coordinate OP_NAV_POSITION)"
  DEST="$(nav_coordinate OP_NAV_DESTINATION)"
fi
files=(selfdrive/carrot/nav_route_bridge.py tools/nav_route_selftest.py system/manager/process_config.py)
check_remote_op verify
if (( UPLOAD )); then
  ssh "$HOST" "cd $ROOT && .venv/bin/python -B -c 'import opendbc.feature_compat, openpilot.selfdrive.experience.paths'"
  upload_op_files navbridge "${files[@]}"
fi
if (( PROBE )); then
  if [[ -n $POS && -n $DEST ]]; then
    ssh "$HOST" "cd $ROOT && .venv/bin/python -m selfdrive.carrot.nav_route_bridge --probe-lights --pos=$POS --dest=$DEST"
  else
    echo "未提供 OP_NAV_POSITION 和 OP_NAV_DESTINATION，跳过灯位查询"
  fi
fi
if (( RESTART )); then
  check_remote_op restart "${files[@]}"
fi
