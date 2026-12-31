#!/usr/bin/env bash
set -euo pipefail
usage() {
  echo "用法 $0 HOST OPTIONS"
  echo "OPTIONS --upload --probe --report --cmds --lights --preflight --enable --off --hz N --audit --no-audit --snap --expose N --restart"
  echo "仅 --upload 上传。请使用同版目标树。单独查询不上传、不重启。"
}
invalid() { usage >&2; exit 2; }
if (( $# == 0 )) || [[ $1 == --help ]]; then usage; exit 0; fi
HOST=$1
shift
if (( $# == 0 )); then usage; exit 0; fi
ROOT=${ROOT:-/home/sxq/zuixin}
[[ $HOST =~ ^([a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || invalid
[[ $ROOT =~ ^/[a-zA-Z0-9_./-]+$ && $ROOT != *..* ]] || invalid
UPLOAD=0; RESTART=0
CHECK=0
ENABLE=""; HZ=""; SNAP=0; AUDIT=""; REPORT=0
CMDS=0; EXPOSE=0; PREFLIGHT=0; LIGHTS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --help) usage; exit 0 ;;
    --upload) UPLOAD=1 ;;
    --probe) CHECK=1 ;;
    --restart) RESTART=1 ;;
    --enable)  [[ $ENABLE != 0 ]] || invalid; ENABLE=1 ;;
    --off)     [[ $ENABLE != 1 ]] || invalid; ENABLE=0 ;;
    --hz)      [[ ${2:-} =~ ^[0-9]+([.][0-9]+)?$ && $2 =~ [1-9] ]] || invalid; HZ="$2"; shift ;;
    --snap)    SNAP=1 ;;
    --audit)   [[ $AUDIT != 0 ]] || invalid; AUDIT=1 ;;
    --no-audit) [[ $AUDIT != 1 ]] || invalid; AUDIT=0 ;;
    --report)  REPORT=1 ;;
    --cmds)    CMDS=1 ;;
    --lights)  LIGHTS=1 ;;
    --expose)  [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || invalid; EXPOSE="$2"; shift ;;
    --preflight) PREFLIGHT=1 ;;
    *) invalid ;;
  esac
  shift
done

SRC="$(cd "$(dirname "$0")/.." && pwd)"
PY=".venv/bin/python"

PROBE=0
if (( UPLOAD || CHECK || RESTART || SNAP )) || [[ $EXPOSE != 0 ]] || [[ -n $ENABLE$HZ$AUDIT ]]; then
echo "推理后端体检（--probe，未检查相机）"
set +e
ssh "$HOST" "cd $ROOT && $PY -B -m selfdrive.carrot.trafficlight_vision --probe 2>&1"
PROBE=$?
set -e
case $PROBE in
  0) echo "  -> 离线后端体检通过，未检查相机";;
  1) echo "  -> 离线体检未通过，未检查相机";;
  *) echo "  -> 体检执行失败，退出码 $PROBE";;
esac
if [ "$PROBE" != 0 ] && [ "$ENABLE" != 0 ]; then
  echo "体检失败，跳过参数写入和重启" >&2
  exit "$PROBE"
fi

fi
if (( UPLOAD )) && [[ $PROBE == 0 ]]; then
  files=(selfdrive/carrot/{trafficlight_vision,carrot_functions,cmd_audit,amap_navi,carrot_serv,nav_route_bridge}.py
         system/manager/process_config.py tools/{tlvision_selftest,trafficlight_selftest,experience_diagnostics,assistant_command_audit,tlvision_eval}.py)
  for f in "${files[@]}"; do [[ -r $SRC/$f ]] || { echo "缺少 $f" >&2; exit 1; }; done
  # Require an existing matching runtime. Never substitute a missing model during a script update.
  ssh "$HOST" "cd $ROOT && $PY -B -c 'import openpilot.selfdrive.experience.assistant.runtime, openpilot.selfdrive.experience.perception.vision_state'"
  backup=".tlvis_$(date +%Y%m%d_%H%M%S)_$$"
  ssh "$HOST" "set -e; cd $ROOT; mkdir $backup; for f in ${files[*]}; do if test -f \$f; then cp -a --parents \$f $backup/; fi; done"
  echo "原文件备份 $ROOT/$backup"
  for f in "${files[@]}"; do scp "$SRC/$f" "$HOST:$ROOT/$f"; done
  ssh "$HOST" "cd $ROOT && $PY tools/tlvision_selftest.py && $PY tools/trafficlight_selftest.py"
  ssh "$HOST" "cd $ROOT && $PY -B -m selfdrive.carrot.trafficlight_vision --probe 2>&1"
fi
if [[ -n $ENABLE$HZ$AUDIT ]]; then
echo "参数"
if [ -n "$ENABLE" ]; then
  ssh "$HOST" "cd $ROOT && $PY - <<PY
import os
dirs = [os.path.expanduser('~/.comma/params/d'), '/data/params/d']
for d in dirs:
  try:
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'TrafficLightVisionEnabled'), 'wb') as f:
      f.write(b'$ENABLE')
    print('  %s/TrafficLightVisionEnabled = $ENABLE' % d)
    break
  except OSError as e:
    print('  skip %s (%s)' % (d, e))
else:
  raise SystemExit('未能写入 TrafficLightVisionEnabled')
PY"
fi
if [ "$PROBE" != 0 ]; then
  echo "已写入关闭参数，体检失败，跳过其他操作" >&2
  exit "$PROBE"
fi
if [ -n "$HZ" ]; then
  ssh "$HOST" "cd $ROOT && $PY - <<PY
import os
d = os.path.expanduser('~/.comma/params/d')
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, 'TrafficLightVisionFrequencyHz'), 'wb') as f:
  f.write(b'$HZ')
print('  TrafficLightVisionFrequencyHz = $HZ')
PY"
fi
if [ -n "$AUDIT" ]; then
  ssh "$HOST" "cd $ROOT && $PY - <<PY
import os
d = os.path.expanduser('~/.comma/params/d')
os.makedirs(d, exist_ok=True)
with open(os.path.join(d, 'TLAuditEnable'), 'wb') as f:
  f.write(b'$AUDIT')
print('  TLAuditEnable = $AUDIT  (1=留证 /tmp/op_traffic_light_audit)')
PY"
fi
ssh "$HOST" "cd $ROOT && $PY - <<'PY'
import os
for k in ('TrafficLightDetectMode', 'TrafficLightVisionEnabled', 'TrafficLightVisionFrequencyHz', 'TrafficLightFusionMode', 'TLAuditEnable'):
  v = '未设置'
  for d in (os.path.expanduser('~/.comma/params/d'), '/data/params/d'):
    p = os.path.join(d, k)
    if os.path.exists(p):
      v = open(p, 'rb').read().strip().decode('utf-8', 'ignore')
      break
  print('  %-22s = %s' % (k, v))
PY"

echo
fi
if [ "$SNAP" = "1" ]; then
  echo
  echo "== 8. 抓一张带框实时图"
  ssh "$HOST" "cd $ROOT && $PY -m selfdrive.carrot.trafficlight_vision \
      --force --once --snapshot /tmp/tl_snap.jpg 2>&1"
  scp "$HOST:/tmp/tl_snap.jpg" "$SRC/tl_snap.jpg" 2>/dev/null && echo "  已拉回 $SRC/tl_snap.jpg"
fi

if [ "$RESTART" = "1" ]; then
  echo
  echo "== 9. 重启 openpilot.service"
  ssh "$HOST" "sudo systemctl restart openpilot.service && sleep 6 && systemctl is-active openpilot.service"
  echo "  观察日志： ssh $HOST 'journalctl -u openpilot -f | grep -i tlvision'"
fi

if [ "$REPORT" = "1" ]; then
  echo
  echo "== 10. 离线复盘留证（/tmp/op_traffic_light_audit）"
  ssh "$HOST" "cd $ROOT && $PY -B -m selfdrive.carrot.trafficlight_vision --report 2>&1"
  echo
fi
if (( CMDS )); then
  echo "命令报告（默认 /tmp/op_command_audit，可由环境配置）"
  ssh "$HOST" "cd $ROOT && $PY -B -m tools.assistant_command_audit --report"
fi
if (( LIGHTS )); then
  ssh "$HOST" 'for f in /dev/shm/op_traffic_light_state /dev/shm/op_navigation_light_ahead /dev/shm/op_navigation_lights; do if test -f "$f"; then head -c 600 "$f"; echo; else echo "missing $f"; fi; done'
fi
if [ "$EXPOSE" != "0" ]; then
  echo
  echo "== 12. 曝光实测 ${EXPOSE}s"
  ssh "$HOST" "cd $ROOT && $PY -m selfdrive.carrot.trafficlight_vision \
      --force --exposure $EXPOSE --snapshot /tmp/tl_worst.jpg \
      --exposure-json /tmp/tl_exp.json 2>&1"
  scp "$HOST:/tmp/tl_worst.jpg" "$SRC/tl_worst.jpg" 2>/dev/null \
    && echo "  最差帧已拉回 $SRC/tl_worst.jpg" || true
fi

if [ "$PREFLIGHT" = "1" ]; then
  echo
  echo "== 13. 上车前自检"
  ssh "$HOST" "cd $ROOT && $PY -B -m tools.experience_diagnostics"
fi
