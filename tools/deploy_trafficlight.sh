#!/usr/bin/env bash
# 部署 / 验证 红绿灯链路（外部 DETECT 能真正停车 + 视觉 stopSign 不再一帧急刹）
#
# 用法（车机热点 192.168.83.x 网段）：
#   bash tools/deploy_trafficlight.sh                     # 上传 + 自测 + 诊断
#   bash tools/deploy_trafficlight.sh comma@192.168.83.140 --restart
#   bash tools/deploy_trafficlight.sh comma@192.168.83.140 --enable --restart
#
#   --restart  重启 openpilot.service（让新代码生效）
#   --enable   把 TrafficLightDetectMode 设成 2（停走模式）。不加则不动参数，只提示。
set -e

HOST="${1:-comma@192.168.83.140}"
RESTART=0
ENABLE=0
for a in "$@"; do
  [ "$a" = "--restart" ] && RESTART=1
  [ "$a" = "--enable" ] && ENABLE=1
done
ROOT="${ROOT:-/home/sxq/zuixin}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"

echo "== 0. 目标 $HOST  \$ROOT=$ROOT"
ssh "$HOST" "test -d $ROOT && echo host-ok"

echo
echo "== 1. 上传（5 个文件，覆盖前先备份远端原文件）"
TS=$(date +%Y%m%d_%H%M%S)
ssh "$HOST" "cd $ROOT && \
  for f in selfdrive/carrot/carrot_functions.py selfdrive/carrot/carrot_serv.py \
           selfdrive/carrot/amap_navi.py; do \
    cp -a \$f \$f.bak_tl_$TS 2>/dev/null || true; \
  done; echo backup-ok"
scp "$SRC/selfdrive/carrot/carrot_functions.py" "$HOST:$ROOT/selfdrive/carrot/carrot_functions.py"
scp "$SRC/selfdrive/carrot/carrot_serv.py"      "$HOST:$ROOT/selfdrive/carrot/carrot_serv.py"
scp "$SRC/selfdrive/carrot/amap_navi.py"        "$HOST:$ROOT/selfdrive/carrot/amap_navi.py"
scp "$SRC/tools/trafficlight_selftest.py"       "$HOST:$ROOT/tools/trafficlight_selftest.py"
scp "$SRC/tools/trafficlight_probe.py"          "$HOST:$ROOT/tools/trafficlight_probe.py"

echo
echo "== 2. 车上跑模拟器（64 项，不联网、不碰 openpilot）"
ssh "$HOST" "cd $ROOT && .venv/bin/python tools/trafficlight_selftest.py 2>&1 | tail -6"

echo
echo "== 3. 参数现状"
ssh "$HOST" "for d in /data/params/d ~/.comma/params/d; do \
               if [ -f \$d/TrafficLightDetectMode ]; then \
                 echo \"  \$d/TrafficLightDetectMode = \$(cat \$d/TrafficLightDetectMode)\"; \
               fi; \
             done; true"

if [ "$ENABLE" = "1" ]; then
  echo
  echo "== 4. 把 TrafficLightDetectMode 设成 2（停走模式）"
  ssh "$HOST" "cd $ROOT && .venv/bin/python - <<'PY'
from openpilot.common.params import Params
p = Params()
old = p.get('TrafficLightDetectMode')
p.put_int('TrafficLightDetectMode', 2)
print('  TrafficLightDetectMode: %r -> 2' % old)
PY"
else
  echo
  echo "== 4. 未改参数。若当前是 0，红绿灯判据整体不生效，需要："
  echo "   bash tools/deploy_trafficlight.sh $HOST --enable    # 或上车机页面改「红绿灯检测模式」"
fi

if [ "$RESTART" = "1" ]; then
  echo
  echo "== 5. 重启 openpilot"
  ssh "$HOST" "sudo systemctl restart openpilot.service"
  echo "   等待 12 秒..."; sleep 12
  ssh "$HOST" "sudo journalctl -u openpilot.service --since '40 seconds ago' --no-pager \
               | grep -Ei 'carrot|traffic|DETECT' | tail -12 || true"
else
  echo
  echo "== 5. 未重启。新代码要生效："
  echo "   ssh $HOST 'sudo systemctl restart openpilot.service'"
fi

echo
echo "== 6. 现场诊断（跑起来后、在真实路口停车时执行）"
echo "   ssh $HOST 'cd $ROOT && .venv/bin/python tools/trafficlight_probe.py --minutes 10'"
echo
echo "   它会回答：参数几、App 到底发不发 DETECT、走 7705 还是 7706、几 Hz、灯态有没有变。"
echo
echo "== 回滚（万一不适应）"
echo "   ssh $HOST 'cd $ROOT && for f in selfdrive/carrot/carrot_functions.py selfdrive/carrot/carrot_serv.py selfdrive/carrot/amap_navi.py; do cp -a \$f.bak_tl_$TS \$f; done && sudo systemctl restart openpilot.service'"
