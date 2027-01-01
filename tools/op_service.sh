#!/usr/bin/env bash
# Shared by local service entry points and the deployment clients. Source this file.
check_op_service() {
  local root=$1 unit=openpilot.service start env pid
  [[ -n $root && $root != / && $root == "$(realpath -e -- "$root")" &&
     -x $root/.venv/bin/python && -s $root/system/manager/manager.py &&
     ! -L $root/.venv && ! -L $root/system/manager/manager.py &&
     $(systemctl show "$unit" -p LoadState --value) == loaded &&
     $(systemctl show "$unit" -p NeedDaemonReload --value) == no &&
     $(systemctl show "$unit" -p WorkingDirectory --value) == "$root" ]] || return 1
  start=$(systemctl show "$unit" -p ExecStart --value) || return 1
  env=$(systemctl show "$unit" -p Environment --value) || return 1
  [[ $start == "{ path=$root/.venv/bin/python ; argv[]=$root/.venv/bin/python -s -u -m openpilot.system.manager.manager ; "* &&
     " $env " == *" VIRTUAL_ENV=$root/.venv "* && " $env " == *" Q8B_ROOT=$root "* ]] || return 1
  pid=$(systemctl show "$unit" -p MainPID --value) || return 1
  [[ $pid == 0 || ( $pid =~ ^[1-9][0-9]*$ && $(readlink -e "/proc/$pid/cwd") == "$root" ) ]]
}

# HOST and ROOT are interpolated in remote commands only after this check.
check_deploy_args() {
  [[ $HOST =~ ^([a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$ &&
     ${ROOT:-} =~ ^/[a-zA-Z0-9_./-]+$ && $ROOT != *..* ]] || {
    echo "请指定 HOST 和正式服务的绝对路径 ROOT；不使用默认设备或目录。" >&2
    return 2
  }
}

# Send the local guard, not a possibly outdated copy on the target. Compare
# deployment anchors, plus the entire requested payload before restarting.
check_remote_op() {
  local action=$1 hashes restart=
  shift
  hashes=$(cd "$SRC" && sha256sum system/manager/manager.py selfdrive/selfdrived/events.py uv.lock "$@") || return 1
  if [[ $action == restart ]]; then
    restart="sudo systemctl restart openpilot.service && systemctl is-active --quiet openpilot.service"
  fi
  ssh "$HOST" "bash -seu" <<EOF
$(declare -f check_op_service)
check_op_service "$ROOT" || { echo "目标目录与正式服务或运行实例不一致，停止操作" >&2; exit 1; }
cd "$ROOT"
sha256sum --check --strict --quiet <<'HASHES'
$hashes
HASHES
$restart
EOF
}

upload_op_files() {
  local name=$1 f backup
  shift
  for f in "$@"; do [[ -r $SRC/$f ]] || { echo "缺少 $f" >&2; return 1; }; done
  backup=".${name}_$(date +%Y%m%d_%H%M%S)_$$"
  ssh "$HOST" "bash -seu -- $ROOT $backup $*" <<'BACKUP'
root=$1; backup=$2; shift 2
cd "$root"
mkdir "$backup"
for f in "$@"; do
  [[ ! -L $f && $(realpath -m -- "$f") == "$root/$f" ]] || exit 1
  if [[ -f $f ]]; then cp -a --parents "$f" "$backup/"; fi
done
BACKUP
  echo "原文件备份 $ROOT/$backup"
  for f in "$@"; do scp "$SRC/$f" "$HOST:$ROOT/$f"; done
  check_remote_op verify "$@"
}
