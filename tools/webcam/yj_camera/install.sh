#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

[[ $EUID == 0 && $# == 2 ]] || { echo "Usage: sudo ./install.sh ROAD WIDE" >&2; exit 2; }
command -v v4l2-ctl >/dev/null || { echo "Install v4l-utils first" >&2; exit 1; }
getent group video >/dev/null || { echo "Missing video group" >&2; exit 1; }
for file in yj-cam.conf yj-cam.mode yj_cam_ctrl.sh yj-cam-ctrl.service uninstall.sh; do
  [[ -s $file ]] || { echo "Missing package file: $file" >&2; exit 1; }
done
unit=yj-cam-ctrl.service
state=/var/lib/yj-camera
if [[ $(systemctl show -p LoadState --value "$unit") != not-found ]]; then
  echo "Existing $unit or systemd unavailable; not installing" >&2; exit 1
fi
for path in /etc/yj-cam.conf /etc/yj-cam.mode /usr/local/bin/yj_cam_ctrl.sh \
            /etc/systemd/system/"$unit"{,.d} "$state"; do
  if [[ -e $path || -L $path ]]; then
    echo "Refusing to replace $path" >&2; exit 1
  fi
done

# Resolve the chosen video nodes to USB port links so enumeration can change.
port() {
  local dev=$1 link
  if [[ $dev =~ ^[0-9]+$ ]]; then dev=/dev/video$dev; fi
  for link in /dev/v4l/by-path/*-video-index0; do
    if [[ -c $link && $link -ef $dev ]]; then
      echo "$link"; return 0
    fi
  done
  echo "No stable video-index0 link for $dev" >&2; return 1
}
road=$(port "$1")
wide=$(port "$2")
[[ ! $road -ef $wide ]] || { echo "Choose two different cameras" >&2; exit 1; }
original=$(bash ./yj_cam_ctrl.sh --snapshot "$road" "$wide")

mkdir -m 0750 "$state"
printf "%s\n" "$original" > "$state/original"
chgrp video "$state" "$state/original"
chmod 0640 "$state/original"
trap 'echo "Installation failed; rolling back" >&2; bash ./uninstall.sh' ERR
install -m 0644 yj-cam.conf yj-cam.mode /etc/
install -Dm 0755 yj_cam_ctrl.sh /usr/local/bin/yj_cam_ctrl.sh
install -m 0644 "$unit" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now "$unit"
echo "Enabled $unit: road=$road wide=$wide"
