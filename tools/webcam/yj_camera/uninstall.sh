#!/bin/bash
set -euo pipefail
unit=yj-cam-ctrl.service
state=/var/lib/yj-camera
[[ $EUID == 0 ]] || { echo "Usage: sudo ./uninstall.sh" >&2; exit 2; }
[[ -f $state/original ]] || { echo "Missing installation snapshot; nothing removed" >&2; exit 1; }
mapfile -t saved < "$state/original"
[[ ${#saved[@]} == 2 ]] || { echo "Invalid snapshot" >&2; exit 1; }

if [[ -f /etc/systemd/system/$unit ]]; then
  systemctl disable --now "$unit"
fi
# Keep the snapshot and installation if the original cameras cannot be restored.
for row in "${saved[@]}"; do
  dev=${row%% *}
  if [[ ! -c $dev ]]; then
    echo "Reconnect the original camera at $dev and retry" >&2; exit 1
  fi
done
for row in "${saved[@]}"; do
  v4l2-ctl -d "${row%% *}" --set-ctrl="${row#* }"
done
rm -f -- /etc/systemd/system/yj-cam-ctrl.service /usr/local/bin/yj_cam_ctrl.sh \
         /etc/yj-cam.conf /etc/yj-cam.mode
systemctl daemon-reload
rm -- /var/lib/yj-camera/original
rmdir -- /var/lib/yj-camera
echo "Removed $unit and reapplied the saved controls"
