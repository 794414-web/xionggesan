#!/bin/bash
# Only manage the six exposure controls. Never open a capture stream or start OP.
set -euo pipefail

controls=brightness,gamma,gain,contrast,backlight_compensation,auto_exposure
get_controls() {
  # Menu controls may have a label after the number. Preserve the requested order.
  v4l2-ctl -d "$1" --get-ctrl="$controls" | awk -v keys="$controls" '
    $2 ~ /^-?[0-9]+$/ { sub(/:$/, "", $1); value[$1]=$2 }
    END {
      n=split(keys, key, ",")
      for (i=1; i<=n; i++) {
        if (!(key[i] in value)) exit 1
        printf "%s%s=%s", (i==1 ? "" : ","), key[i], value[key[i]]
      }
    }'
}

if [[ ${1:-} == --snapshot ]]; then
  shift
  for dev in "$@"; do
    current=$(get_controls "$dev") || { echo "Cannot read all controls: $dev" >&2; exit 1; }
    printf "%s %s\n" "$dev" "$current"
  done
  exit 0
fi

mapfile -t saved < /var/lib/yj-camera/original
[[ ${#saved[@]} == 2 ]] || exit 1
road=${saved[0]%% *}
wide=${saved[1]%% *}

# Parse data rather than executing the configuration as a shell script.
declare -A values
while IFS= read -r line || [[ -n $line ]]; do
  [[ -z $line || $line == \#* ]] && continue
  if [[ ! $line =~ ^(DAY|NIGHT)(_WIDE)?_(BRIGHTNESS|GAMMA|GAIN|CONTRAST|BLC)=-?[0-9]+$ ]]; then
    echo "Invalid setting in /etc/yj-cam.conf" >&2; exit 1
  fi
  values[${line%%=*}]=${line#*=}
done < /etc/yj-cam.conf

profile() {
  local mode=$1 role=$2 key base selected
  local -a fields=()
  for key in BRIGHTNESS GAMMA GAIN CONTRAST BLC; do
    base=${mode}_$key
    selected=${mode}${role}_$key
    fields+=("${values[$selected]:-${values[$base]}}")
  done
  printf "brightness=%s,gamma=%s,gain=%s,contrast=%s,backlight_compensation=%s,auto_exposure=3" "${fields[@]}"
}

apply() {
  local dev=$1 want=$2 current
  current=$(get_controls "$dev") || return 1
  if [[ $current != "$want" ]]; then
    v4l2-ctl -d "$dev" --set-ctrl="$want" || return 1
    echo "$dev: requested $want"
  fi
}

declare -A targets
for mode in DAY NIGHT; do
  targets[${mode}_road]=$(profile "$mode" "")
  targets[${mode}_wide]=$(profile "$mode" _WIDE)
done

while true; do
  case $(< /etc/yj-cam.mode) in
    day) mode=DAY ;;
    night) mode=NIGHT ;;
    auto)
      hour=$(date +%H)
      if (( 10#$hour >= 7 && 10#$hour < 17 )); then mode=DAY; else mode=NIGHT; fi ;;
    *) echo "Expected day, night or auto in /etc/yj-cam.mode" >&2; exit 1 ;;
  esac
  if [[ -c $road && -c $wide && ! $road -ef $wide ]]; then
    apply "$road" "${targets[${mode}_road]}" || echo "Cannot apply road profile" >&2
    apply "$wide" "${targets[${mode}_wide]}" || echo "Cannot apply wide profile" >&2
  else
    echo "Waiting for two distinct camera devices" >&2
  fi
  sleep 5
done
