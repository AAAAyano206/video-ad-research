#!/usr/bin/env bash
set -euo pipefail

pilot_root="$HOME/work/lienyu/camera-vehicle-24101-03"
r2_root="$HOME/work/lienyu/lienyu-h3-ad-workbench/r2"

mkdir -p "$pilot_root" "$pilot_root/results/native" "$pilot_root/packages"
for folder in scripts source ComfyUI; do
    if [[ ! -e "$pilot_root/$folder" ]]; then
        ln -s "$r2_root/$folder" "$pilot_root/$folder"
    fi
    [[ "$(readlink -f "$pilot_root/$folder")" == "$(readlink -f "$r2_root/$folder")" ]]
done
cp "$r2_root/worker.sh" "$pilot_root/worker.sh"
chmod 755 "$pilot_root/worker.sh"
test -f "$pilot_root/ComfyUI/main.py"
test -f "$pilot_root/scripts/run_h3.py"
