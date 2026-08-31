#!/usr/bin/env bash
set -euo pipefail

read -r -a TASK_LIST <<<"${TASKS:-2d_gap_opt piezoelectric_tensor exfol_energy elastic_anisotropy expt_formation_enthalpy expt_gap}"
read -r -a BACKBONE_LIST <<<"${BACKBONES:-schnet dimenetpp et m3gnet}"
read -r -a SPLIT_LIST <<<"${SPLITS:-0 1 2 3 4}"

GPU="${GPU:-0}"

for task in "${TASK_LIST[@]}"; do
  for backbone in "${BACKBONE_LIST[@]}"; do
    for split in "${SPLIT_LIST[@]}"; do
      bash scripts/run_one.sh "$task" "$backbone" "$split" matrank "$GPU"
    done
  done
done
