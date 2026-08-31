#!/usr/bin/env bash
set -euo pipefail

read -r -a TASK_LIST <<<"${TASKS:-2d_gap_opt piezoelectric_tensor exfol_energy elastic_anisotropy expt_formation_enthalpy expt_gap}"
read -r -a SPLIT_LIST <<<"${SPLITS:-0 1 2}"
ARCH_LIST=(
  matrank
  matrank_abl_no_anchor
  matrank_abl_no_cross_rank
  matrank_abl_no_smooth
  matrank_abl_no_lbl_rank
)

GPU="${GPU:-0}"

for task in "${TASK_LIST[@]}"; do
  for arch in "${ARCH_LIST[@]}"; do
    for split in "${SPLIT_LIST[@]}"; do
      bash scripts/run_one.sh "$task" dimenetpp "$split" "$arch" "$GPU"
    done
  done
done
