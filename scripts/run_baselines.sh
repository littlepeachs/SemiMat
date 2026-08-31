#!/usr/bin/env bash
set -euo pipefail

TASKS=(
  2d_gap_opt
  piezoelectric_tensor
  exfol_energy
  elastic_anisotropy
  expt_formation_enthalpy
  expt_gap
)
BACKBONES=(schnet dimenetpp et m3gnet)
METHODS=(supervised pimodel meanteacher mixmatch rda clss)
SPLITS=(0 1 2 3 4)

for task in "${TASKS[@]}"; do
  for backbone in "${BACKBONES[@]}"; do
    for method in "${METHODS[@]}"; do
      for split in "${SPLITS[@]}"; do
        bash scripts/run_one.sh "$task" "$backbone" "$split" "$method"
      done
    done
  done
done
