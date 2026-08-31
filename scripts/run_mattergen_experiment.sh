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
SPLITS=(0 1 2)

export ULB="${ULB:-generated_mattergen_mp20_pretrained_5k}"

if [[ ! -f "${UNLABELED_ROOT:-datasets/unlabeled}/${ULB}/data.lmdb" ]]; then
  echo "Missing MatterGen pool: ${UNLABELED_ROOT:-datasets/unlabeled}/${ULB}/data.lmdb" >&2
  echo "Run scripts/prepare_mattergen_pool.sh or extract the prepared pool first." >&2
  exit 1
fi

for task in "${TASKS[@]}"; do
  for split in "${SPLITS[@]}"; do
    bash scripts/run_one.sh "$task" dimenetpp "$split" matrank
  done
done
