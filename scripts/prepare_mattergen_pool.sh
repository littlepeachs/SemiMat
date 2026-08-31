#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
MATTERGEN_GENERATE="${MATTERGEN_GENERATE:-mattergen-generate}"
PRETRAINED_NAME="${PRETRAINED_NAME:-mp_20_base}"
MODEL_PATH="${MODEL_PATH:-}"
RAW_DIR="${RAW_DIR:-mattergen_output/mp20_pretrained}"
POOL_DIR="${POOL_DIR:-datasets/unlabeled/generated_mattergen_mp20_pretrained_5k}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_BATCHES="${NUM_BATCHES:-96}"
MAX_STRUCTURES="${MAX_STRUCTURES:-5000}"
GPU="${GPU:-0}"

mkdir -p "$RAW_DIR"
CIF_ZIP="${RAW_DIR}/generated_crystals_cif.zip"

if [[ ! -f "$CIF_ZIP" || "${FORCE:-0}" == "1" ]]; then
  generate_args=(
    "$RAW_DIR"
    --batch_size="$BATCH_SIZE"
    --num_batches="$NUM_BATCHES"
    --record_trajectories=False
  )
  if [[ -n "$MODEL_PATH" ]]; then
    generate_args+=(--model_path="$MODEL_PATH")
  else
    generate_args+=(--pretrained_name="$PRETRAINED_NAME")
  fi
  CUDA_VISIBLE_DEVICES="$GPU" "$MATTERGEN_GENERATE" "${generate_args[@]}"
fi

if [[ ! -f "$CIF_ZIP" ]]; then
  echo "MatterGen did not create the expected CIF archive: $CIF_ZIP" >&2
  exit 1
fi

"$PYTHON" scripts/mattergen_to_lmdb.py \
  --input "$CIF_ZIP" \
  --output-dir "$POOL_DIR" \
  --max-structures "$MAX_STRUCTURES" \
  --generator mattergen_mp20_pretrained

echo "Prepared MatterGen pool: ${POOL_DIR}/data.lmdb"
