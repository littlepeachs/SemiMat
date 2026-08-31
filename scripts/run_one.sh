#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 5 )); then
  echo "Usage: $0 DATASET BACKBONE SPLIT [ARCH] [GPU]" >&2
  exit 2
fi

DATASET="$1"
BACKBONE="$2"
SPLIT="$3"
ARCH="${4:-matrank}"
GPU="${5:-0}"

PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-datasets}"
UNLABELED_ROOT="${UNLABELED_ROOT:-datasets/unlabeled}"
OUT_ROOT="${OUT_ROOT:-outputs}"
ULB="${ULB:-mp-5k}"

case "$ARCH" in
  supervised|pimodel|meanteacher|mixmatch|rda|clss|matrank|matrank_abl_no_anchor|matrank_abl_no_cross_rank|matrank_abl_no_smooth|matrank_abl_no_lbl_rank) ;;
  *)
    echo "Unsupported architecture: $ARCH" >&2
    exit 2
    ;;
esac

case "$BACKBONE" in
  schnet) CONFIG="configs/schnet.yml" ;;
  dimenetpp) CONFIG="configs/dimenetpp.yml" ;;
  et) CONFIG="configs/et.yml" ;;
  m3gnet) CONFIG="configs/m3gnet.yml" ;;
  *)
    echo "Unsupported backbone: $BACKBONE" >&2
    exit 2
    ;;
esac

RUN_ID="${DATASET}_${BACKBONE}_${ARCH}_split${SPLIT}"
TEST_ID="${RUN_ID}_test"
CHECKPOINT="${OUT_ROOT}/checkpoints/${RUN_ID}/best_checkpoint.pt"
TRAIN_LOG="${OUT_ROOT}/run_logs/${RUN_ID}.log"
TEST_LOG="${OUT_ROOT}/run_logs/${TEST_ID}.log"

mkdir -p "${OUT_ROOT}/run_logs"

ULB_ARGS=()
if [[ "$ARCH" != "supervised" ]]; then
  ULB_ARGS=(--ulb "$ULB")
fi

if [[ -e "$CHECKPOINT" && "${FORCE:-0}" != "1" ]]; then
  echo "Checkpoint already exists: $CHECKPOINT" >&2
  echo "Set FORCE=1 to rerun this experiment." >&2
  exit 1
fi

echo "Training ${RUN_ID}"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u main.py \
  --mode train \
  --runs "$SPLIT" \
  --config-yml "$CONFIG" \
  --identifier "$RUN_ID" \
  --timestamp-id "$RUN_ID" \
  --run-dir "$OUT_ROOT" \
  --dataset "$DATASET" \
  --data-root "$DATA_ROOT" \
  --unlabeled-root "$UNLABELED_ROOT" \
  "${ULB_ARGS[@]}" \
  --arch "$ARCH" \
  >"$TRAIN_LOG" 2>&1

if grep -Eiq 'Evaluating on test|Writing test predictions|Best Test MAE' "$TRAIN_LOG"; then
  echo "Protocol violation: training log contains test evaluation." >&2
  exit 1
fi

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Validation-selected checkpoint was not created: $CHECKPOINT" >&2
  exit 1
fi

echo "Evaluating frozen checkpoint on test: ${TEST_ID}"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u main.py \
  --mode predict_test \
  --runs "$SPLIT" \
  --config-yml "$CONFIG" \
  --identifier "$TEST_ID" \
  --timestamp-id "$TEST_ID" \
  --run-dir "$OUT_ROOT" \
  --dataset "$DATASET" \
  --data-root "$DATA_ROOT" \
  --unlabeled-root "$UNLABELED_ROOT" \
  --arch "$ARCH" \
  --checkpoint "$CHECKPOINT" \
  >"$TEST_LOG" 2>&1

shopt -s nullglob
prediction_files=("${OUT_ROOT}/results/${TEST_ID}/"*_test_predictions.npz)
if (( ${#prediction_files[@]} != 1 )); then
  echo "Expected one test prediction file, found ${#prediction_files[@]}" >&2
  exit 1
fi

PREDICTIONS="${prediction_files[0]}"
TARGETS="${PREDICTIONS%_predictions.npz}_targets.npz"
if [[ ! -f "$TARGETS" ]]; then
  echo "Missing test target file: $TARGETS" >&2
  exit 1
fi

"$PYTHON" scripts/compute_test_mae.py \
  --predictions "$PREDICTIONS" \
  --targets "$TARGETS" \
  | tee "${OUT_ROOT}/run_logs/${TEST_ID}_mae.txt"
