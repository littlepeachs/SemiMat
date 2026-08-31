#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-datasets}"
UNLABELED_ROOT="${UNLABELED_ROOT:-datasets/unlabeled}"
GPU="${GPU:-0}"
OUT_ROOT=$(mktemp -d /tmp/matrank-protocol-smoke.XXXXXX)
TRAIN_ID="protocol_smoke_train"
TEST_ID="protocol_smoke_test"
TRAIN_LOG="$OUT_ROOT/train.log"
TEST_LOG="$OUT_ROOT/test.log"
CHECKPOINT="$OUT_ROOT/checkpoints/$TRAIN_ID/best_checkpoint.pt"

cleanup() {
  if [[ "${KEEP_SMOKE:-0}" == "1" ]]; then
    echo "Smoke-test artifacts retained at $OUT_ROOT"
  else
    rm -rf "$OUT_ROOT"
  fi
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u main.py \
  --mode train \
  --runs 0 \
  --config-yml configs/schnet.yml \
  --identifier "$TRAIN_ID" \
  --timestamp-id "$TRAIN_ID" \
  --run-dir "$OUT_ROOT" \
  --dataset 2d_gap_opt \
  --data-root "$DATA_ROOT" \
  --unlabeled-root "$UNLABELED_ROOT" \
  --ulb mp-5k \
  --arch matrank \
  --optim.max_epochs=1 \
  --optim.per_epoch_steps=1 \
  --optim.eval_every=1 \
  --optim.num_workers=0 \
  --optim.batch_size=2 \
  --optim.eval_batch_size=8 \
  >"$TRAIN_LOG" 2>&1

if grep -Eiq 'Evaluating on test|Writing test predictions|Best Test MAE' "$TRAIN_LOG"; then
  echo "Protocol violation: training process accessed test data." >&2
  exit 1
fi
test -f "$CHECKPOINT"

CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" -u main.py \
  --mode predict_test \
  --runs 0 \
  --config-yml configs/schnet.yml \
  --identifier "$TEST_ID" \
  --timestamp-id "$TEST_ID" \
  --run-dir "$OUT_ROOT" \
  --dataset 2d_gap_opt \
  --data-root "$DATA_ROOT" \
  --unlabeled-root "$UNLABELED_ROOT" \
  --arch matrank \
  --checkpoint "$CHECKPOINT" \
  --optim.num_workers=0 \
  --optim.batch_size=8 \
  --optim.eval_batch_size=8 \
  >"$TEST_LOG" 2>&1

shopt -s nullglob
prediction_files=("$OUT_ROOT/results/$TEST_ID/"*_test_predictions.npz)
if (( ${#prediction_files[@]} != 1 )); then
  echo "Expected one test prediction file." >&2
  exit 1
fi
predictions="${prediction_files[0]}"
targets="${predictions%_predictions.npz}_targets.npz"

"$PYTHON" scripts/compute_test_mae.py \
  --predictions "$predictions" \
  --targets "$targets"
echo "training_test_access=none"
