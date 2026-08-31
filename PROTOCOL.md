# Evaluation Protocol

## Fixed experiment unit

Each run is identified by:

- one of six labeled tasks;
- one predefined split index;
- one graph backbone;
- the MP-5k unlabeled pool;
- final MatRank or one of the four reported component ablations.

The main benchmark uses split indices 0--4. The component ablation launcher
uses split indices 0--2. The optimization random state is fixed to 42 by the
training entry point; the split index selects the predefined data partition.

## Checkpoint and test separation

`scripts/run_one.sh` enforces two stages:

1. Train with the labeled train split and MP-5k unlabeled structures. Evaluate
   validation MAE during training and save the checkpoint with the lowest
   validation MAE. The trainer does not construct a test dataset or loader in
   this stage, and a runtime assertion enforces this invariant.
2. Start a separate process, load the frozen validation-selected checkpoint,
   predict the held-out test split, and compute MAE from those predictions.

The test metric never chooses a checkpoint, stops training, changes a
hyperparameter, or feeds back into optimization.

## Metrics

The per-run metric is raw test mean absolute error:

```text
MAE = mean(abs(test_prediction - test_target))
```

Prediction and target exports contain a unique sequential `ids` array and a
separate `source_ids` array. If an older paired export contains repeated source
IDs, `compute_test_mae.py` permits positional evaluation only when the complete
prediction and target ID sequences are identical. The included script prints
one test scalar per completed run.

## Excluded artifacts

This archive intentionally contains no material records, checkpoints, logs,
predictions, OOD experiment code, or result tables. Fixed split index
manifests are included because they define the benchmark protocol.
