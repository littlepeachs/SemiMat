#!/usr/bin/env python3
"""Compute held-out test MAE from exported prediction and target arrays."""

import argparse
from pathlib import Path

import numpy as np


def load_records(path: Path):
    with np.load(path, allow_pickle=False) as data:
        if "energy" not in data:
            raise KeyError(f"{path} does not contain an 'energy' array")
        energy = np.asarray(data["energy"], dtype=float).reshape(-1)
        ids = (
            np.asarray(data["ids"]).astype(str).reshape(-1)
            if "ids" in data
            else np.arange(energy.size).astype(str)
        )
    if ids.size != energy.size:
        raise ValueError(f"Mismatched IDs and energies in {path}")
    return ids, energy


def align_targets(pred_ids, target_ids, targets):
    if pred_ids.size != target_ids.size:
        raise ValueError("Prediction and target files contain different sample counts")

    # Exported files are paired records. Positional alignment remains
    # unambiguous even when a source dataset contains repeated source IDs.
    if np.array_equal(pred_ids, target_ids):
        return targets, "position"

    pred_unique = len(set(pred_ids.tolist())) == pred_ids.size
    target_unique = len(set(target_ids.tolist())) == target_ids.size
    if not pred_unique or not target_unique:
        raise ValueError(
            "IDs differ in order and contain duplicates; alignment is ambiguous"
        )

    target_by_id = dict(zip(target_ids.tolist(), targets.tolist()))
    missing = [sample_id for sample_id in pred_ids if sample_id not in target_by_id]
    if missing:
        raise ValueError(f"{len(missing)} prediction IDs have no target")
    return (
        np.asarray([target_by_id[sample_id] for sample_id in pred_ids], dtype=float),
        "id",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    args = parser.parse_args()

    pred_ids, predictions = load_records(args.predictions)
    target_ids, targets = load_records(args.targets)
    aligned_targets, alignment = align_targets(pred_ids, target_ids, targets)
    if not np.isfinite(predictions).all() or not np.isfinite(aligned_targets).all():
        raise ValueError("Predictions and targets must be finite")

    mae = np.mean(np.abs(predictions - aligned_targets))
    print(f"test_samples={predictions.size}")
    print(f"alignment={alignment}")
    print(f"test_mae={mae:.10g}")


if __name__ == "__main__":
    main()
