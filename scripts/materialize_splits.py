#!/usr/bin/env python3
"""Materialize fixed train/validation/test manifests from a source LMDB."""

import argparse
import pickle
from pathlib import Path

import lmdb
import torch


SPLITS = ("train", "val", "test")


def read_indices(path):
    indices = [int(line) for line in path.read_text().splitlines() if line.strip()]
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate indices in {path}")
    return indices


def read_record(env, index):
    payload = env.begin().get(str(index).encode("ascii"))
    if payload is None:
        raise IndexError(f"Source LMDB has no record {index}")
    record = pickle.loads(payload)
    if hasattr(record, "sid"):
        record.source_sid = record.sid
    record.sid = torch.tensor([index], dtype=torch.long)
    record.sample_index = torch.tensor([index], dtype=torch.long)
    return record


def write_records(records, path, map_size_gb):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(
            f"{path} already exists; remove it explicitly before rebuilding"
        )
    env = lmdb.open(
        str(path),
        map_size=int(map_size_gb * (1024**3)),
        subdir=False,
    )
    try:
        with env.begin(write=True) as txn:
            for output_index, record in enumerate(records):
                txn.put(
                    str(output_index).encode("ascii"),
                    pickle.dumps(record),
                )
            txn.put(b"length", pickle.dumps(len(records)))
        env.sync()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-lmdb", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--map-size-gb", type=float, default=8.0)
    args = parser.parse_args()

    split_indices = {
        split: read_indices(args.manifest_dir / f"{split}_indices.txt")
        for split in SPLITS
    }
    split_sets = {name: set(values) for name, values in split_indices.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_sets[left] & split_sets[right]
        if overlap:
            raise ValueError(
                f"{left}/{right} manifests overlap at {len(overlap)} indices"
            )

    source = lmdb.open(
        str(args.source_lmdb),
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
    )
    try:
        for split, indices in split_indices.items():
            records = [read_record(source, index) for index in indices]
            destination = args.output_dir / split / "data.lmdb"
            write_records(records, destination, args.map_size_gb)
            print(f"{split}_records={len(records)}")
    finally:
        source.close()


if __name__ == "__main__":
    main()
