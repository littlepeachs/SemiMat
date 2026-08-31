#!/usr/bin/env python3
"""Check the six-task benchmark and MP-5k LMDB layout before launching."""

import argparse
from pathlib import Path


TASKS = (
    "2d_gap_opt",
    "piezoelectric_tensor",
    "exfol_energy",
    "elastic_anisotropy",
    "expt_formation_enthalpy",
    "expt_gap",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--unlabeled-root",
        type=Path,
        default=Path("datasets/unlabeled"),
    )
    args = parser.parse_args()

    missing = []
    for task in TASKS:
        for split_index in range(5):
            for split in ("train", "val", "test"):
                path = args.data_root / task / str(split_index) / split / "data.lmdb"
                if not path.is_file():
                    missing.append(path)

    unlabeled = args.unlabeled_root / "mp-5k" / "data.lmdb"
    if not unlabeled.is_file():
        missing.append(unlabeled)

    if missing:
        for path in missing:
            print(f"missing={path}")
        raise SystemExit(f"{len(missing)} required LMDB files are missing")
    print("layout=ok")


if __name__ == "__main__":
    main()
