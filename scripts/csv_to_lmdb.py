#!/usr/bin/env python3
"""Convert crystal structures in a CSV file to an OCP-compatible LMDB."""

import argparse
import pickle
from pathlib import Path

import lmdb
import pandas as pd
import torch
from pymatgen.io.cif import CifParser
from torch_geometric.data import Data


def parse_structure(value, *, kind, base_dir, primitive):
    if kind == "cif":
        cif_text = str(value)
    else:
        cif_path = Path(str(value))
        if not cif_path.is_absolute():
            cif_path = base_dir / cif_path
        cif_text = cif_path.read_text(encoding="utf-8")

    parser = CifParser.from_str(cif_text)
    return parser.parse_structures(primitive=primitive)[0]


def structure_to_data(structure, *, sample_index, source_id, label):
    data = Data(
        pos=torch.tensor(structure.cart_coords, dtype=torch.float32),
        cell=torch.tensor(structure.lattice.matrix, dtype=torch.float32).unsqueeze(0),
        atomic_numbers=torch.tensor(structure.atomic_numbers, dtype=torch.long),
        natoms=torch.tensor([structure.num_sites], dtype=torch.long),
        tags=torch.full((structure.num_sites,), 2, dtype=torch.long),
        fixed=torch.zeros(structure.num_sites, dtype=torch.bool),
        sid=torch.tensor([sample_index], dtype=torch.long),
        sample_index=torch.tensor([sample_index], dtype=torch.long),
        mat_index=torch.tensor([sample_index], dtype=torch.long),
        source_id=str(source_id),
    )
    if label is not None:
        target = torch.tensor(float(label), dtype=torch.float32)
        data.y = target
        data.y_relaxed = target.clone()
    return data


def write_lmdb(records, output_path, map_size_gb):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(
            f"{output_path} already exists; remove it explicitly before rebuilding"
        )

    env = lmdb.open(
        str(output_path),
        map_size=int(map_size_gb * (1024**3)),
        subdir=False,
    )
    try:
        with env.begin(write=True) as txn:
            for index, record in enumerate(records):
                txn.put(str(index).encode("ascii"), pickle.dumps(record))
            txn.put(b"length", pickle.dumps(len(records)))
        env.sync()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-lmdb", type=Path, required=True)
    parser.add_argument("--structure-column", default="structure")
    parser.add_argument("--label-column")
    parser.add_argument("--id-column")
    parser.add_argument(
        "--structure-kind",
        choices=("cif", "cif_path"),
        default="cif",
    )
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument(
        "--no-primitive",
        action="store_true",
        help="Preserve the input cell instead of parsing a primitive cell.",
    )
    parser.add_argument("--map-size-gb", type=float, default=16.0)
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip malformed rows; by default the first malformed row stops conversion.",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input_csv)
    required = {args.structure_column}
    if args.label_column:
        required.add(args.label_column)
    if args.id_column:
        required.add(args.id_column)
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing CSV columns: {sorted(missing)}")

    base_dir = args.base_dir or args.input_csv.parent
    records = []
    failures = []
    for row_number, row in frame.iterrows():
        try:
            structure = parse_structure(
                row[args.structure_column],
                kind=args.structure_kind,
                base_dir=base_dir,
                primitive=not args.no_primitive,
            )
            source_id = row[args.id_column] if args.id_column else row_number
            label = row[args.label_column] if args.label_column else None
            records.append(
                structure_to_data(
                    structure,
                    sample_index=len(records),
                    source_id=source_id,
                    label=label,
                )
            )
        except Exception as exc:
            if not args.skip_invalid:
                raise RuntimeError(f"Failed to parse CSV row {row_number}") from exc
            failures.append((row_number, str(exc)))

    if not records:
        raise ValueError("No valid structures were converted")
    write_lmdb(records, args.output_lmdb, args.map_size_gb)
    print(f"records={len(records)}")
    print(f"skipped={len(failures)}")
    print(f"output={args.output_lmdb}")


if __name__ == "__main__":
    main()
