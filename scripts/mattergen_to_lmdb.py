#!/usr/bin/env python
"""Convert MatterGen CIF output into a SemiMat unlabeled LMDB pool."""

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import zipfile

import lmdb
import numpy as np
from pymatgen.io.cif import CifParser
import torch
from torch_geometric.data import Data


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="MatterGen CIF directory or ZIP")
    parser.add_argument("--output-dir", required=True, help="Pool directory to create")
    parser.add_argument("--max-structures", type=int, default=5000)
    parser.add_argument("--generator", default="mattergen_mp20_pretrained")
    return parser.parse_args()


def parse_cif(text):
    try:
        structures = CifParser.from_str(text).parse_structures(primitive=False)
    except Exception:
        return None
    return structures[0] if structures else None


def iter_cifs(path):
    path = Path(path)
    if path.is_dir():
        for cif_path in sorted(path.rglob("*.cif")):
            yield str(cif_path.relative_to(path)), cif_path.read_text(
                encoding="utf-8", errors="replace"
            )
        return
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.lower().endswith(".cif") and not name.endswith("/"):
                    yield name, archive.read(name).decode("utf-8", errors="replace")
        return
    raise ValueError(f"Expected a CIF directory or ZIP, got: {path}")


def invalid_reason(structure):
    if structure is None:
        return "parse_failed"
    if structure.num_sites < 1:
        return "empty"
    if structure.volume <= 0.1:
        return "invalid_volume"
    if not np.isfinite(structure.lattice.matrix).all():
        return "nonfinite_lattice"
    if not np.isfinite(structure.cart_coords).all():
        return "nonfinite_coordinates"
    atomic_numbers = np.asarray(structure.atomic_numbers)
    if not np.all((atomic_numbers >= 1) & (atomic_numbers <= 94)):
        return "unsupported_element"
    angles = np.asarray(structure.lattice.angles)
    if np.any(angles <= 5.0) or np.any(angles >= 175.0):
        return "degenerate_cell"
    if structure.num_sites > 1:
        distances = structure.distance_matrix + np.eye(structure.num_sites) * 999.0
        if float(distances.min()) < 0.5:
            return "overlapping_atoms"
    return None


def structure_to_graph(structure, index, source_id):
    atom_count = structure.num_sites
    return Data(
        pos=torch.tensor(structure.cart_coords, dtype=torch.float32),
        cell=torch.tensor(structure.lattice.matrix, dtype=torch.float32).unsqueeze(0),
        atomic_numbers=torch.tensor(structure.atomic_numbers, dtype=torch.float32),
        natoms=torch.tensor([atom_count], dtype=torch.long),
        tags=torch.full((atom_count,), 2, dtype=torch.float32),
        fixed=torch.zeros(atom_count, dtype=torch.float32),
        mat_index=torch.tensor([index], dtype=torch.long),
        sid=str(source_id),
    )


def write_lmdb(graphs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    environment = lmdb.open(str(path), map_size=1 << 40, subdir=False)
    with environment.begin(write=True) as transaction:
        for index, graph in enumerate(graphs):
            transaction.put(str(index).encode("ascii"), pickle.dumps(graph))
    environment.sync()
    environment.close()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    graphs = []
    rejected = Counter()
    seen = 0

    for source_id, cif in iter_cifs(args.input):
        seen += 1
        structure = parse_cif(cif)
        reason = invalid_reason(structure)
        if reason is not None:
            rejected[reason] += 1
            continue
        graphs.append(structure_to_graph(structure, len(graphs), source_id))
        if len(graphs) >= args.max_structures:
            break

    if not graphs:
        raise RuntimeError("No valid MatterGen structures were found")

    lmdb_path = output_dir / "data.lmdb"
    write_lmdb(graphs, lmdb_path)
    summary = {
        "generator": args.generator,
        "input": str(Path(args.input)),
        "raw_structures_seen": seen,
        "retained_structures": len(graphs),
        "rejected_structures": int(sum(rejected.values())),
        "rejection_reasons": dict(sorted(rejected.items())),
        "lmdb": str(lmdb_path),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
