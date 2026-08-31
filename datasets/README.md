# Dataset Preparation

The code repository provides preprocessing code and the exact five-split index
manifests used for the six benchmark tasks. Processed LMDB records are
distributed separately in `SemiMat_processed_benchmark_data.tar.gz` and
`SemiMat_mp5k_unlabeled.tar.gz`.

Extract both archives from the repository root:

```bash
tar -xzf SemiMat_processed_benchmark_data.tar.gz
tar -xzf SemiMat_mp5k_unlabeled.tar.gz
```

This creates the paths expected by all launchers under `datasets/`. Verify each
download against the accompanying `SHA256SUMS` before extraction.

## Labeled tasks

Acquire the public source tables cited in the paper. The expected source-table
mapping is:

```text
2d_gap_opt               jarvis_dft_2d_gap_opt_2022-04-11.csv
piezoelectric_tensor     log_piezoelectric_tensor_RC.csv
exfol_energy             jarvis_dft_2d_exfol_energy.csv
elastic_anisotropy       elastic_tensor_2015_elastic_anisotropy.csv
expt_formation_enthalpy  expt_formation_enthalpy_combined_RC.csv
expt_gap                  expt_gap_kingsbury_RC.csv
```

Each table must expose a CIF string or CIF-file path and the scalar target.
Column names are explicit command-line arguments. For example:

```bash
python scripts/csv_to_lmdb.py \
  --input-csv raw/jarvis_dft_2d_gap_opt_2022-04-11.csv \
  --output-lmdb datasets/2d_gap_opt/data.lmdb \
  --structure-column structure \
  --label-column label
```

Materialize each fixed split:

```bash
for split in 0 1 2 3 4; do
  python scripts/materialize_splits.py \
    --source-lmdb datasets/2d_gap_opt/data.lmdb \
    --manifest-dir datasets/manifests/2d_gap_opt/$split \
    --output-dir datasets/2d_gap_opt/$split
done
```

The resulting OCP-compatible files are:

```text
datasets/<task>/<split>/train/data.lmdb
datasets/<task>/<split>/val/data.lmdb
datasets/<task>/<split>/test/data.lmdb
```

The six task directory names used by the launchers are:

```text
2d_gap_opt
piezoelectric_tensor
exfol_energy
elastic_anisotropy
expt_formation_enthalpy
expt_gap
```

## Unlabeled pool

Build MP-5k with the same converter and omit `--label-column`. Use
`--structure-kind cif_path` when the CSV points to CIF files:

```bash
python scripts/csv_to_lmdb.py \
  --input-csv raw/mp-5k.csv \
  --output-lmdb datasets/unlabeled/mp-5k/data.lmdb \
  --structure-column cif_path \
  --structure-kind cif_path
```

The expected destination is:

```text
datasets/unlabeled/mp-5k/data.lmdb
```

Alternative roots may be supplied with the `DATA_ROOT` and
`UNLABELED_ROOT` environment variables.

The alternative MatterGen pool is either produced with
`scripts/prepare_mattergen_pool.sh` or placed at:

```text
datasets/unlabeled/generated_mattergen_mp20_pretrained_5k/data.lmdb
```

Validate the complete layout before launching:

```bash
python scripts/verify_data_layout.py
```
