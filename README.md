# SemiMat and MatRank Reproducibility Code

This repository contains the training framework for the SemiMat benchmark and
MatRank, a semi-supervised regression method for materials property prediction.
It contains source code and configurations only. Datasets, checkpoints, logs,
predictions, and reported result files are intentionally excluded.

## Included scope

- Supervised, Pi Model, Mean Teacher, MixMatch, RDA, and CLSS baselines
- Final MatRank (`matrank`) and the four component ablations reported in the paper
- SchNet, DimeNet++, ET, and M3GNet backbone configurations
- Fixed five-split manifests for all six benchmark tasks
- CSV-to-LMDB preprocessing and split-materialization code
- MatterGen MP20-pretrained pool conversion and experiment launchers
- Validation-based checkpoint selection followed by a separate test pass
- The local Open Catalyst Project runtime modules required by this code

This release covers the fixed-split, in-domain SemiMat benchmark and the
MatterGen unlabeled-pool experiment. The paper's OOD split construction and OOD
reporting pipeline remain outside the scope of this public code release. No OOD
data or OOD result artifacts are included. Checkpoints, logs, predictions, and
reported result files are also excluded.

## Environment

The reference environment used Python 3.10, PyTorch 2.1.0 with CUDA 12.1,
PyTorch Geometric 2.6.1, and the pinned packages in `requirements.txt`.
The installation scripts use binary wheel indexes for the compiled PyG and DGL
packages; they do not attempt local compilation.

Install the core environment for SchNet, DimeNet++, and ET:

```bash
python -m venv .venv
source .venv/bin/activate
bash scripts/install_core_cuda121.sh
```

M3GNet is optional and is imported only when selected:

```bash
bash scripts/install_m3gnet_cuda121.sh
```

The reference M3GNet extension uses MatGL 1.3.0 with the official
DGL 2.1.0 CUDA 11.8 wheel; this combination runs alongside the PyTorch 2.1
CUDA 12.1 core environment and satisfies MatGL's Linux version constraints.

Run the included protocol tests after installation:

```bash
python -m unittest discover -s tests -v
```

With the data layout prepared, run the one-step end-to-end protocol check:

```bash
bash scripts/smoke_test_protocol.sh
```

The bundled `ocpmodels/` directory is a source dependency. Run all commands
from the package root.

## Data layout

Prepare labeled and unlabeled LMDB files with the included preprocessing code,
as detailed in `datasets/README.md`. The fixed split manifests are included
under `datasets/manifests/`. The separately distributed data archives are:

- `SemiMat_processed_benchmark_data.tar.gz`: six processed tasks and materialized splits
- `SemiMat_mp5k_unlabeled.tar.gz`: the MP-5k unlabeled pool

SHA256 checksums are distributed alongside the archives.

## One run

The following command trains DimeNet++ MatRank on split 0 and evaluates the
validation-selected checkpoint once on the test split:

```bash
bash scripts/run_one.sh 2d_gap_opt dimenetpp 0 matrank
```

`run_one.sh` accepts:

```text
run_one.sh DATASET BACKBONE SPLIT [ARCH] [GPU]
```

Supported backbones are `schnet`, `dimenetpp`, `et`, and `m3gnet`. Supported
architectures are `supervised`, `pimodel`, `meanteacher`, `mixmatch`, `rda`,
`clss`, `matrank`, and the four documented MatRank ablations. The default is
`matrank`. Set `PYTHON`, `DATA_ROOT`, `UNLABELED_ROOT`, `OUT_ROOT`, or `ULB` in
the environment to override their defaults. The supervised architecture does
not load or iterate over the unlabeled pool.

## Paper experiment launchers

Run the six-task, four-backbone, five-split MatRank grid:

```bash
bash scripts/run_main_benchmark.sh
```

Run the corresponding supervised and semi-supervised baseline grid:

```bash
bash scripts/run_baselines.sh
```

Run the DimeNet++ component ablations on split indices 0--2:

```bash
bash scripts/run_ablation.sh
```

Both launchers are conservative sequential drivers. A cluster may parallelize
independent task-backbone-split jobs without changing the configuration.

## MatterGen experiment

The paper uses structures sampled from the official MP20-pretrained MatterGen
model as an alternative unlabeled pool. Install MatterGen in its own environment
following the upstream instructions, ensure `mattergen-generate` is available,
then generate, validate, and convert up to 5,000 structures:

```bash
bash scripts/prepare_mattergen_pool.sh
```

`PRETRAINED_NAME`, `MODEL_PATH`, `RAW_DIR`, `POOL_DIR`, `BATCH_SIZE`,
`NUM_BATCHES`, `MAX_STRUCTURES`, and `GPU` can be overridden. The conversion
rejects unparsable structures, invalid cells, unsupported elements, non-finite
coordinates, and atom overlaps, and records counts in `summary.json`.

Run the paper-facing DimeNet++ MatRank experiment on all six tasks and splits
0--2 with the prepared pool:

```bash
bash scripts/run_mattergen_experiment.sh
```

This launcher changes only the unlabeled pool; labeled train/validation/test
splits, validation checkpoint selection, and held-out test reporting remain
unchanged.

## Reporting protocol

The scripts do not load the test set while optimizing. Validation MAE selects
`best_checkpoint.pt`; a separate `predict_test` process then loads that frozen
checkpoint, writes prediction-target records with unique sequential sample
indices, and computes test MAE. Source IDs are retained separately when
available. See `PROTOCOL.md`.

## Third-party code

The bundled Open Catalyst Project source is distributed under its MIT license.
See `third_party/OCP_LICENSE.md` and the component notices in
`third_party/ocp_component_licenses/`.

## License

The original SemiMat and MatRank code is released under the MIT License. The
bundled third-party components remain subject to their respective licenses and
notices under `third_party/`.
