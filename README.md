# SemiMat and MatRank Reproducibility Code

This repository contains the training framework for MatRank, a
semi-supervised regression method for materials property prediction.
It contains source code and configurations only. Datasets, checkpoints, logs,
predictions, and reported result files are intentionally excluded.

## Included scope

- Final MatRank (`matrank`) and the four component ablations reported in the paper
- SchNet, DimeNet++, ET, and M3GNet backbone configurations
- Fixed five-split manifests for all six benchmark tasks
- CSV-to-LMDB preprocessing and split-materialization code
- Validation-based checkpoint selection followed by a separate test pass
- The local Open Catalyst Project runtime modules required by this code

Development variants, OOD experiment code, data, predictions, and result files
are not part of this package.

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
under `datasets/manifests/`; no materials records are redistributed.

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

Supported backbones are `schnet`, `dimenetpp`, `et`, and `m3gnet`. The default
architecture is `matrank`. Set `PYTHON`, `DATA_ROOT`, `UNLABELED_ROOT`,
`OUT_ROOT`, or `ULB` in the environment to override their defaults.

## Paper experiment launchers

Run the six-task, four-backbone, five-split MatRank grid:

```bash
bash scripts/run_main_benchmark.sh
```

Run the DimeNet++ component ablations on split indices 0--2:

```bash
bash scripts/run_ablation.sh
```

Both launchers are conservative sequential drivers. A cluster may parallelize
independent task-backbone-split jobs without changing the configuration.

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
