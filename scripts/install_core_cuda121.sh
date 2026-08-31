#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"

"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install \
  torch==2.1.0+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
"$PYTHON" -m pip install \
  torch-scatter==2.1.2+pt21cu121 \
  torch-sparse==0.6.18+pt21cu121 \
  torch-cluster==1.6.3+pt21cu121 \
  --find-links https://data.pyg.org/whl/torch-2.1.0+cu121.html
"$PYTHON" -m pip install -r requirements.txt

"$PYTHON" - <<'PY'
import torch
import torch_cluster
import torch_geometric
import torch_scatter
import torch_sparse

print("torch", torch.__version__)
print("torch_geometric", torch_geometric.__version__)
print("torch_scatter", torch_scatter.__version__)
print("torch_sparse", torch_sparse.__version__)
print("torch_cluster", torch_cluster.__version__)
PY
