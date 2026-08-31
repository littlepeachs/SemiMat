#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"

"$PYTHON" -m pip install \
  dgl==2.1.0+cu118 \
  --find-links https://data.dgl.ai/wheels/cu118/repo.html
"$PYTHON" -m pip install -r requirements-m3gnet.txt

"$PYTHON" - <<'PY'
import dgl
import matgl

print("dgl", dgl.__version__)
print("matgl", matgl.__version__)
PY
