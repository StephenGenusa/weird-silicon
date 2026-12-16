#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
if [[ ! -x "$py" ]]; then
    uv venv .venv --python 3.12
fi
if ! "$py" -c 'import torch,numpy,PIL,scipy' 2>/dev/null; then
    uv pip install --python "$py" -r core/requirements.txt
fi
"$py" core/test_avc.py
"$py" core/test_model.py
exec "$py" core/run.py "$@"
