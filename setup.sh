#!/usr/bin/env bash
# Use a clean overlay venv while retaining the official container CUDA/PyTorch build.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BASE_PYTHON="${BASE_PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-}"
WHEELHOUSE="${WHEELHOUSE:-}"
ONLINE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv) VENV_DIR="$2"; shift 2;;
    --wheelhouse) WHEELHOUSE="$2"; shift 2;;
    --online) ONLINE=1; shift;;
    *) echo "Unknown setup argument: $1" >&2; exit 2;;
  esac
done
: "${VENV_DIR:?Pass --venv /writable/storage/venv or set VENV_DIR}"
export PYTHONNOUSERSITE=1
TORCH_VERSION="$("$BASE_PYTHON" -c 'import torch; print(torch.__version__)')"
"$BASE_PYTHON" -m venv --system-site-packages "$VENV_DIR"
PY="$VENV_DIR/bin/python"
CONSTRAINT="$VENV_DIR/torch-constraint.txt"
printf 'torch==%s\n' "$TORCH_VERSION" > "$CONSTRAINT"
PIP_ARGS=(--disable-pip-version-check --no-cache-dir --constraint "$CONSTRAINT")
if [[ "$ONLINE" == 0 ]]; then PIP_ARGS+=(--no-index); fi
if [[ -n "$WHEELHOUSE" ]]; then PIP_ARGS+=(--find-links "$WHEELHOUSE"); fi
"$PY" -m pip install "${PIP_ARGS[@]}" -r "$HERE/requirements.txt"
"$PY" -m pip check
"$PY" - "$TORCH_VERSION" <<'PY'
import sys, torch
assert torch.__version__==sys.argv[1], 'PyTorch changed unexpectedly'
print('PyTorch:',torch.__version__,'CUDA build:',torch.version.cuda)
PY
"$PY" -m pip freeze --all > "$VENV_DIR/environment.freeze.txt"
echo "Environment ready: $PY"
