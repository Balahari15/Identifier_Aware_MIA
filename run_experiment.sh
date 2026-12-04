#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${VENV_DIR:-}" ]]; then PY="$VENV_DIR/bin/python"; else PY="${PYTHON:-python3}"; fi
export PYTHONNOUSERSITE=1
# The scheduler's CUDA_VISIBLE_DEVICES is inherited unchanged.
exec "$PY" -u "$HERE/run.py" "$@"
