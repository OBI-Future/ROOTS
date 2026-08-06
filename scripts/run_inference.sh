#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Keep downloaded data and weights outside the Python environment while making
# relative paths in configs/inference.yaml deterministic.
export ROOTS_HOME="${ROOTS_HOME:-${PROJECT_DIR}}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  echo "Activate the roots environment before running this script." >&2
  exit 1
fi

exec "${PYTHON_BIN}" "${PROJECT_DIR}/run_roots.py" \
  --config "${PROJECT_DIR}/configs/inference.yaml" \
  "$@"
