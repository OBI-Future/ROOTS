#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

export ROOTS_HOME="${ROOTS_HOME:-${PROJECT_DIR}}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  echo "Activate the roots environment before running this script." >&2
  exit 1
fi

cd "${PROJECT_DIR}"
exec "${PYTHON_BIN}" -m roots.superclass_generation "$@"
