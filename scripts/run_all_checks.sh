#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python3"
fi

"$PYTHON_BIN" scripts/verify_upstream.py
"$PYTHON_BIN" src/run_project.py
"$PYTHON_BIN" src/evaluate_models.py
"$PYTHON_BIN" -m pytest -q
"$PYTHON_BIN" scripts/validate_postgresql.py
"$PYTHON_BIN" scripts/audit_evidence.py
