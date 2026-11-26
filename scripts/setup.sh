#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_PYTHON="$ROOT/.venv/bin/python"

if [[ ! -x "$VENV_PYTHON" ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

"$VENV_PYTHON" -m pip install -r requirements.txt

if ! command -v npm >/dev/null 2>&1; then
  echo "npm is required for the PostgreSQL schema check. Install Node.js 20 or newer." >&2
  exit 1
fi

cd "$ROOT/postgres_validation"
npm ci
echo "Setup complete. Activate .venv before running the project."
