#!/usr/bin/env bash
# Verified fresh common-protocol runs. No training starts if preflight fails.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON="${PYTHON_BIN:-python}"
VARIANT="${1:-plain}"
case "$VARIANT" in plain|weighted) ;; *) echo "Use plain or weighted" >&2; exit 2;; esac
mkdir -p logs
bash scripts/prepare_data.sh
"$PYTHON" scripts/preflight_paper.py --full-data --output logs/final_preflight.json
PYTHON_BIN="$PYTHON" bash scripts/train_all_paper.sh "$VARIANT"
