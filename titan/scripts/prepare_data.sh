#!/usr/bin/env bash
# Build or reuse all five seed datasets before validating the full experiment setup.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON_BIN:-python}"
"$PYTHON" preprocessing/preprocess_paper_fixed.py prepare
"$PYTHON" preprocessing/preprocess_paper_fixed.py seed --seeds 2 4 8 16 32
"$PYTHON" preprocessing/preprocess_paper_fixed.py sensors --seeds 2 4 8 16 32
