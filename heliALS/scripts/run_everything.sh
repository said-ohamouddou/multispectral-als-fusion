#!/usr/bin/env bash
# Run every HeliALS experiment in order (about 60 h on one GPU):
#   0. preflight check (configs, splits, all seed data)          ~5 min
#   1. main experiment, PointTransformer (4 methods x 5 seeds)    ~13 h
#   2. ablation: fusion type (FastKAN frozen vs MLP vs attention) ~3 h
#   3. main experiment, PointNet, PointNet++, PTv2                ~38 h
#   4. ablation: no learned fusion                                ~3 h
#   5. ablation: FastKAN without context                          ~3 h
#   6. sensitivity: number of FastKAN grids (seed 2)              ~2.5 h
# Stops at the first failure. Finished runs are skipped, so after a stop or a crash
# simply run this script again and it continues where it stopped.
# Progress: logs/run_everything.log
#
#   bash scripts/run_everything.sh
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p logs
LOG=logs/run_everything.log
# Use the project environment even when started outside an activated conda shell
# (e.g. from a background job): every step below reads PYTHON_BIN.
export PYTHON_BIN="${PYTHON_BIN:-python}"

step() {  # step NAME COMMAND...
  local name="$1"; shift
  echo "$(date '+%F %T') START  ${name}" | tee -a "$LOG"
  if "$@"; then
    echo "$(date '+%F %T') DONE   ${name}" | tee -a "$LOG"
  else
    local rc=$?
    echo "$(date '+%F %T') FAILED ${name} (exit ${rc}); fix the problem and run this script again" | tee -a "$LOG"
    exit "$rc"
  fi
}

step "prepare input data" bash scripts/prepare_data.sh
step "0 preflight"                      "$PYTHON_BIN" scripts/preflight_paper.py --full-data --output logs/preflight.json
step "1 main: PointTransformer"         env BACKBONES="pointtransformer" bash scripts/train_all_paper.sh plain
step "2 ablation: fusion type"          bash scripts/ablation_fusion_type.sh
step "3 main: all backbones"            bash scripts/train_all_paper.sh plain
step "4 ablation: no fusion"            bash scripts/ablation_nofusion.sh
step "5 ablation: no context"           bash scripts/ablation_nocontext.sh
step "6 sensitivity: num_grids"         bash scripts/sensitivity_num_grids.sh
echo "$(date '+%F %T') ALL HeliALS EXPERIMENTS FINISHED - results in results/paper_plain/" | tee -a "$LOG"
