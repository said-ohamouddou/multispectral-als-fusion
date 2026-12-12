#!/usr/bin/env bash
# Sensitivity - number of FastKAN basis functions G (num_grids), single seed.
# G = 2, 4, 8, 12, 16. G = 4 is the existing main FastKAN run of that seed (identical
# configuration; exact CUDA replay is not guaranteed), so only the other four are trained.
# Each run's test metrics: experiments/learnable-fusion-paper/pointtransformer_g<G>/fastkan/.
#
#   bash scripts/sensitivity_num_grids.sh [seed]          (default: 2)
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib_paper_runs.sh"
SEED="${1:-2}"
SUMMARY=logs/sensitivity_num_grids.log
echo "$(date '+%F %T') start: seed=${SEED} num_grids=2 4(existing) 8 12 16" | tee -a "$SUMMARY"
for G in 2 8 12 16; do
  train_run "cfgs/learnable-fusion-paper/pointtransformer_g${G}.yml" fastkan "$SEED" "$SUMMARY"
done
