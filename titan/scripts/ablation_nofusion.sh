#!/usr/bin/env bash
# Ablation 1 - per-scanner input WITHOUT learned fusion (PointTransformer, 5 seeds).
# Is the gain of learnable fusion due to the learned fusion or to the different input
# pipeline (per-scanner pools)? Same data, splits and training as the main
# PointTransformer runs; fusion type "none" (0 parameters). Then the 5-model vote:
# results/paper_plain/pointtransformer_nofusion/voting/.
#
#   bash scripts/ablation_nofusion.sh [seed ...]          (default: 2 4 8 16 32)
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib_paper_runs.sh"
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(2 4 8 16 32)
SUMMARY=logs/ablation_nofusion.log
echo "$(date '+%F %T') start: seeds=${SEEDS[*]}" | tee -a "$SUMMARY"
for SEED in "${SEEDS[@]}"; do
  train_run cfgs/learnable-fusion-paper/pointtransformer_nofusion.yml none "$SEED" "$SUMMARY"
done
"$PYTHON" scripts/vote_pointtransformer.py --backbone pointtransformer_nofusion --methods none --seeds "${SEEDS[@]}"
