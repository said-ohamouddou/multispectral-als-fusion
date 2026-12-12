#!/usr/bin/env bash
# Ablation 2 - FastKAN encoders only, NO cross-scanner context (PointTransformer, 5 seeds).
# Does the whole-tree cross-scanner context matter? use_context: false removes the pooled
# summaries, availability flags, context layer and gate (780 instead of 3,511 parameters).
# Then the 5-model vote: results/paper_plain/pointtransformer_nocontext/voting/.
#
#   bash scripts/ablation_nocontext.sh [seed ...]         (default: 2 4 8 16 32)
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib_paper_runs.sh"
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(2 4 8 16 32)
SUMMARY=logs/ablation_nocontext.log
echo "$(date '+%F %T') start: seeds=${SEEDS[*]}" | tee -a "$SUMMARY"
for SEED in "${SEEDS[@]}"; do
  train_run cfgs/learnable-fusion-paper/pointtransformer_nocontext.yml fastkan "$SEED" "$SUMMARY"
done
"$PYTHON" scripts/vote_pointtransformer.py --backbone pointtransformer_nocontext --methods fastkan --seeds "${SEEDS[@]}"
