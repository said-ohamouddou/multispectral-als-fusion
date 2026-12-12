#!/usr/bin/env bash
# Ablation - fusion type (Optech Titan, PointTransformer, 5 seeds):
#   Fixed            : fixed input (main experiment run)
#   FastKAN          : learnable FastKAN fusion, trained (main experiment run)
#   MLP / Attention  : parameter-matched learnable fusions (main experiment runs)
#   <fusion> frozen  : FastKAN, MLP and attention each frozen at their random initialization
#                      for all 200 epochs; only the backbone is trained (15 runs, trained here)
# Do the learned fusion weights matter (trained vs frozen, per fusion type), and does the
# fusion operator matter (FastKAN vs MLP vs attention)?
# Needs the main PointTransformer runs (fixed, fastkan, mlp, attention) of the same seeds.
# Votes: results/paper_plain/pointtransformer_frozen/voting/.
#
#   bash scripts/ablation_fusion_type.sh [seed ...]       (default: 2 4 8 16 32)
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib_paper_runs.sh"
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(2 4 8 16 32)
SUMMARY=logs/ablation_fusion_type.log
echo "$(date '+%F %T') start: seeds=${SEEDS[*]}" | tee -a "$SUMMARY"
for FUSION in fastkan mlp attention; do
  for SEED in "${SEEDS[@]}"; do
    train_run cfgs/learnable-fusion-paper/pointtransformer_frozen.yml "$FUSION" "$SEED" "$SUMMARY"
  done
done
"$PYTHON" scripts/vote_pointtransformer.py --backbone pointtransformer_frozen --methods fastkan mlp attention --seeds "${SEEDS[@]}"
"$PYTHON" scripts/vote_pointtransformer.py --backbone pointtransformer --methods fixed fastkan mlp attention --seeds "${SEEDS[@]}"
