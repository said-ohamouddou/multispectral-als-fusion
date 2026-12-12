#!/usr/bin/env bash
# Optech Titan main experiment (2048 points, PointTransformer's data, splits and training setup):
# fixed baseline + learnable fusion (FastKAN, MLP, attention), 5 seeds, for
# PointTransformer, PointNet, PointNet++ and PointTransformerV2. Completed runs (e.g. the PointTransformer runs) are skipped.
# For each backbone it runs seed by seed, then evaluates.
#
#   bash scripts/train_all_paper.sh [plain|weighted] [seed ...]
#   PYTHON_BIN=/path/to/env/bin/python bash scripts/train_all_paper.sh plain
#   BACKBONES="pointnet pointtransformerv2" METHODS="fixed mlp" EVALUATE=0 bash scripts/train_all_paper.sh weighted 2 4
#
# - main.py builds each seed's split and data the first time that seed is used.
# - Completed runs (final_metrics.json status "completed", trained with the current
#   configuration per scripts/check_run_config.py) are skipped, so the
#   script can be re-run after an interruption.
# - A run of the same method/seed that is still training elsewhere is waited
#   for instead of being started twice.
# - After each backbone: 5-model voting, paper metrics (LaTeX/PDF) and curves for
#   every finished method, in results/paper_<variant>/<backbone>/.
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON="${PYTHON_BIN:-python}"
VARIANT="${1:-plain}"
shift || true
SEEDS=("$@")
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(2 4 8 16 32)
read -r -a METHOD_LIST <<< "${METHODS:-fixed fastkan mlp attention}"
read -r -a BACKBONE_LIST <<< "${BACKBONES:-pointtransformer pointnet pointnet2 pointtransformerv2}"
for B in "${BACKBONE_LIST[@]}"; do
  case "$B" in pointtransformer|pointnet|pointnet2|pointtransformerv2) ;;
    *) echo "Unknown backbone '$B' (use pointtransformer, pointnet, pointnet2, pointtransformerv2)" >&2; exit 2 ;; esac
done
EVALUATE="${EVALUATE:-1}"
NUM_WORKERS="${NUM_WORKERS:-8}"

case "$VARIANT" in
  plain)    SUFFIX="" ;;
  weighted) SUFFIX="_weighted" ;;
  *) echo "Unknown variant '$VARIANT' (use plain or weighted)" >&2; exit 2 ;;
esac
for M in "${METHOD_LIST[@]}"; do
  case "$M" in fixed|fastkan|mlp|attention) ;; *) echo "Unknown method '$M'" >&2; exit 2 ;; esac
done

mkdir -p logs
SUMMARY="logs/train_all_paper_${VARIANT}.log"
echo "$(date '+%F %T') start: variant=${VARIANT} backbones=${BACKBONE_LIST[*]} seeds=${SEEDS[*]} methods=${METHOD_LIST[*]}" | tee -a "$SUMMARY"

active() {  # a matching main.py that is running (stopped/zombie processes are ignored)
  local pid
  for pid in $(pgrep -f -- "$1"); do
    case "$(ps -o stat= -p "$pid" 2>/dev/null)" in T*|Z*|"") ;; *) return 0 ;; esac
  done
  return 1
}

completed() {  # $1 = experiment folder
  [ -f "$1/final_metrics.json" ] && grep -q '"status": *"completed"' "$1/final_metrics.json"
}

for BB in "${BACKBONE_LIST[@]}"; do
  NAME="${BB}${SUFFIX}"
  for SEED in "${SEEDS[@]}"; do
    for M in "${METHOD_LIST[@]}"; do
      EXP="paper_seed${SEED}"
      TAG="${BB} ${M} seed ${SEED}"
      if [ "$M" = fixed ]; then
        CONFIG="cfgs/fixed-fusion-paper/${NAME}.yml"
        DIR="experiments/fixed-fusion-paper/${NAME}/${EXP}"
        ARGS=(--config "$CONFIG")
        PATTERN="main.py --config ${CONFIG} .*--seed ${SEED} --exp_name ${EXP}( |$)"
      else
        CONFIG="cfgs/learnable-fusion-paper/${NAME}.yml"
        DIR="experiments/learnable-fusion-paper/${NAME}/${M}/${EXP}"
        ARGS=(--config "$CONFIG" --fusion "$M")
        PATTERN="main.py --config ${CONFIG} --fusion ${M} .*--seed ${SEED} --exp_name ${EXP}( |$)"
      fi

      while active "$PATTERN"; do
        echo "$(date '+%F %T') ${TAG}: already training elsewhere, waiting..."
        sleep 300
      done
      if completed "$DIR"; then
        CHECK=("$DIR" "$CONFIG" "$SEED"); [ "$M" = fixed ] || CHECK+=(--fusion "$M")
        if ! "$PYTHON" scripts/check_run_config.py "${CHECK[@]}" 2>/dev/null; then
          echo "$(date '+%F %T') ${TAG}: STOP - completed run was trained with a different configuration" | tee -a "$SUMMARY"
          echo "Move or rename ${DIR} (or restore the config) before re-running." | tee -a "$SUMMARY"
          exit 3
        fi
        echo "$(date '+%F %T') ${TAG}: completed, skipping (${DIR})" | tee -a "$SUMMARY"
        continue
      fi

      echo "$(date '+%F %T') ${TAG}: training -> ${DIR}" | tee -a "$SUMMARY"
      RC=0
      "$PYTHON" main.py "${ARGS[@]}" --finetune_test --seed "$SEED" --exp_name "$EXP" \
          --num_workers "$NUM_WORKERS" --deterministic || RC=$?
      if [ "$RC" -eq 0 ]; then
        echo "$(date '+%F %T') ${TAG}: done" | tee -a "$SUMMARY"
      else
        echo "$(date '+%F %T') ${TAG}: FAILED (exit ${RC}), stopping" | tee -a "$SUMMARY"
        exit "$RC"
      fi
    done
  done

  if [ "$EVALUATE" = 1 ]; then
    echo "$(date '+%F %T') ${BB}: voting, paper metrics and curves (${VARIANT})" | tee -a "$SUMMARY"
    COMMON=(--backbone "$BB" --variant "$VARIANT" --seeds "${SEEDS[@]}" --methods "${METHOD_LIST[@]}")
    "$PYTHON" scripts/vote_pointtransformer.py "${COMMON[@]}"
    echo "${BB}: results in results/paper_${VARIANT}/${BB}/" | tee -a "$SUMMARY"
  fi
done
echo "$(date '+%F %T') finished" | tee -a "$SUMMARY"
