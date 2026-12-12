#!/usr/bin/env bash
# Ablation controls (Optech Titan, PointTransformer, five seeds each).
#   nofusion : per-channel input without any learned map        (--fusion none)
#   eqcount  : trained FastKAN on pools with equal real-return counts per channel
#   srcflag  : fixed merged-cloud input + one-hot source channel (10 input channels)
#   nocontext: trained FastKAN without cross-channel context (use_context: false)
#   padcopy: trained FastKAN whose padded rows carry their original's features
#             (pad_features: copy), PointTransformer
# Usage: bash scripts/run_ablation_controls.sh nofusion|eqcount|srcflag|nocontext|padcopy [seed ...]
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib_paper_runs.sh"
if [ "$#" -eq 0 ]; then
  echo "Usage: bash scripts/run_ablation_controls.sh CONTROL [seed ...]" >&2
  exit 2
fi
WHICH="$1"; shift
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(2 4 8 16 32)
SUMMARY=logs/ablation_controls_${WHICH}.log
for SEED in "${SEEDS[@]}"; do
  case "$WHICH" in
    nofusion) train_run cfgs/learnable-fusion-paper/pointtransformer_nofusion.yml none "$SEED" "$SUMMARY" ;;
    eqcount)  train_run cfgs/learnable-fusion-paper/pointtransformer_eqcount.yml fastkan "$SEED" "$SUMMARY" ;;
    nocontext) train_run cfgs/learnable-fusion-paper/pointtransformer_nocontext.yml fastkan "$SEED" "$SUMMARY" ;;
    padcopy)  train_run cfgs/learnable-fusion-paper/pointtransformer_padcopy.yml fastkan "$SEED" "$SUMMARY" ;;
    srcflag)
      dir="experiments/fixed-fusion-paper/pointtransformer_srcflag/paper_seed${SEED}"
      if completed "$dir"; then
        if ! "$PYTHON" scripts/check_run_config.py "$dir" cfgs/fixed-fusion-paper/pointtransformer_srcflag.yml "$SEED"; then
          echo "Completed source-flag run is incompatible: $dir" >&2
          exit 3
        fi
        echo "$(date '+%F %T') srcflag seed ${SEED}: completed, skipping" | tee -a "$SUMMARY"
        continue
      fi
      echo "$(date '+%F %T') srcflag seed ${SEED}: training -> ${dir}" | tee -a "$SUMMARY"
      "$PYTHON" main.py --config cfgs/fixed-fusion-paper/pointtransformer_srcflag.yml --finetune_test --seed "$SEED" \
          --exp_name "paper_seed${SEED}" --num_workers "$NUM_WORKERS" --deterministic \
        && echo "$(date '+%F %T') srcflag seed ${SEED}: done" | tee -a "$SUMMARY" \
        || { rc=$?; echo "$(date '+%F %T') srcflag seed ${SEED}: FAILED" | tee -a "$SUMMARY"; exit "$rc"; } ;;
    *) echo "unknown control $WHICH"; exit 2 ;;
  esac
done
