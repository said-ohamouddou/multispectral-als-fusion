# Shared helpers for the PointTransformer ablation / sensitivity launchers (sourced, not run).
# Same behaviour as scripts/train_all_paper.sh: completed runs are skipped only if their saved
# configuration matches (scripts/check_run_config.py), duplicate runs are waited for, and each
# run saves ckpt-best.pth, ckpt-last.pth, metrics_history.json, final_metrics.json,
# test_predictions.json and run_metadata.json in its experiment folder.

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON="${PYTHON_BIN:-python}"
NUM_WORKERS="${NUM_WORKERS:-8}"
mkdir -p logs

active() {  # a matching main.py that is running (stopped/zombie processes are ignored)
  local pid
  for pid in $(pgrep -f -- "$1"); do
    # same project only: both projects use the same relative config paths
    [ "$(readlink -f "/proc/$pid/cwd" 2>/dev/null)" = "$PROJECT_DIR" ] || continue
    case "$(ps -o stat= -p "$pid" 2>/dev/null)" in T*|Z*|"") ;; *) return 0 ;; esac
  done
  return 1
}

completed() {
  [ -f "$1/final_metrics.json" ] && grep -q '"status": *"completed"' "$1/final_metrics.json"
}

# train_run CONFIG FUSION SEED SUMMARY_LOG  -> trains (or skips) one run of the learnable-fusion runner
train_run() {
  local config="$1" fusion="$2" seed="$3" summary="$4"
  local name exp dir tag rc=0
  name="$(basename "$config" .yml)"
  exp="paper_seed${seed}"
  dir="experiments/learnable-fusion-paper/${name}/${fusion}/${exp}"
  tag="${name} ${fusion} seed ${seed}"
  while active "main.py --config ${config} --fusion ${fusion} .*--seed ${seed} --exp_name ${exp}( |$)"; do
    echo "$(date '+%F %T') ${tag}: already training elsewhere, waiting..."; sleep 300
  done
  if completed "$dir"; then
    if ! "$PYTHON" scripts/check_run_config.py "$dir" "$config" "$seed" --fusion "$fusion" 2>/dev/null; then
      echo "$(date '+%F %T') ${tag}: STOP - completed run was trained with a different configuration (${dir})" | tee -a "$summary"
      exit 3
    fi
    echo "$(date '+%F %T') ${tag}: completed, skipping (${dir})" | tee -a "$summary"
    return 0
  fi
  echo "$(date '+%F %T') ${tag}: training -> ${dir}" | tee -a "$summary"
  "$PYTHON" main.py --config "$config" --fusion "$fusion" --finetune_test --seed "$seed" --exp_name "$exp" \
      --num_workers "$NUM_WORKERS" --deterministic || rc=$?
  if [ "$rc" -eq 0 ]; then echo "$(date '+%F %T') ${tag}: done" | tee -a "$summary"
  else echo "$(date '+%F %T') ${tag}: FAILED (exit ${rc})" | tee -a "$summary"; fi
  return "$rc"
}
