#!/usr/bin/env bash
# Prediction queue: for each model folder, average its 4 fold checkpoints into
# submissions/<name>.csv, then run check_submission.py on it. One container per
# name, so a crash in one does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_predict.sh                      # every entry of scripts/queue_list.sh
#     bash scripts/queue_predict.sh name1 name2 ...      # any models/<name> folders
# Predicts with the entry's micro-batch from scripts/queue_list.sh (a name not in
# that list: 8); BATCH=4 bash scripts/queue_predict.sh ... sets one size for all
# (the size never changes a prediction: eval mode, one photograph at a time
# through LayerNorm).
# Full output per name in models/<name>/predict.log; a summary of every check is
# printed at the end.
cd "$(dirname "$0")/.." || exit 1
source scripts/queue_list.sh
if [ $# -gt 0 ]; then
  names=("$@")
else
  names=()
  for entry in "${QUEUE[@]}"; do
    parse_entry "$entry"
    names+=("$n")
  done
fi

mkdir -p submissions
declare -A status
for n in "${names[@]}"; do
  echo "=== $n  $(date '+%F %T')"
  if ! compgen -G "models/$n/*_fold?_*.pt" > /dev/null; then
    echo "    no fold checkpoints in models/$n, skipped"
    status[$n]="SKIPPED (no checkpoints)"
    continue
  fi
  m=$(micro_of "$n")
  bs=${BATCH:-${m:-8}}
  echo "    batch size $bs"
  docker compose run --rm dev bash -c "
    python -m src.predict models/$n/*_fold?_*.pt --out submissions/$n.csv --batch-size $bs || exit 2
    python scripts/check_submission.py submissions/$n.csv" > "models/$n/predict.log" 2>&1
  rc=$?
  case $rc in
    0) status[$n]="OK" ;;
    1) status[$n]="CHECK FAILED" ;;
    2) status[$n]="PREDICT FAILED" ;;
    *) status[$n]="ERROR (exit $rc)" ;;
  esac
  echo "    ${status[$n]}  $(date '+%F %T')"
done

echo
echo "===================== check_submission summary ====================="
for n in "${names[@]}"; do
  echo "--- $n: ${status[$n]}"
  log="models/$n/predict.log"
  if [ -f "$log" ]; then
    # check_submission.py output: stats line, PROBLEM lines, verdict.
    grep -E "^submissions/|^PROBLEM:|OK to upload|DO NOT UPLOAD" "$log" \
      || tail -5 "$log"
  fi
done
