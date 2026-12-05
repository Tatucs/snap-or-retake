#!/usr/bin/env bash
# Prediction queue: for each model folder, average its 4 fold checkpoints into
# submissions/<name>.csv, then run check_submission.py on it. One container per
# name, so a crash in one does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_predict.sh                      # the default list below
#     bash scripts/queue_predict.sh name1 name2 ...      # any models/<name> folders
# Predicts with --batch-size 16 (32 spills out of dedicated GPU memory at 1024 px);
# BATCH=4 bash scripts/queue_predict.sh ... sets another size (the size never changes
# a prediction: eval mode, one photograph at a time through LayerNorm).
# Full output per name in models/<name>/predict.log; a summary of every check is
# printed at the end.
if [ $# -gt 0 ]; then
  names=("$@")
else
  names=(
    convnext_nano_avgmaxattn_llrd
    convnext_nano_avgmaxattn_pseudoens_w05
    convnext_tiny_avgmaxattn_llrd_sq1536
    convnext_tiny_avgmaxattn_pseudoens_w05_sq1536
    convnext_tiny_avgmaxattn_llrd_sq2048
    convnext_tiny_avgmaxattn_pseudoens_w05_sq2048
    convnext_nano_avgmaxattn_llrd_lr3.6e-04
  )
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
  docker compose run --rm dev bash -c "
    python -m src.predict models/$n/*_fold?_*.pt --out submissions/$n.csv --batch-size ${BATCH:-16} || exit 2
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
