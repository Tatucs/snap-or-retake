#!/usr/bin/env bash
# Overnight queue: 4 folds + pooled OOF per config, one container per config,
# so a crash in one run does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_night.sh
# The runs and their micro-batches come from scripts/queue_list.sh (run
# queue_fit_check.sh first and write the micro-batches there).
# Results: models/<name>/oof.txt, full output in models/<name>/train.log.
# A config with a pseudo section whose labels are missing gets them first from
# scripts/pseudo_label.py (log in models/<name>/pseudo_label.log); if that fails,
# the config is skipped.
cd "$(dirname "$0")/.." || exit 1
source scripts/queue_list.sh

for entry in "${QUEUE[@]}"; do
  parse_entry "$entry"
  mkdir -p "models/$n"
  if ! labels_ready "$cfg"; then
    make_labels "$cfg" "models/$n/pseudo_label.log"
    if ! labels_ready "$cfg"; then
      echo "=== $n: pseudo-labels could not be made (models/$n/pseudo_label.log); skipped"
      continue
    fi
  fi
  echo "=== $n  micro-batch $micro  $(date '+%F %T')"
  docker compose run --rm dev bash -c "
    for k in 0 1 2 3; do python -m src.train --fold \$k --config configs/$cfg.yaml --out models/$n --micro-batch $micro || exit 1; done
    python scripts/oof.py models/$n | tee models/$n/oof.txt" > "models/$n/train.log" 2>&1
  echo "    exit $?  $(date '+%F %T')  $(tail -1 "models/$n/oof.txt" 2>/dev/null)"
done
