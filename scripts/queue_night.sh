#!/usr/bin/env bash
# Overnight queue: 4 folds + pooled OOF per config, one container per config,
# so a crash in one run does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_night.sh
# Results: models/<name>/oof.txt, full output in models/<name>/train.log.
# An entry is "out_folder" (config = configs/<out_folder>.yaml) or "out_folder:config".
# A config with a pseudo section is skipped if its label files are missing.
names=(
  convnext_tiny_avgmaxattn_llrd_wd001     # step 25 + weight decay 0.05 -> 0.01
  convnext_tiny_avgmaxattn_llrd_taps      # step 25 + multi-level pooled head (B1)
  convnext_tiny_avgmaxattn_llrd_aspect    # step 25 + aspect-preserving 1184 x 896 canvas (B2)
  convnext_tiny_avgmaxattn_pseudoens      # step 25 + pseudo-labels, weight 1.0
  convnext_tiny_avgmaxattn_pseudoens_w05  # step 25 + pseudo-labels, weight 0.5
)
for entry in "${names[@]}"; do
  n="${entry%%:*}"; cfg="${entry#*:}"
  labels=$(grep -E '^  labels:' "configs/$cfg.yaml" | awk '{print $2}')
  if [ -n "$labels" ]; then
    for f in manifest.json fold0.csv fold1.csv fold2.csv fold3.csv; do
      if [ ! -f "$labels/$f" ]; then
        echo "=== $n: $labels/$f is missing; skipped"
        continue 2
      fi
    done
  fi
  mkdir -p "models/$n"
  echo "=== $n  $(date '+%F %T')"
  docker compose run --rm dev bash -c "
    for k in 0 1 2 3; do python -m src.train --fold \$k --config configs/$cfg.yaml --out models/$n --micro-batch 8 || exit 1; done
    python scripts/oof.py models/$n | tee models/$n/oof.txt" > "models/$n/train.log" 2>&1
  echo "    exit $?  $(date '+%F %T')  $(tail -1 "models/$n/oof.txt" 2>/dev/null)"
done
