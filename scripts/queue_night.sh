#!/usr/bin/env bash
# Overnight queue: 4 folds + pooled OOF per config, one container per config,
# so a crash in one run does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_night.sh
# Results: models/<name>/oof.txt, full output in models/<name>/train.log.
# About 2 h per config on the RTX 3060 at 1024 px.
# Each config is step 22 (convnext_tiny_headlr_avgmaxattn) + one change; 5 configs
# take about 10 h, so the last one (wd02) may finish in the morning.
# An entry is "out_folder" (config = configs/<out_folder>.yaml) or "out_folder:config".
# The first entry reruns step 22 unchanged into its own folder, as the same-machine
# baseline for the steps below (the laptop's models/convnext_tiny_headlr_avgmaxattn
# is left untouched).
names=(
  convnext_tiny_headlr_avgmaxattn_4090:convnext_tiny_headlr_avgmaxattn  # step 22 rerun, baseline
  convnext_tiny_avgmaxattn_llrd     # step 22 + layer-wise lr decay 0.75
  convnext_tiny_avgmaxattn_vflip    # step 22 + up-down mirror augmentation
  convnext_tiny_avgmaxattn_drop03   # step 22 + head dropout 0.0 -> 0.3
  convnext_tiny_avgmaxattn_wd001    # step 22 + weight decay 0.05 -> 0.01
  convnext_tiny_avgmaxattn_wd02     # step 22 + weight decay 0.05 -> 0.2
)
for entry in "${names[@]}"; do
  n="${entry%%:*}"; cfg="${entry#*:}"
  mkdir -p "models/$n"
  echo "=== $n  $(date '+%F %T')"
  docker compose run --rm dev bash -c "
    for k in 0 1 2 3; do python -m src.train --fold \$k --config configs/$cfg.yaml --out models/$n --micro-batch 8 || exit 1; done
    python scripts/oof.py models/$n | tee models/$n/oof.txt" > "models/$n/train.log" 2>&1
  echo "    exit $?  $(date '+%F %T')  $(tail -1 "models/$n/oof.txt" 2>/dev/null)"
done
