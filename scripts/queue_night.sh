#!/usr/bin/env bash
# Overnight queue: 4 folds + pooled OOF per config, one container per config,
# so a crash in one run does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_night.sh
# Results: models/<name>/oof.txt, full output in models/<name>/train.log.
# About 2 h per config on the RTX 3060 at 1024 px.
names=(
  convnext_tiny_headlr_dp02         # step 16 + drop path 0.1 -> 0.2
  convnext_tiny_headlr_avgmaxattn   # step 16 + avg + max + attention pooling (attn at the head lr)
  convnext_tiny_headlr_llrd         # step 16 + layer-wise lr decay 0.75
  convnext_tiny_headlr_in22k        # step 16 with ImageNet-22k pretrained weights (timm)
)
for n in "${names[@]}"; do
  mkdir -p "models/$n"
  echo "=== $n  $(date '+%F %T')"
  docker compose run --rm dev bash -c "
    for k in 0 1 2 3; do python -m src.train --fold \$k --config configs/$n.yaml --out models/$n --micro-batch 8 || exit 1; done
    python scripts/oof.py models/$n | tee models/$n/oof.txt" > "models/$n/train.log" 2>&1
  echo "    exit $?  $(date '+%F %T')  $(tail -1 "models/$n/oof.txt" 2>/dev/null)"
done
