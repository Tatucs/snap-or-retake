#!/usr/bin/env bash
# Overnight queue: 4 folds + pooled OOF per config, one container per config,
# so a crash in one run does not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_night.sh
# Results: models/<name>/oof.txt, full output in models/<name>/train.log.
# An entry is "out_folder" (config = configs/<out_folder>.yaml) or "out_folder:config".
# A config with a pseudo section is skipped if its label files are missing.
names=(
  convnext_nano_avgmaxattn_llrd                  # step 25 with ConvNeXt-Nano
  convnext_nano_avgmaxattn_pseudoens_w05         # step 34 with ConvNeXt-Nano
  convnext_tiny_avgmaxattn_llrd_sq1536           # step 25 at a 1536 square, native photos
  convnext_tiny_avgmaxattn_pseudoens_w05_sq1536  # step 34 at a 1536 square, native photos
  convnext_tiny_avgmaxattn_llrd_sq2048           # step 25 at a 2048 square, native photos (fit_check first)
  convnext_tiny_avgmaxattn_pseudoens_w05_sq2048  # step 34 at a 2048 square, native photos (fit_check first)
  convnext_nano_avgmaxattn_llrd_lr3.6e-04        # Nano step 25 with lr x 0.2 (range test)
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
