#!/usr/bin/env bash
# The one list of runs for every queue: sourced by queue_fit_check.sh, queue_sanity.sh,
# queue_night.sh and queue_predict.sh, so the four always agree.
#
# One entry per line: "out_folder micro_batch [config]"
#   out_folder   models/<out_folder>; also the config name when [config] is left out
#   micro_batch  photographs per forward pass on THIS PC: read it from
#                models/<out_folder>/fit_check.log ("fastest that fits") and write it here.
#                It must divide train.batch_size (32). Training (gradient accumulation),
#                sanity and prediction all use it. For ConvNeXt it changes only memory and speed.
#   config       configs/<config>.yaml, when it differs from out_folder
QUEUE=(
  "convnext_nano_avgmaxattn_llrd                  8"   # step 25 with ConvNeXt-Nano
  "convnext_nano_avgmaxattn_pseudoens_w05         8"   # step 34 with ConvNeXt-Nano
  "convnext_tiny_avgmaxattn_llrd_sq1536           8"   # step 25 at a 1536 square, native photos
  "convnext_tiny_avgmaxattn_pseudoens_w05_sq1536  8"   # step 34 at a 1536 square, native photos
  "convnext_tiny_avgmaxattn_llrd_sq2048           8"   # step 25 at a 2048 square, native photos (fit_check first)
  "convnext_tiny_avgmaxattn_pseudoens_w05_sq2048  8"   # step 34 at a 2048 square, native photos (fit_check first)
  "convnext_nano_avgmaxattn_llrd_lr3.6e-04        8"   # Nano step 25 with lr x 0.2 (range test)
  "convnext_tiny_avgmaxattn_pseudoens_w05_bce     8"   # step 34 with BCE loss (soft target y)
  "convnext_tiny_avgmaxattn_pseudoens2_w05        8"   # step 34 with round-2 pseudo-labels (teacher: steps 33+34+37+38)
  "convnext_tiny_avgmaxattn_pseudoens_w05_distill05 8" # step 34 with soft targets, alpha 0.5 (teacher: steps 33+34+37+38 OOF)
  "convnext_tiny_avgmaxattn_llrd_bce              8"   # step 25 with BCE loss (soft target y)
  "convnext_tiny_avgmaxattn_llrd_distill05        8"   # step 25 with soft targets, alpha 0.5 (teacher: steps 33+34+37+38 OOF)
)

# Batch size of scripts/pseudo_label.py when a queue makes missing pseudo-labels.
# It predicts with every teacher, the 2048 px one too: keep it small on 6 GB.
PSEUDO_BATCH=${PSEUDO_BATCH:-4}

# parse_entry "<entry>": sets $n (out folder), $micro and $cfg (config name).
parse_entry() {
  read -r n micro cfg <<< "$1"
  cfg="${cfg:-$n}"
}

# micro_of <out_folder>: the entry's micro-batch, empty when the folder is not in QUEUE.
micro_of() {
  local e
  for e in "${QUEUE[@]}"; do
    parse_entry "$e"
    if [ "$n" = "$1" ]; then echo "$micro"; return; fi
  done
}

# labels_dir <config>: the config's pseudo.labels folder, empty without a pseudo section.
labels_dir() {
  grep -E '^  labels:' "configs/$1.yaml" | awk '{print $2}'
}

# labels_ready <config>: true when the config needs no pseudo-labels or all its files exist.
labels_ready() {
  local d f
  d=$(labels_dir "$1")
  [ -z "$d" ] && return 0
  for f in manifest.json fold0.csv fold1.csv fold2.csv fold3.csv foldall.csv; do
    [ -f "$d/$f" ] || return 1
  done
}

# make_labels <config> <log>: run scripts/pseudo_label.py for a config whose labels are missing.
make_labels() {
  echo "    pseudo-labels missing: making $(labels_dir "$1") (batch $PSEUDO_BATCH)"
  docker compose run --rm dev python scripts/pseudo_label.py --config "configs/$1.yaml" \
    --batch-size "$PSEUDO_BATCH" >> "$2" 2>&1
}
