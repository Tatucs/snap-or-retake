#!/usr/bin/env bash
# Fit-check queue: for every entry of scripts/queue_list.sh, which micro-batch
# fits this PC's GPU and is fastest (scripts/fit_check.py, with the config's own
# model.grad_checkpoint). One container per config. Run from the repo root
# (Git Bash), with nothing else on the GPU:
#     bash scripts/queue_fit_check.sh
#     bash scripts/queue_fit_check.sh name1 name2 ...    # only these entries
# Full table per config in models/<name>/fit_check.log. The summary at the end
# lists the "fastest that fits" line of each; write those micro-batches into
# scripts/queue_list.sh. Micro-batch sizes tried: $SIZES (default 1 2 4 8 16 32).
cd "$(dirname "$0")/.." || exit 1
source scripts/queue_list.sh
SIZES=${SIZES:-"1 2 4 8 16 32"}

entries=()
for entry in "${QUEUE[@]}"; do
  parse_entry "$entry"
  if [ $# -eq 0 ] || [[ " $* " == *" $n "* ]]; then entries+=("$entry"); fi
done

for entry in "${entries[@]}"; do
  parse_entry "$entry"
  mkdir -p "models/$n"
  echo "=== $n  $(date '+%F %T')"
  docker compose run --rm dev python scripts/fit_check.py --config "configs/$cfg.yaml" \
    --micro-batch $SIZES --grad-checkpoint config > "models/$n/fit_check.log" 2>&1
  echo "    exit $?  $(date '+%F %T')"
done

echo
echo "===================== fit_check summary ====================="
for entry in "${entries[@]}"; do
  parse_entry "$entry"
  result=$(grep -E "fastest that fits|nothing fits" "models/$n/fit_check.log" 2>/dev/null || echo "no result: see the log")
  echo "$n (now $micro): $result"
done
