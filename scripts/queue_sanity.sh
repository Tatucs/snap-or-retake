#!/usr/bin/env bash
# Sanity queue: scripts/sanity.py for every entry of scripts/queue_list.sh, at
# the entry's micro-batch. One container per config, so a failure in one does
# not stop the rest. Run from the repo root (Git Bash):
#     bash scripts/queue_sanity.sh
#     bash scripts/queue_sanity.sh name1 name2 ...       # only these entries
# A config with a pseudo section whose labels are missing gets them first from
# scripts/pseudo_label.py (log in models/<name>/pseudo_label.log), because
# sanity check 5 reads them; if that fails, the config is skipped.
# Full output per config in models/<name>/sanity.log; a PASS/FAIL summary at the end.
cd "$(dirname "$0")/.." || exit 1
source scripts/queue_list.sh

entries=()
for entry in "${QUEUE[@]}"; do
  parse_entry "$entry"
  if [ $# -eq 0 ] || [[ " $* " == *" $n "* ]]; then entries+=("$entry"); fi
done

declare -A status
for entry in "${entries[@]}"; do
  parse_entry "$entry"
  mkdir -p "models/$n"
  echo "=== $n  micro-batch $micro  $(date '+%F %T')"
  if ! labels_ready "$cfg"; then
    make_labels "$cfg" "models/$n/pseudo_label.log"
    if ! labels_ready "$cfg"; then
      status[$n]="SKIPPED (pseudo-labels could not be made)"
      echo "    ${status[$n]}"
      continue
    fi
  fi
  docker compose run --rm dev python scripts/sanity.py --config "configs/$cfg.yaml" \
    --micro-batch "$micro" > "models/$n/sanity.log" 2>&1
  rc=$?
  case $rc in
    0) status[$n]="PASS" ;;
    1) status[$n]="FAIL" ;;
    *) status[$n]="ERROR (exit $rc)" ;;
  esac
  echo "    ${status[$n]}  $(date '+%F %T')"
done

echo
echo "===================== sanity summary ====================="
for entry in "${entries[@]}"; do
  parse_entry "$entry"
  echo "--- $n: ${status[$n]}"
  grep -E "^  FAIL" "models/$n/sanity.log" 2>/dev/null
done
