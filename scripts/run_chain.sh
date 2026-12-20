#!/usr/bin/env bash
# Runs several stages back to back and stops the pod at the end (or at the first failure).
# Usage: bash scripts/run_chain.sh frozen lrcheck main
cd "$(dirname "$0")/.."
for st in "$@"; do
  AUTOSTOP=0 bash scripts/run_stage.sh "$st" || break
done
echo "chain ended $(date -u +%FT%TZ)" >> logs/chain.status
if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ] && [ "${AUTOSTOP:-1}" = 1 ]; then
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
