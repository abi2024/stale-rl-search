#!/usr/bin/env bash
# Follow-up controls run after the three-seed chain (Dec 21). Stops the pod at the end.
#  1. Untrained model told to search more (prompt-only), to separate "searches more" from "searches better".
#  2. OAPL below its original lowest rate, because its best rate (2e-5) was the bottom of the grid.
#     One step down (4e-6); a second (8e-7) only if 4e-6 is the new best. If a lower rate wins,
#     three seeds are run at it under runs/oapl_lo_s*.
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
echo "RUNNING $(date -u +%FT%TZ)" > logs/followup.status
{
  pip install -q -r requirements.txt &&
  python scripts/evaluate.py --system_extra "Always search at least twice before answering." --out runs/base_search2 &&
  python scripts/evaluate.py --system_extra "Always search at least three times before answering." --out runs/base_search3 &&
  python scripts/train.py --arm oapl --lr 4e-6 --rollouts "rollouts/*.jsonl" --updates 120 --n_test 0 --out lrcheck/oapl_4e-6 &&
  best=$(python scripts/pick_lr.py | awk '{print $3}') && echo "OAPL best rate after 4e-6: $best" &&
  if [ "$best" = "4e-06" ]; then
    python scripts/train.py --arm oapl --lr 8e-7 --rollouts "rollouts/*.jsonl" --updates 120 --n_test 0 --out lrcheck/oapl_8e-7 &&
    best=$(python scripts/pick_lr.py | awk '{print $3}') && echo "OAPL best rate after 8e-7: $best"
  fi &&
  if [ "$best" != "2e-05" ]; then
    for seed in 0 1 2; do
      python scripts/train.py --arm oapl --lr $best --seed $seed --rollouts "rollouts/*.jsonl" --out runs/oapl_lo_s$seed || exit 1
    done
  fi
} > logs/followup.log 2>&1
code=$?
if [ $code -eq 0 ]; then echo "DONE $(date -u +%FT%TZ)" > logs/followup.status; else echo "FAILED code=$code $(date -u +%FT%TZ)" > logs/followup.status; fi
if [ "${AUTOSTOP:-1}" = 1 ] && command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then runpodctl stop pod "$RUNPOD_POD_ID"; fi
