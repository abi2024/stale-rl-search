#!/usr/bin/env bash
# Replaces the tail of the first chain: finishes the learning-rate check, adds a third rate (5e-4)
# for every arm, then runs seeds 0-2 and stops the pod.
cd /workspace/stale-rl-search
export HF_HOME=/workspace/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "scripts/train.py" > /dev/null; do sleep 10; done
run() {
  [ -f lrcheck/$1_$2/result.json ] && return 0
  python scripts/train.py --arm $1 --lr $2 --rollouts "rollouts/*.jsonl" --updates 120 --n_test 0 --out lrcheck/$1_$2 >> logs/lrcheck.log 2>&1
}
ok=1
for spec in "oapl 2e-5" "oapl 1e-4" "ggpo 2e-5" "ggpo 1e-4" "imit 5e-4" "grpo 5e-4" "oapl 5e-4" "ggpo 5e-4"; do
  run $spec || { ok=0; break; }
done
if [ $ok = 1 ]; then
  echo "DONE three rates $(date -u +%FT%TZ)" > logs/lrcheck.status
  bash scripts/run_chain.sh main seed1 seed2
else
  echo "FAILED $(date -u +%FT%TZ)" > logs/lrcheck.status
  echo "chain ended: lrcheck failed $(date -u +%FT%TZ)" >> logs/chain.status
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
