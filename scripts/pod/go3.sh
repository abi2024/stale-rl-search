#!/usr/bin/env bash
# Finishes the learning-rate check. Any arm whose best rate is the top of the grid gets one more
# rate (2.5e-3) so its optimum is bracketed. Then seeds 0-2 run and the pod stops.
cd /workspace/stale-rl-search
export HF_HOME=/workspace/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "scripts/train.py" > /dev/null; do sleep 10; done
fail() { echo "FAILED $(date -u +%FT%TZ)" > logs/lrcheck.status; echo "chain ended: lrcheck failed" >> logs/chain.status; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
one() {
  [ -f lrcheck/$1_$2/result.json ] && return 0
  python scripts/train.py --arm $1 --lr $2 --rollouts "rollouts/*.jsonl" --updates 120 --n_test 0 --out lrcheck/$1_$2 >> logs/lrcheck.log 2>&1
}
one ggpo 5e-4 || fail
for arm in $(python /workspace/top_edge.py); do
  one $arm 2.5e-3 || fail
done
echo "DONE $(date -u +%FT%TZ) rates: $(python scripts/pick_lr.py)" > logs/lrcheck.status
bash scripts/run_chain.sh main seed1 seed2
