cd /workspace/stale-rl-search
export HF_HOME=/workspace/hf
for arm in oapl grpo ggpo imit; do
  python scripts/train.py --arm $arm --lr 2e-5 --rollouts check/part0.jsonl --updates 6 --ckpt_every 6 --n_tune 60 --n_test 0 --out smoke/$arm > logs/smoke_$arm.log 2>&1 || echo "FAILED $arm" >> logs/smoke.status
done
echo ALLDONE >> logs/smoke.status
