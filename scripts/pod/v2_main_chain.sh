#!/usr/bin/env bash
# Stage 2 (v2 main suite). Usage: v2_main_chain.sh A|B|C|D
# Runs three seeds in sequence into runs_v2/main/, then stops the pod once /workspace/COPIED exists (or after 30 min).
cd "$(dirname "$0")/../.."
export HF_HOME=/workspace/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs_v2/main; mkdir -p $OUT logs_v2
S=logs_v2/main.status
FLAGS="--data data --group_sampling uniform --lr_schedule cosine --ckpt_every 60 --n_tune 300 --n_test 1000 --passage_words 80 --max_new_tokens 64"
stamp() { echo "$* $(date -u +%FT%TZ)" >> $S; }
one() { # name, args...
  name=$1; shift
  [ -f $OUT/$name/result.json ] && return 0
  t0=$(date +%s); stamp START $name
  python scripts/train.py --rollouts "rollouts/*.jsonl" $FLAGS --micro 4 --eval_batch 128 "$@" --out $OUT/$name > logs_v2/$name.log 2>&1; rc=$?
  if [ $rc -ne 0 ] && grep -q "OutOfMemory" logs_v2/$name.log; then
    stamp OOM_FALLBACK $name; mv logs_v2/$name.log logs_v2/$name.oom.log
    python scripts/train.py --rollouts "rollouts/*.jsonl" $FLAGS --micro 2 --eval_batch 64 "$@" --out $OUT/$name > logs_v2/$name.log 2>&1; rc=$?
  fi
  stamp END $name rc=$rc seconds=$(( $(date +%s) - t0 ))
}
case $1 in
  A) stamp START base_v2
     python scripts/evaluate.py --data data --split test --n 1000 --strict_limit --passage_words 80 --max_new_tokens 64 --batch 128 --out $OUT/base_v2 > logs_v2/base_v2.log 2>&1
     stamp END base_v2 rc=$?
     for s in 0 1 2; do one oapl_v2_s$s --arm oapl --length_norm --beta2 0.5 --lr 1e-4 --warmup_frac 0.1 --updates 240 --seed $s; done ;;
  B) for s in 0 1 2; do one ggpo_v2_s$s --arm ggpo --length_norm --beta 0.4 --lr 1e-4 --warmup_frac 0.1 --updates 240 --seed $s; done ;;
  C) for s in 0 1 2; do one tis_v2_s$s --arm tis_grpo --tis_cap 2.0 --kl_coef 0.05 --lr 1e-4 --warmup_frac 0.1 --updates 240 --seed $s; done ;;
  D) for s in 0 1 2; do one imit_v2_480_s$s --arm imit --lr 5e-4 --warmup_frac 0.05 --updates 480 --seed $s; done ;;
esac
stamp ALLDONE
for i in $(seq 1 90); do [ -f /workspace/COPIED ] && break; sleep 20; done
runpodctl stop pod $RUNPOD_POD_ID
