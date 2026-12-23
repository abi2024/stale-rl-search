#!/usr/bin/env bash
# Extension runs. Usage: v2_ext_chain.sh E1|E23
# Reads runs_v2/main/*/best_adapter; writes only under runs_v2/ext/. Stops the pod when results are copied, or after 10 min.
cd "$(dirname "$0")/../.."
export HF_HOME=/workspace/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=runs_v2/ext; mkdir -p $OUT/ood_2wiki logs_v2
S=logs_v2/ext.status
stamp() { echo "$* $(date -u +%FT%TZ)" >> $S; }
ood() { # name, adapter folder or empty
  [ -f $OUT/ood_2wiki/$1/result.json ] && return 0
  E="python scripts/evaluate.py --data data_2wiki --split test --n 1000 --strict_limit --passage_words 80 --max_new_tokens 64 --adapter=$2 --out $OUT/ood_2wiki/$1"
  stamp START ood_$1
  $E --batch 128 > logs_v2/ood_$1.log 2>&1; rc=$?
  if [ $rc -ne 0 ] && grep -q OutOfMemory logs_v2/ood_$1.log; then stamp OOM_FALLBACK ood_$1; $E --batch 64 > logs_v2/ood_$1.log 2>&1; rc=$?; fi
  stamp END ood_$1 rc=$rc
}
FLAGS="--data data --lr_schedule cosine --ckpt_every 60 --n_tune 300 --n_test 1000 --passage_words 80 --max_new_tokens 64"
one() { name=$1; shift
  [ -f $OUT/$name/result.json ] && return 0
  t0=$(date +%s); stamp START $name
  python scripts/train.py --rollouts "rollouts/*.jsonl" $FLAGS --micro 4 --eval_batch 128 "$@" --out $OUT/$name > logs_v2/$name.log 2>&1; rc=$?
  if [ $rc -ne 0 ] && grep -q OutOfMemory logs_v2/$name.log; then
    stamp OOM_FALLBACK $name; mv logs_v2/$name.log logs_v2/$name.oom.log
    python scripts/train.py --rollouts "rollouts/*.jsonl" $FLAGS --micro 2 --eval_batch 64 "$@" --out $OUT/$name > logs_v2/$name.log 2>&1; rc=$?
  fi
  stamp END $name rc=$rc seconds=$(( $(date +%s) - t0 ))
}
allpos() { one imit_allpos_s$1 --arm imit --group_sampling all_positive --lr 5e-4 --warmup_frac 0.05 --updates 480 --seed $1; }
warm() { one imit_to_oapl_s$1 --arm oapl --init_adapter runs_v2/main/imit_v2_480_s$1/best_adapter --length_norm --beta2 0.5 --lr 5e-5 --warmup_frac 0.1 --group_sampling uniform --updates 120 --seed $1; }
case $1 in
  E1) ood base_v2 ""
      for a in imit_v2_480 tis_v2 oapl_v2 ggpo_v2; do for s in 0 1 2; do ood ${a}_s$s runs_v2/main/${a}_s$s/best_adapter; done; done
      allpos 2 ;;
  E23)  # one pod with two GPUs; the queues are balanced so neither GPU sits idle for long
      ( export CUDA_VISIBLE_DEVICES=0; warm 0; warm 1; allpos 0 ) &
      ( export CUDA_VISIBLE_DEVICES=1; warm 2; allpos 1 ) &
      wait ;;
esac
stamp ALLDONE
for i in $(seq 1 30); do [ -f /workspace/COPIED ] && break; sleep 20; done
runpodctl stop pod $RUNPOD_POD_ID
