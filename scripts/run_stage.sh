#!/usr/bin/env bash
# Runs one stage of the experiment unattended, logging to logs/<stage>.log.
# Usage: bash scripts/run_stage.sh <setup|check|frozen|lrcheck|main|seed1|seed2> [args]
#   lrcheck: no args.   main / seed1: four rates in the order imit grpo oapl ggpo;
#   with no rates given they are taken from scripts/pick_lr.py (the learning-rate check).
# AUTOSTOP=1 stops the pod when the stage ends (success or failure), so credit is not burned idle.
set -u
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage=$1; shift || true
mkdir -p logs
log=logs/$stage.log
echo "RUNNING $(date -u +%FT%TZ)" > logs/$stage.status

run() {
  case $stage in
    setup)
      pip install -q -r requirements.txt && python -m pytest tests -q && python scripts/prep_data.py --n_train "${N_TRAIN:-3000}" ;;
    check)
      python scripts/gen_rollouts.py --split train --limit 100 --n_per_q 8 --out check/part0.jsonl ;;
    frozen)
      python scripts/gen_rollouts.py --split train --n_per_q "${N_PER_Q:-16}" --out rollouts/part0.jsonl &&
      python scripts/evaluate.py --out runs/base &&
      python scripts/evaluate.py --no_search --out runs/base_nosearch ;;
    lrcheck)
      for arm in imit grpo oapl ggpo; do for lr in 2e-5 1e-4 5e-4; do
        [ -f lrcheck/${arm}_${lr}/result.json ] && continue
        python scripts/train.py --arm $arm --lr $lr --rollouts "rollouts/*.jsonl" \
          --updates 120 --n_test 0 --out lrcheck/${arm}_${lr} || return 1
      done; done ;;
    main|seed[0-9])
      seed=0; [ "$stage" != main ] && seed=${stage#seed}
      arms=(imit grpo oapl ggpo); i=0
      [ $# -eq 0 ] && set -- $(python scripts/pick_lr.py)
      [ $# -eq 4 ] || { echo "need 4 learning rates"; return 2; }
      echo "learning rates (imit grpo oapl ggpo): $*"
      for lr in "$@"; do
        python scripts/train.py --arm ${arms[$i]} --lr $lr --seed $seed --rollouts "rollouts/*.jsonl" \
          --out runs/${arms[$i]}_s$seed || return 1
        i=$((i+1))
      done ;;
    *) echo "unknown stage $stage"; return 2 ;;
  esac
}

start=$(date +%s)
run "$@" > "$log" 2>&1
code=$?
mins=$(( ($(date +%s) - start) / 60 ))
if [ $code -eq 0 ]; then echo "DONE ${mins}min $(date -u +%FT%TZ)" > logs/$stage.status
else echo "FAILED code=$code ${mins}min $(date -u +%FT%TZ)" > logs/$stage.status; fi
if [ "${AUTOSTOP:-0}" = 1 ] && command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
exit $code
