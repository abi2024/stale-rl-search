#!/usr/bin/env bash
# CPU-only smoke test of the v2 code paths: a tiny random model, toy data, 2 updates per arm.
# Rewards are fabricated (alternating 0/1) because a random model never answers correctly;
# this checks that the code runs, not that anything learns.
set -euo pipefail
cd "$(dirname "$0")/.."
T=${1:-/tmp/smoke_v2}
rm -rf "$T"; python scripts/make_tiny.py "$T" >/dev/null
python scripts/gen_rollouts.py --model "$T/model" --data "$T/data" --n_per_q 8 --batch 16 --max_new_tokens 8 \
    --out "$T/raw.jsonl" >/dev/null 2>&1
python - "$T" <<'PY'
import json, sys
T = sys.argv[1]
with open(T + "/raw.jsonl") as f, open(T + "/rollouts.jsonl", "w") as g:
    for i, l in enumerate(f):
        r = json.loads(l); r["reward"] = float(i % 2); g.write(json.dumps(r) + "\n")
PY
for arm in imit grpo tis_grpo oapl ggpo; do
  python scripts/train.py --arm $arm --rollouts "$T/rollouts.jsonl" --model "$T/model" --data "$T/data" \
      --lr 1e-2 --m 4 --updates 2 --groups_per_update 2 --ckpt_every 2 --n_tune 4 --n_test 4 \
      --lora_r 4 --lora_targets c_attn --eval_batch 4 --max_new_tokens 8 \
      --length_norm --lr_schedule cosine --warmup_frac 0.5 --out "$T/run_$arm" >"$T/$arm.log" 2>&1 \
      || { echo "ARM $arm FAILED"; tail -20 "$T/$arm.log"; exit 1; }
  echo "=== $arm ==="
  cat "$T/run_$arm/train_metrics.jsonl"
  python - "$T/run_$arm" <<'PY'
import json, sys
d = sys.argv[1]
c = json.load(open(d + "/result.json"))["config"]
print("config: group_sampling=%s loss_kwargs=%s lr_schedule=%s warmup_frac=%s passage_words=%s max_new_tokens=%s strict_limit=%s git_commit=%s" % (
    c["group_sampling"], c["loss_kwargs"], c["lr_schedule"], c["warmup_frac"], c["passage_words"], c["max_new_tokens"], c["strict_limit"], c["git_commit"]))
p = json.loads(open(d + "/test_per_question.jsonl").readline())
print("per_q keys:", sorted(p), "| has gold_found:", "gold_found" in p, "has agent_tokens:", "agent_tokens" in p)
PY
done
echo "SMOKE OK: 5 arms"
