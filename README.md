# Stale-data RL losses on a small search agent

Question: when a search agent can only learn from a **frozen** set of its own old attempts,
does the choice of loss matter? Four learners see the *same* attempts:

| Arm | Loss | Source |
|---|---|---|
| `imit` | copy the attempts that got the right answer | baseline (MRPD, arXiv 2611.24059) |
| `grpo` | GRPO with clipped importance weights | baseline |
| `oapl` | OAPL squared-error loss | arXiv 2602.19362 |
| `ggpo` | GGPO log-mean-exp loss | arXiv 2610.20814 |

Task: HotpotQA hard questions (yes/no answers removed), BM25 search over the pooled paragraphs,
up to 4 searches, reward = exact match. 3,000 training questions (raised from 1,000 after the
first GPU check found only 18% of questions had mixed outcomes; see the analysis sheet). Model: Qwen3-4B with LoRA.

## Status of this code

Tested on CPU with a tiny random model: 13 tests pass, including a check that each loss
reproduces the hand-worked toy numbers and that the memory-saving two-pass update gives the same
gradient as differentiating the loss directly. **Not yet run on a GPU or with the real Qwen
tokenizer** - step 2 below is that check.

## 0. Laptop check (2 minutes, no GPU, no downloads)

    pip install -r requirements.txt
    python -m pytest tests -q

## 1. RunPod setup (each pod)

A100 80GB, a PyTorch template, 60 GB volume at /workspace. Then:

    cd /workspace && unzip stale-rl-search.zip && cd stale-rl-search
    pip install -r requirements.txt
    export HF_HOME=/workspace/hf
    python -m pytest tests -q
    python scripts/prep_data.py            # writes data/, about 5 minutes

`prep_data.py` uses a fixed seed, so every pod builds identical splits.

## 2. Sunday night: go / no-go check (about 30 minutes)

    python scripts/gen_rollouts.py --split train --limit 100 --n_per_q 8 --out check/part0.jsonl

Read the last printed line and send it to Claude. Decision rule:

| Reading | Action |
|---|---|
| mixed-outcome share 25% or more, under 2.5 s/rollout | go |
| mixed-outcome share under 15% | questions too hard or too easy: stop and re-plan |
| searches/rollout near 0 | model is not using the tool: fix the prompt before spending more |
| over 4 s/rollout | lower `--n_per_q` to 12 for the frozen set |

## 3. Sunday night: frozen set and baselines (run overnight)

Two pods, one shard each (or one pod, `--shard 0/1`):

    python scripts/gen_rollouts.py --split train --n_per_q 16 --shard 0/2 --out rollouts/part0.jsonl
    python scripts/gen_rollouts.py --split train --n_per_q 16 --shard 1/2 --seed 1 --out rollouts/part1.jsonl

Copy both files into `rollouts/` on every pod that trains. Baselines:

    python scripts/evaluate.py --out runs/base
    python scripts/evaluate.py --no_search --out runs/base_nosearch

## 4. Monday morning: learning-rate check (tuning set only)

    for arm in imit grpo oapl ggpo; do for lr in 2e-5 1e-4 5e-4; do
      python scripts/train.py --arm $arm --lr $lr --rollouts "rollouts/*.jsonl" \
        --updates 120 --n_test 0 --out lrcheck/${arm}_${lr}
    done; done

Pick, per arm, the rate with the higher best tuning-set exact match (`best_tune` in result.json).
Every arm gets the same three options, so no arm is tuned harder than another. (The third rate,
5e-4, was added during the check, when both baselines were best at the top of a two-rate grid.
Any arm still best at the top then gets one more rate, 2.5e-3, so its best rate is bracketed.)

## 5. Monday: main runs

    python scripts/train.py --arm oapl --lr <picked> --seed 0 --rollouts "rollouts/*.jsonl" --out runs/oapl_s0

Same for `imit`, `grpo`, `ggpo`. If credit remains, repeat with `--seed 1` (`runs/oapl_s1`, ...).
The checkpoint is chosen on the tuning set; the test set is scored once, at the end.

## 6. Tuesday: results table

    python scripts/summarize.py --runs "runs/*" --reference grpo_s0
    python scripts/summarize.py --runs "runs/*" --reference imit_s0

A gap counts only if it is at least 3 exact-match points and the 95% interval excludes zero.
Otherwise the result is "no detectable difference", which is a reportable finding.

## Unattended runs

`scripts/run_stage.sh <stage>` runs a whole stage in one command and logs to `logs/`. Stages:
`setup`, `check`, `frozen`, `lrcheck`, `main <4 rates>`, `seed1 <4 rates>` (rates in the order
imit, grpo, oapl, ggpo). With `AUTOSTOP=1` the pod stops itself when the stage ends.
`python scripts/status.py` prints every stage and finished run in compact form.

    AUTOSTOP=1 nohup bash scripts/run_stage.sh frozen > /dev/null 2>&1 &

## Estimated GPU time (to be replaced by measured numbers after step 2)

| Step | A100-hours |
|---|---|
| Check | 0.5 |
| Frozen set | 8 |
| Baselines | 1 |
| Learning-rate check (8 short runs) | 8 |
| Main runs, seed 0 | 10 |
| Main runs, seed 1 (optional) | 10 |
| Total | 37.5 |

## Layout

    sars/textnorm.py  answer normalisation, exact match, F1
    sars/env.py       BM25 search environment and action parsing
    sars/agent.py     prompt and batched multi-turn rollouts
    sars/losses.py    the four losses
    sars/trainer.py   group building, update step, evaluation
    scripts/          prep_data, gen_rollouts, train, evaluate, summarize
    tests/            unit tests and an end-to-end CPU run
