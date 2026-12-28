# Offline RL losses for a 4B search agent (one frozen batch of its own rollouts)

**Question.** If a multi-turn search agent can train only on attempts it wrote before training, does the
RL loss matter, and does any RL loss beat imitating the correct attempts?

**Answer.** The loss matters among RL losses. Against imitation the gain is small in-domain and absent out-of-domain.

| Method | HotpotQA test EM (n=1,000) | Gap to imitation, 95% CI | 2Wiki zero-shot EM (n=1,000) |
|---|---|---|---|
| Untrained Qwen3-4B-Instruct (one greedy run) | 33.6 | -10.27 [-12.60, -7.87] | 19.2 |
| TIS-GRPO (truncated importance weights + KL penalty) | 38.97 ± 0.72 | -4.90 [-7.00, -2.63] | 25.40 ± 0.95 |
| Imitation of correct rollouts, 480 updates | 43.87 ± 0.81 | n/a | 39.07 ± 0.55 |
| GGPO, length-normalised | 44.57 ± 2.76 | +0.70 [-2.77, +3.93] | 32.87 ± 9.02 |
| OAPL, length-normalised | 46.37 ± 1.07 | +2.50 [+0.43, +4.63] | 37.40 ± 1.37 |
| Imitation, then 120 OAPL updates | 47.00 ± 1.31 | +3.13 [+1.03, +5.37] | not run |

Mean ± sample SD over 3 seeds. Intervals are paired bootstrap over seeds and questions (4,000 resamples).
Decision rule from the first commit (`5e60f1c`), before any training run: a win needs at least 3 EM and an
interval excluding zero. Only the last row passes, with 600 total updates against imitation's 480.
The write-up is [`report/report.pdf`](report/report.pdf).

## Setup

- **Model:** `Qwen/Qwen3-4B-Instruct-2507`, bfloat16, LoRA r=16 / alpha=32 on the q, k, v, o projections, thinking off.
- **Environment:** multi-turn, up to 4 searches then an answer, 64 new tokens per turn. Plain-text tool calls
  (`<search>…</search>`, `<answer>…</answer>`). BM25 (`bm25s` defaults) top 3 over 40,257 HotpotQA distractor
  paragraphs, 80 words each. Reward is normalised exact match.
- **Data:** HotpotQA without yes/no questions: 3,000 train and 300 tuning (train split, hard), 1,000 test (validation split).
- **Frozen batch:** the untrained model wrote 16 rollouts per training question at temperature 1 (48,000; 32.7% correct).
  672 questions have both right and wrong rollouts. Each run trains on the 527-545 of them whose sampled group of 8
  has both outcomes (4,216-4,360 rollouts, about 9% of the batch).
- **Training:** 240 updates × 8 groups (480 for imitation), AdamW, cosine schedule (1e-4 RL, 5e-4 imitation).
  Checkpoint chosen on the tuning set every 60 updates; test scored once, greedy.

## Limitations / what failed

- **Offline, not online.** Every rollout comes from the untrained policy. None is regenerated and the reference is
  never refreshed. This is single-batch offline RL. It says nothing about asynchronous or replay-buffer RL with lagged data.
- **v1 failed.** With summed log-ratios and the original constants (beta2=1e-3, beta=0.01), 2 of 3 OAPL seeds and
  2 of 3 GGPO seeds fell below the untrained tuning score mid-run (lowest 6.3 and 0.3 EM). v1 numbers are superseded.
  OAPL and GGPO here are length-normalised variants with beta2=0.5 and beta=0.4, not the published losses.
  Several things changed at once between v1 and v2, so the effect of each one is unknown.
- **The HotpotQA test set is not clean.** v2 was designed after reading v1 test outputs and is scored on the same
  questions. 2Wiki is the only untouched test, and there OAPL trails imitation (-1.67 [-4.13, +0.77]).
- **Much of the gain is answer format.** Answers containing the gold string rise 47.9% → 53.0% for OAPL while EM
  rises 33.6 → 46.4, and mean answer length falls from 5.0 to 2.4 words.
- **Baselines are lightly tuned.** TIS-GRPO's setting is the better of 2 pilot runs. Imitation got twice the updates.
- **Easy retrieval, narrow scope.** The index contains every test question's gold paragraphs, and the 2Wiki corpus is
  about a seventh the size of the HotpotQA one. One 4B model, attention-only LoRA, 3 seeds sharing one batch.
  GGPO seeds score 35.6 / 22.8 / 40.2 on 2Wiki.

## Why it matters

**A search agent learns by trying. Every try costs compute. Standard RL uses each one once, then throws it away.**

- **The prize:** reuse old tries and training gets cheaper.
- **The catch:** the model keeps changing. Its old tries don't.
- **The gap:** new RL losses are built for this, but were tested mostly on math, not search.
- **The bar:** copying the tries that were right is simple. If RL can't beat that, why use it?

![Usual RL writes new attempts for every update and discards them. This project writes 48,000 attempts once, freezes them, and trains only on those.](docs/images/1_premise.png)

![The experiment in four steps: the agent answers questions by searching, its attempts are frozen, one of four losses trains on the 672 questions with both right and wrong attempts, and the best checkpoint is tested on two datasets.](docs/images/2_experiment_loop.png)

![Exact match on both test sets. HotpotQA: untrained 33.6, TIS-GRPO 39.0, GGPO 44.6, OAPL 46.4, imitation 43.9, imitation then OAPL 47.0. 2WikiMultiHopQA: untrained 19.2, TIS-GRPO 25.4, GGPO 32.9, OAPL 37.4, imitation 39.1.](docs/images/3_results.png)

The images are drawn by `scripts/make_readme_images.py`.

## Detailed results

The experiment ran twice. In **v1**, OAPL and GGPO tied imitation, and 2 of 3 seeds of each fell below the
untrained score during training. An audit found that their published constants did not suit episodes of about
40 model-written tokens. **v2** corrects this and reuses the same frozen attempts, model and test questions.

### v2, HotpotQA test set (1,000 questions, 3 seeds, mean ± sample SD)

| Method | Exact match | F1 | Searches | All gold evidence found |
|---|---|---|---|---|
| Untrained | 33.6 | 48.5 | 1.39 | 43.2% |
| TIS-GRPO | 38.97 ± 0.72 | 54.14 ± 0.70 | 1.67 | 50.6% |
| Imitation, all 1,331 positive questions | 43.10 ± 0.17 | 56.28 ± 0.44 | 1.49 | 46.9% |
| Imitation, 480 updates | 43.87 ± 0.81 | 57.56 ± 0.60 | 1.58 | 48.8% |
| GGPO | 44.57 ± 2.76 | 56.55 ± 4.22 | 2.27 | 63.3% |
| OAPL | 46.37 ± 1.07 | 60.24 ± 1.26 | 2.09 | 58.0% |
| **Imitation, then OAPL** | **47.00 ± 1.31** | **60.25 ± 1.96** | 1.84 | 55.5% |

### Zero-shot on 2WikiMultiHopQA (1,000 questions, no further training)

| Method | Exact match | F1 | Searches | All gold evidence found |
|---|---|---|---|---|
| Untrained | 19.2 | 35.6 | 1.96 | 59.7% |
| TIS-GRPO | 25.40 ± 0.95 | 41.31 ± 0.16 | 2.36 | 71.5% |
| GGPO | 32.87 ± 9.02 | 38.50 ± 10.19 | 3.06 | 81.6% |
| OAPL | 37.40 ± 1.37 | 47.40 ± 1.01 | 2.71 | 79.0% |
| **Imitation, 480 updates** | **39.07 ± 0.55** | **48.95 ± 0.86** | 2.36 | 73.3% |

### Key comparisons (exact match, 95% bootstrap intervals)

| Comparison | Gap | Resampling questions | Resampling seeds and questions |
|---|---|---|---|
| OAPL - TIS-GRPO | +7.40 | [+5.57, +9.27] | [+5.23, +9.70] |
| OAPL - imitation | +2.50 | [+1.13, +3.93] | [+0.43, +4.63] |
| GGPO - imitation | +0.70 | [-1.07, +2.50] | [-2.77, +3.93] |
| Imitation then OAPL - imitation | +3.13 | [+1.83, +4.43] | [+1.03, +5.37] |
| Imitation then OAPL - OAPL | +0.63 | [-0.70, +1.93] | [-1.60, +2.93] |
| OAPL - imitation, 2Wiki | -1.67 | [-3.30, +0.03] | [-4.13, +0.77] |

A difference had to be at least 3 points, with an interval excluding zero, to count as a win. That rule was set
before v1. Only imitation followed by OAPL passes it against imitation.

- **Stability.** No OAPL, GGPO or TIS-GRPO checkpoint fell below the untrained score in v2
  (`report/fig_stability.pdf`). One imitation seed dipped to 32.0 at update 60 and recovered.
- **GGPO is unreliable.** Its 2Wiki seeds score 35.6, 22.8 and 40.2, and the worst one left 62.5% of answers empty.
- **Prompting is a strong control.** Telling the untrained model to search at least three times scored 39.7 in
  v1, about the same as TIS-GRPO.

All tables: [`results/V2_RESULTS_DOSSIER.md`](results/V2_RESULTS_DOSSIER.md). v1 numbers:
[`results/main_runs.json`](results/main_runs.json). Audit: [`results/v1_audit_diagnostics.txt`](results/v1_audit_diagnostics.txt).

## Losses and what changed in v2

| `--arm` | Loss | Source |
|---|---|---|
| `imit` | imitate the attempts that got the right answer | baseline |
| `grpo` | GRPO with clipped importance weights (v1) | baseline |
| `tis_grpo` | GRPO with truncated importance weights and a quadratic KL penalty (v2) | baseline |
| `oapl` | squared-error loss on the log-ratio | arXiv 2602.19362 |
| `ggpo` | log-mean-exp minus mean of KL-adjusted rewards | arXiv 2610.20814 |

What changed in v2: per-token log-ratios (`--length_norm`) with `--beta2 0.5` for OAPL and `--beta 0.4` for GGPO,
TIS-GRPO in place of clipped GRPO, uniform group sampling, a strict search limit, a cosine learning rate with
warm-up, and 480 updates for imitation.

## How the code works

    sars/textnorm.py  answer normalisation, exact match, F1
    sars/env.py       the environment: BM25 search, action parsing, reward
    sars/agent.py     the prompt and batched multi-turn attempts
    sars/losses.py    the five losses, each a function of one group of attempts
    sars/trainer.py   group building, the update step, evaluation, checkpoint selection
    sars/modeling.py  model loading and LoRA

- **Only model-written tokens are trained on.** Search results are context, never targets.
- **A training example is a group** of up to 8 attempts at one question.
- **The update runs in two passes** to save memory. The first computes the loss and its gradient with respect
  to each token's log-probability. The second backpropagates that through the model in small batches. A test
  checks this against the direct gradient.
- **Reference probabilities** always come from the untrained model, including in warm-started runs.
- **Checkpoints** are scored on the tuning set every 60 updates. The best one is scored on the test set.

## Reproduce

Laptop check, no GPU and no downloads (about 1 minute):

    pip install -r requirements.txt
    python -m pytest tests -q
    bash scripts/smoke_v2.sh               # 2 updates of every loss on a tiny random model

Data, on a GPU with at least 48 GB. The original attempts came from the v1 code, so pass `--legacy_limit`:

    python scripts/prep_data.py --n_train 3000
    python scripts/gen_rollouts.py --split train --n_per_q 16 --legacy_limit --out rollouts/part0.jsonl
    python scripts/prep_2wiki.py

v2 (these ran on 80 GB A100s; the scripts fall back to smaller batches if memory runs out, and **stop the RunPod
pod they run on when finished**):

    bash scripts/pod/v2_main_chain.sh A    # untrained + OAPL;  B = GGPO, C = TIS-GRPO, D = imitation
    bash scripts/pod/v2_ext_chain.sh E1    # 2Wiki evaluations + one all-positive imitation seed
    bash scripts/pod/v2_ext_chain.sh E23   # two GPUs: imitation then OAPL, and the other two seeds

Tables, figures and report, on CPU from the files in `results/`:

    python scripts/summarize_v2.py
    python scripts/summarize_ext.py B C    # A also needs data/test.jsonl
    python scripts/make_v2_figures.py
    bash scripts/build_report.sh           # needs LaTeX; edit report/report.tex.in, not report.tex

**To rerun v1, check out commit `d7555b7`.** Several defaults changed in v2, so the v1 scripts on this branch
(`run_stage.sh`, `run_chain.sh`) would not reproduce v1. `scripts/pod/README.md` records what ran in v1.

Trained adapters are not in the repository.

## Measured cost

| Stage | Time |
|---|---|
| v1: attempts, learning-rate check, 12 runs | about 22.7 h on an L40S, about $25 |
| v2: one 240-update run | about 63 min of training on an A100 80 GB |
| v2: one 480-update imitation run | about 119 min of training on an A100 80 GB |
