# Stale-data RL losses on a small search agent

**Question.** When a search agent can only learn from a *frozen* set of its own old attempts,
does the choice of RL loss matter, and does any RL loss beat imitating the correct attempts?

**Why it matters.** Every attempt a search agent makes costs model time and search calls. Standard RL throws
those attempts away after each update and pays for new ones. If old attempts can be reused, training gets
cheaper, and logs that already exist become training data. The catch is that old attempts go stale: the model
changes, but the data still shows what the earlier model did. Several new RL losses are designed to handle that mismatch, but they were compared mostly on single-turn math, not on agents that search
over several turns.

Imitation is the simplest alternative: it only copies the attempts that were right. An RL loss is worth its extra
complexity only if it beats imitation on the same data, so that is the test here.

**Short answer.** Yes, the loss matters a lot. The best RL loss (OAPL) beats imitation by a little on the
dataset it was trained on, and shows no advantage on a new one. Imitation followed by a short OAPL phase
gives the best in-domain score. The write-up is [`report/report.pdf`](report/report.pdf).

![Usual RL writes new attempts for every update and discards them. This project writes 48,000 attempts once, freezes them, and trains only on those.](docs/images/1_premise.png)

![The experiment in four steps: the agent answers questions by searching, its attempts are frozen, one of four losses trains on the 672 questions with both right and wrong attempts, and the best checkpoint is tested on two datasets.](docs/images/2_experiment_loop.png)

![Exact match on both test sets. HotpotQA: untrained 33.6, TIS-GRPO 39.0, GGPO 44.6, OAPL 46.4, imitation 43.9, imitation then OAPL 47.0. 2WikiMultiHopQA: untrained 19.2, TIS-GRPO 25.4, GGPO 32.9, OAPL 37.4, imitation 39.1.](docs/images/3_results.png)

The images are drawn by `scripts/make_readme_images.py`.

## Results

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

## Known weaknesses

- v2 was designed after looking at v1's test outputs and is scored on the same HotpotQA questions.
- Several things changed at once between v1 and v2, so the effect of each one is unknown.
- One 4B model, attention-only LoRA, and three seeds that share one frozen set of attempts.
- Attempts are never regenerated and the reference model is never refreshed.
- The 2Wiki corpus is about a seventh the size of the HotpotQA one, so retrieval is easier there.
- The imitation-then-OAPL models were not tested on 2Wiki.

## Setup

`Qwen/Qwen3-4B-Instruct-2507` in bfloat16 with rank-16 LoRA (alpha 32) on the attention projections. HotpotQA
without yes/no questions: 3,000 training, 300 tuning and 1,000 test questions. BM25 top 3 over 40,257
paragraphs, 80 words each, up to 4 searches. The reward is exact match. The untrained model wrote 16
attempts per training question once (48,000 in total). 672 questions had both right and wrong attempts.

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
