# Stale-data RL losses on a small search agent

**Question.** When a search agent can only learn from a *frozen* set of its own old attempts,
does the choice of RL loss matter, and does any RL loss beat imitating the correct attempts?

Four learners see exactly the same attempts and differ only in the loss:

| Arm | Loss | Source |
|---|---|---|
| `imit` | imitate the attempts that got the right answer | baseline |
| `grpo` | GRPO with clipped importance weights | baseline |
| `oapl` | OAPL squared-error loss | arXiv 2602.19362 |
| `ggpo` | GGPO log-mean-exp loss | arXiv 2610.20814 |

**Setup.** Qwen3-4B (`Qwen/Qwen3-4B-Instruct-2507`) with rank-16 LoRA. HotpotQA hard questions with
yes/no answers removed. BM25 search over 40,257 pooled paragraphs, up to 4 searches per question,
reward = exact match. 3,000 training, 300 tuning and 1,000 test questions. The untrained model
wrote 16 attempts per training question once (48,000 rollouts); 672 questions had both right and
wrong attempts and are the training set.

## Results

Test set, 1,000 questions, three seeds per trained arm:

| Arm | Exact match | F1 | Searches per question | All gold paragraphs found |
|---|---|---|---|---|
| Untrained, search disabled | 12.4 | 19.0 | 0 | n/a |
| Untrained | 33.7 | 48.5 | 1.40 | 42.7% |
| GRPO | 37.3 ± 0.8 | 52.2 | 1.57 | 47.6% |
| Imitation | 43.8 ± 0.8 | 57.8 | 1.69 | 48.4% |
| OAPL | 44.5 ± 0.4 | 58.2 | 2.31 | 63.3% |
| GGPO | 45.5 ± 4.6 | 59.0 | 2.53 | 63.6% |

Seed-averaged paired differences (bootstrap over test questions, 95% interval):

| Comparison | Gap | Verdict |
|---|---|---|
| OAPL - GRPO | +7.2 [+4.9, +9.6] | OAPL better |
| GGPO - GRPO | +8.2 [+6.0, +10.3] | GGPO better |
| OAPL - imitation | +0.7 [-1.4, +2.9] | no detectable difference |
| GGPO - imitation | +1.7 [-0.2, +3.5] | no detectable difference |

- OAPL and GGPO beat clipped GRPO on every seed. Neither beats plain imitation.
- Imitation and GRPO train smoothly. OAPL and GGPO peak within 60 to 120 updates and then break
  down abruptly on some seeds (lowest tuning scores 6.3 and 0.3), so their test scores depend on
  choosing a checkpoint with a tuning set. See `report/curves.pdf`.
- GGPO's first seed scored 50.8; the next two scored 42.6 and 43.1.
- Control: the untrained model told in its prompt to search at least three times scores 39.7
  with no training, so prompting explains about 6 points and not the rest.

Full numbers are in `results/main_runs.json`; the write-up is `report/report.pdf`.

## Known weaknesses

- The GRPO baseline uses PPO-style clipping; a truncated-weight variant may be stronger.
- Imitation was still improving at 240 updates.
- One model, one dataset; the three seeds share the same frozen data, tuning set and test set.
- The learning-rate grid was extended twice during the check, using tuning results only.
- The corpus is small and built around the questions; the model has probably seen HotpotQA.

## How the code works

    sars/textnorm.py  answer normalisation, exact match, F1
    sars/env.py       the environment: BM25 search, action parsing, reward
    sars/agent.py     the prompt and batched multi-turn rollouts
    sars/losses.py    the four losses, each a function of one group of rollouts
    sars/trainer.py   group building, the update step, evaluation, checkpoint selection
    sars/modeling.py  model loading and LoRA

- **Agent and environment are separate.** The environment owns the corpus, the search index and
  the gold answers. The agent sees only the question and the search results.
- **Only model-written tokens are trained on.** Each rollout records which token spans the model
  wrote (queries and the answer). Search results are context, never targets.
- **A training example is a group**: 8 rollouts of one question with at least one right and one
  wrong. Each seed draws a different 8 of the 16 stored rollouts.
- **The update is done in two passes** to fit in memory: a no-gradient pass computes the loss and
  its gradient with respect to each token's log-probability; a second pass backpropagates that
  through the model in micro-batches. A test checks this equals the direct gradient.
- **Old-model probabilities** are recomputed by the trainer with the LoRA adapter switched off.
- **Checkpoints** are scored on the tuning set every 60 updates; the best one is scored once on
  the test set.

## Reproduce

Laptop check, no GPU and no downloads (about 1 minute):

    pip install -r requirements.txt
    python -m pytest tests -q

On a GPU with at least 48 GB (the runs used one RunPod L40S):

    export HF_HOME=/workspace/hf
    bash scripts/run_stage.sh setup        # install, tests, build data (3,000 training questions)
    bash scripts/run_stage.sh frozen       # 48,000 rollouts, then both baselines
    bash scripts/run_stage.sh lrcheck      # 2e-5, 1e-4, 5e-4 for every arm, 120 updates each
    bash scripts/run_stage.sh main         # seed 0 at the picked rates
    bash scripts/run_stage.sh seed1
    bash scripts/run_stage.sh seed2
    python scripts/summarize_seeds.py      # tables above
    python scripts/decompose.py            # where each arm's gain comes from
    python scripts/plot_curves.py          # report/curves.pdf from results/main_runs.json

`bash scripts/run_chain.sh frozen lrcheck main seed1 seed2` runs stages back to back and stops the
pod at the end. `python scripts/status.py` prints every stage and finished run.

Learning rates are picked by a rule fixed in advance (`scripts/pick_lr.py`): the rate with the
higher best tuning-set exact match, and on a tie the lower rate. The grid started as 2e-5 and
1e-4. 5e-4 was added for every arm when both baselines were best at the top, and imitation then
got 2.5e-3 because it was still best at the top. Picked rates: imitation 5e-4, GRPO 1e-4,
OAPL 2e-5, GGPO 1e-4.

`scripts/pod/README.md` records exactly what ran on the pod, in what order, and at which commit.

## Measured cost

| Stage | L40S time |
|---|---|
| Frozen set (0.16 s per rollout) and baselines | 2 h 13 min |
| Learning-rate check, 13 runs of 120 updates | about 7 h |
| Main runs, 12 runs of 240 updates | 13 h |
| Total | about 22.7 h, about $25 at $1.10 per hour |

Training takes about 13 s per update (8 groups of 8 rollouts).

## Follow-up controls (Dec 21)

| Control | Result |
|---|---|
| Untrained, told to search at least twice | test EM 36.7, 1.81 searches, gold found 53.7% |
| Untrained, told to search at least three times | test EM 39.7 (+6.0 [+3.8, +8.3]), 2.22 searches, gold found 61.1% |
| OAPL at 4e-6 (120 updates) | tuning EM 34.7, 38.7, 20.3: worse than 2e-5 and still unstable |

A one-sentence prompt recovers most of the retrieval gain of OAPL and GGPO; imitation, OAPL and
GGPO are still 4 to 6 points above it. OAPL's best rate is bracketed at 2e-5.
