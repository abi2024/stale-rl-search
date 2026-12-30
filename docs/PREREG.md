# Pre-registration: what fresh rollouts cost to serve

Status: DRAFT written Dec 28, 2026, on a branch. It takes force when it is merged into `main` with no OPEN
line left, before the first refresh-arm training run. After that run starts, nothing above the "Deviations" heading is
edited; changes are listed there with a date and a reason.

## The one claim

Refreshing rollouts through vLLM buys X exact match per extra GPU-hour over frozen data, with the
prefix cache and the logprobs checked first.

## Fixed before any run

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507`, bfloat16, LoRA r=16, alpha=32 on q, k, v, o |
| Episode | up to 4 searches then an answer, 64 new tokens per turn, strict search limit, BM25 top 3, 80-word passages |
| Data | HotpotQA: 3,000 train, 300 tune, 1,000 test. 2WikiMultiHopQA: 1,000 test, never trained or tuned on |
| Loss | OAPL as in v2: length-normalised, beta2 0.5, lr 1e-4, cosine schedule with 10% warm-up |
| Training | 240 updates, 8 groups of 8 rollouts per update, uniform group sampling, seeds 0, 1, 2 |
| Checkpoint | best exact match on the 300 tuning questions, checked every 60 updates |
| Rollout sampling | 16 attempts per question, temperature 1.0, top-p 1.0, no top-k |
| Server | vLLM v0.35.0 for every headline number, one A100 80 GB shared with the trainer |
| Server flags | `--enable-lora --max-loras 2 --enable-prompt-tokens-details --generation-config vllm`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` |
| Scoring path | every arm, frozen included, is scored by `scripts/vllm_rollouts.py --greedy` on the same server build |
| Raw record | every run is written by `run_and_record`: episodes, errors, both `/metrics` snapshots, manifest with sha256 |

The client sends every sampling setting in each request, so the server never fills one in from the
model's generation config. `--generation-config vllm` is a second guard for the same thing.

## Arms

| Arm | Rollout data | Seeds | State on Dec 28 |
|---|---|---|---|
| Frozen OAPL | 48,000 attempts written once by the untrained model | 0, 1, 2 | trained at commit `f223a56`; adapters to be re-scored through vLLM |
| Refresh-120 | regenerated once, at update 120 | 0, 1, 2 | to run |
| Refresh-30 | regenerated every 30 updates | 0 | pilot only: reported, no pass line |

## Hypotheses and pass lines

**H1. Fresh rollouts beat frozen data.**

- Primary endpoint: Refresh-120 minus Frozen OAPL, seed-mean exact match on the 1,000 HotpotQA test questions.
- Pass: the difference is at least 3.0 points, its 95% interval excludes zero, and Refresh-120 used no more than
  twice the GPU-hours of Frozen OAPL. The 3-point bar is the one set in commit `5e60f1c`.
- Co-reported endpoint: the same difference on the 1,000 2Wiki test questions, with the same interval.
  The result is called "generalises" only if that interval excludes zero. It cannot rescue a failed primary.
- Each selected checkpoint is scored once on each test set. No test-set number picks a checkpoint, a setting or a seed.
- If H1 fails: the finding is that stale data is nearly as good and far cheaper, and it is reported that way.

Why two test sets: v2 was designed after reading v1 outputs on the HotpotQA test questions, so 2Wiki is
the only untouched test set.

**H2. Prefix caching pays inside a refresh cycle.** Pass: rollout wall-clock for one refresh falls by at
least 30% with the cache on, same server build, same questions, same concurrency. If it fails, the measured
figure is reported.

**H3. An in-place adapter reload can serve stale cache blocks.** Pass: on v0.35.0, cache arm 1 below shows at
least one stale hit and arm 3 shows none. If arm 1 shows zero cached tokens, the release already invalidates
the cache and that is the reported result.

## Statistics

- Interval: the hierarchical bootstrap in `scripts/summarize_v2.py`. Seeds are resampled within each arm and
  questions are resampled jointly, 4,000 resamples, generator seed 0, 2.5th and 97.5th percentiles.
- Differences are reported per seed as well as pooled.
- An episode whose request failed is never scored. A scoring run with any failed episode is rerun whole.

## Validity checks, run before any H1 number is read

Terms. ε is the 99th-percentile per-token logprob difference between two replays of the same tokens under
the same adapter, both skipping the prefix cache. A clean reference is the same request replayed with cache
reads skipped. A stale hit is a request with `cached_tokens > 0` whose per-token difference from its clean
reference exceeds 10ε.

| Cache arm | How adapter B replaces adapter A | Predicted |
|---|---|---|
| 1 | in place: same name, same path, files overwritten | stale hits and a logged warning |
| 2 | in place: same name, new path | clean miss |
| 3 | new versioned name (the layout the headline runs use) | clean miss |
| 4 | arm 1 plus `reset_prefix_cache` or a per-version `cache_salt` | clean miss |
| 5 | control: A replaced by A, same path | hits within ε |
| 6 | arm 1 with `lora_version` set, on a build containing vLLM commit `8215411` | clean miss |

Logprob check, on about 200 episodes: the engine's logprob for each sampled token against the trainer's
teacher-forced fp32 log-softmax on the same token ids. Reported: median, 99th percentile and maximum gap
next to ε; the per-episode sum S and exp(S) − 1; and the same with `VLLM_BATCH_INVARIANT=1`.
Rule for the headline runs: the loss reads rollout-policy logprobs from the trainer's own recomputation
under the adapter version that wrote the rollout. The engine's values are logged for every kept token.

Path gap: Frozen OAPL scored through vLLM minus its committed Hugging Face scores, per test set, with the
interval above. It goes in the validity table and is not part of H1.

## Throughput and latency

- Throughput: three backends (the Hugging Face `generate` path, vLLM with the cache off, vLLM with the cache on)
  at 8, 32 and 64 episodes open at once, and 128 only if memory allows. Reported in attempts per second
  and tokens per second. Rollout generation is a batch job, so fixed concurrency is the right load model.
- Latency: the cache-on server under open-loop load. Requests arrive at 50%, 75% and 90% of the highest
  attempts per second measured above. Time to first token is reported per model turn at p50 and p95.
  No latency figure is taken from the fixed-concurrency runs.
- Optional, buffer day only, half a day at most: one extra throughput row for the agent quantized to W4A16.
  There is no FP8 row, because an A100 runs FP8 checkpoints as weight-only W8A16.

## Kill-switches

Kill-switch 1, Thu Dec 31, 8 pm ET. It passes only if all four hold:

1. One refresh cycle runs unattended: 60 updates, a new adapter name loaded, 1,000 attempts regenerated.
2. Exact match through vLLM is within one seed SD of the Hugging Face path on the 300 tuning questions.
3. Cache arm 3 shows zero stale hits.
4. Trainer peak VRAM plus the vLLM allocation leaves 4 GB free.

Cuts, in order: if versioned adapter names still fail after six hours, reload in place and call
`reset_prefix_cache` at every refresh once cache arm 4 passes, and drop the Refresh-30 pilot. If memory does
not fit at concurrency 32, alternate phases with level-1 sleep and wake; no second GPU is rented.

Kill-switch 2, Mon Jan 4, 8 pm ET. It passes only if all four hold:

1. The three Refresh-120 seeds and the Refresh-30 pilot have finished.
2. No refresh seed is below the untrained score of 33.6.
3. The validity table is complete.
4. Spending is at or under $110.

Cut: freeze the comparison at the seeds that finished and report the count. The headline becomes the serving
benchmark, and RL quality moves to a secondary table.

Standing rules: any single bug gets six hours, then its cut applies. GPU spending stops at $150. Every pod
runs with auto-stop. No training starts after the night of Jan 4.

## OPEN: to fill before the merge

The plan does not pin these. The middle column is a proposal, not a decision.

| # | Parameter | Proposed | Decided |
|---|---|---|---|
| 1 | What a refresh regenerates | 16 attempts for each of the 3,000 training questions, written by the current adapter | As proposed: the full 48,000 (Dec 30) |
| 2 | What happens to the old attempts | replaced: after a refresh, training groups are built only from the new attempts | |
| 3 | Reference logprobs after a refresh | recomputed by the trainer under a saved copy of the adapter that wrote the attempts | |
| 4 | What counts as an arm's GPU-hours | A100 wall-clock from the first update to the last checkpoint score, plus generating its rollouts; the frozen batch is costed at the measured vLLM rate | |
| 5 | The seed SD in kill-switch 1 | 1.07 points, the SD of the three OAPL seeds on the HotpotQA test set. The SD of their best tuning scores is 0.69 points, which is 2 of 300 questions | |
| 6 | Open-loop run length and arrivals | 1,000 episodes per rate from the training questions, Poisson arrivals, generator seed 0 | |
| 7 | Where training rollout files live | too large for git: the manifest with its sha256 is committed and the file is attached to the v1.0 release | |
| 8 | Refresh concurrency | the concurrency with the highest attempts per second in the throughput sweep | |

## Reference numbers, Hugging Face path (context only)

From the committed result files, mean ± sample SD over seeds 0, 1, 2.

| | HotpotQA test | 2Wiki test |
|---|---|---|
| Untrained | 33.6 | 19.2 |
| Imitation, 480 updates | 43.87 ± 0.81 | 39.07 ± 0.55 |
| Frozen OAPL | 46.37 ± 1.07 | 37.40 ± 1.37 |

## Deviations

None yet.
