# Pre-registration: what fresh rollouts cost to serve

Status: written Dec 28, 2026, on a branch; all eight open parameters were locked on Dec 31, 2026 (see
"Locked parameters"). It takes force when it is merged into `main`, before the first refresh-arm training run. After that run starts, nothing above the "Deviations" heading is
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
| Server | vLLM v0.35.0 for every headline number, on one A100 80 GB. The trainer and the server take turns on the card: the trainer moves its model to main memory while the server runs, and the server is stopped before training resumes. Trainer memory is measured with PyTorch's peak counters by `scripts/mem_probe.py` |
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
reads skipped. A stale hit is a request with `cached_tokens > 0` whose answer differs from its clean
reference: a different token, or a per-token logprob difference above the threshold max(10ε, 1e-4). The floor
of 1e-4 applies when the control arm repeats so exactly that 10ε is smaller than rounding; the summary logs
the raw ε, 10ε, the floor, the threshold used and whether the floor set it. The check is
`scripts/validate_serving.py cache`, which unloads every adapter it loaded between arms.

| Cache arm | How adapter B replaces adapter A | Predicted |
|---|---|---|
| 1 | in place: same name, same path, files overwritten | stale hits and a logged warning |
| 2 | in place: same name, new path | clean miss |
| 3 | new versioned name (the layout the headline runs use) | clean miss |
| 4 | arm 1 plus `reset_prefix_cache` or a per-version `cache_salt` | clean miss |
| 5 | control: A replaced by A, same path | hits within ε |

There are five arms. An arm for `lora_version` on a later vLLM build was dropped on Dec 31: every headline
number is on v0.35.0, which predates it.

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
- Latency: the cache-on server under open-loop load. Requests arrive at 50%, 75% and 90% of the peak
  attempts per second measured after the client runs as several processes (locked parameter 6). Time to first token is reported per model turn at p50 and p95.
  No latency figure is taken from the fixed-concurrency runs.
- Optional, buffer day only, half a day at most: one extra throughput row for the agent quantized to W4A16.
  There is no FP8 row, because an A100 runs FP8 checkpoints as weight-only W8A16.

## Kill-switches

Kill-switch 1, Thu Dec 31, 8 pm ET. It passes only if all four hold:

1. One refresh cycle runs unattended: 60 updates, a new adapter name loaded, 1,000 attempts regenerated.
2. Exact match through vLLM is within one seed SD of the Hugging Face path on the 300 tuning questions.
3. Cache arm 3 shows zero stale hits.
4. Memory: the trainer and the server take turns on the card, and while the server runs the trainer holds
   less than 4 GB. (Until Dec 31 this line read "trainer peak VRAM plus the vLLM allocation leaves 4 GB
   free". It was changed after the Dec 30 measurement that the trainer alone needs more than 46 GB.)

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

## Locked parameters

The plan did not pin these. All eight were locked on Dec 31, 2026, before any refresh-arm training run.
Parameters 4, 5 and 8 were locked after the Dec 30 engineering measurements (rollout rates, memory, one
300-question smoke test); none of those measurements is a result of H1, H2 or H3.

| # | Parameter | Locked value | Locked |
|---|---|---|---|
| 1 | What a refresh regenerates | The full batch: 16 attempts for each of the 3,000 training questions (48,000), written by the current adapter | Dec 30 |
| 2 | What happens to the old attempts | Replaced. After a refresh, training groups are built only from the new attempts. A batch that mixes old and new attempts is not part of the core claim | Dec 31 |
| 3 | Reference logprobs after a refresh | Recomputed by the trainer under a saved copy of the adapter that wrote the attempts, as implemented in `Trainer.set_rollout_policy` and `Trainer._ref`. The engine's values are logged only | Dec 31 |
| 4 | What counts as an arm's GPU-hours | All time the arm keeps the card: writing its first batch, training, writing any refresh, and the swaps between trainer and server. The frozen batch, which was not written through vLLM, is costed at the measured vLLM rate of the untrained model. Any A100 80 GB may be used, with the card type recorded per run; pods with more vCPUs are allowed for client and memory headroom | Dec 31 |
| 5 | The seed SD in kill-switch 1 | 0.69 points: the SD of the three OAPL seeds' best scores on the 300 tuning questions, which is 2 questions | Dec 31 |
| 6 | Open-loop latency test | In scope. 1,000 attempts at each of 50%, 75% and 90% of the peak rate, Poisson arrivals, generator seed 0. Run after the client runs as several processes, against that post-fix peak | Dec 31 |
| 7 | Where training rollout files live | Too large for git. The manifests with their SHA-256 checksums are committed, the raw rollout files are attached to the GitHub release, and a backup copy is made off RunPod before the full runs start | Dec 31 |
| 8 | Refresh concurrency | A rule, not a number: after the client runs as several processes, re-measure and take the safe middle of the plateau. The Dec 30 runs were limited by a one-process client, so no value from them is locked | Dec 31 |

## Reference numbers, Hugging Face path (context only)

From the committed result files, mean ± sample SD over seeds 0, 1, 2.

| | HotpotQA test | 2Wiki test |
|---|---|---|
| Untrained | 33.6 | 19.2 |
| Imitation, 480 updates | 43.87 ± 0.81 | 39.07 ± 0.55 |
| Frozen OAPL | 46.37 ± 1.07 | 37.40 ± 1.37 |

## Deviations

None yet.
