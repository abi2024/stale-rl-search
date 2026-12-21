# What actually ran on the pod

These are the ad-hoc control scripts that drove the runs on Dec 20-21, 2026. They were typed
onto the pod during the experiment and are reproduced here from the commands that were sent, so
they have not been byte-compared with the pod's copies.

| Script | When (UTC) | What it did |
|---|---|---|
| `smoke.sh` | Dec 20 14:31 | 6-update training smoke test for each arm on the 800 check rollouts |
| `go.sh` | Dec 20 14:40 | waited for the smoke test, rebuilt the data with 3,000 training questions, started the chain `frozen lrcheck main seed1 seed2` |
| `go2.sh` | Dec 20 19:24 | replaced the chain's shell mid-way through the learning-rate check to add 5e-4 for every arm |
| `go3.sh` + `top_edge.py` | Dec 20 23:05 | replaced it again to give one more rate (2.5e-3) to any arm still best at the top of the grid; then ran seeds 0-2 |
| `leak.py` | Dec 21 02:50 | split audit: overlap between question sets and gains on non-overlapping test questions |
| `../followup.sh` | Dec 21 15:45 | search-more control and OAPL below 2e-5, on the second pod |
| `ctrl.py` | Dec 21 17:27 | paired comparisons of the prompt controls against the trained arms |

Code versions:

- Frozen set, baselines, learning-rate check and all 12 main runs: commit `e27591a`
  (file hashes were checked on the pod against git before the runs started).
- Follow-up controls: commit `8722a52`, which differs only by an optional extra sentence in the
  system prompt (`--system_extra`); with the default empty string the prompt is unchanged.

Commands used for the main runs, as issued by `run_stage.sh`:

    python scripts/prep_data.py --n_train 3000
    python scripts/gen_rollouts.py --split train --n_per_q 16 --out rollouts/part0.jsonl
    python scripts/evaluate.py --out runs/base
    python scripts/evaluate.py --no_search --out runs/base_nosearch
    python scripts/train.py --arm <arm> --lr <rate> --rollouts "rollouts/*.jsonl" --updates 120 --n_test 0 --out lrcheck/<arm>_<rate>
    python scripts/train.py --arm <arm> --lr <picked> --seed <0|1|2> --rollouts "rollouts/*.jsonl" --out runs/<arm>_s<seed>

Picked rates: imitation 5e-4, GRPO 1e-4, OAPL 2e-5, GGPO 1e-4.

## Versions of the three files that changed

`main_run_versions/` holds `agent.py`, `trainer.py` and `evaluate.py` exactly as they were at
commit `e27591a`, the versions that produced the frozen set, baselines, learning-rate check and
the 12 main runs. The copies under `sars/` and `scripts/` are the current ones used for the
follow-up controls.
