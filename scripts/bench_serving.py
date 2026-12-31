"""Serving measurements for the fresh-rollout study, against a running vLLM server.

    sweep      attempts per second at each fixed concurrency, with the client's own CPU use, to find the plateau
    h2         one rollout pass against the active server (cache on or cache off), or the comparison of two
               recorded passes: how much wall-clock the prefix cache saves, against the pre-registered 30% bar
    open_loop  attempts arriving at 50%, 75% and 90% of a given peak rate with Poisson gaps, started on schedule
               however many are already open, so a slow server cannot hide its own delay

Every subcommand writes raw JSONL, a summary JSON and a `manifest.json` with a SHA-256 of each into --out_dir.
Each rollout pass it runs is a full recorded run (episodes.jsonl and the rest) in a subfolder.
Exit code 3 means at least one attempt failed; 4 means H2 was computed and is below the bar.
"""
import argparse
import asyncio
import functools
import hashlib
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.vllm_client import VLLMEngine, run_and_record, tokenizer_and_index  # noqa: E402

H2_BAR_PCT = 30.0
SAME_WORK = ("split", "n_questions", "n_per_q", "temperature", "seed", "concurrency", "workers", "max_new_tokens",
             "max_searches", "served_model", "passage_words")


def git_commit():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


def _sha(path):
    with open(path, "rb") as f:
        data = f.read()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def write_outputs(out_dir, check, jsonl_name, rows, summary_name, summary, runs, config):
    """The raw rows, the summary and a manifest that names every recorded run it rests on."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, jsonl_name), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, summary_name), "w") as f:
        json.dump(summary, f, indent=1)
    manifest = {"schema": 1, "check": check, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": config,
                "files": {n: _sha(os.path.join(out_dir, n)) for n in (jsonl_name, summary_name)},
                "runs": {os.path.relpath(d, out_dir): _sha(os.path.join(d, "manifest.json")) for d in runs}}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)


def _fresh(out_dir):
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        raise FileExistsError(f"{out_dir} already holds a finished benchmark")
    os.makedirs(out_dir, exist_ok=True)


def poisson_arrivals(n, rate, seed=0):
    """`n` arrival times in seconds at `rate` per second: gaps are exponential draws from one seeded generator.
    The same seed gives the same draws at every rate, only stretched."""
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(1.0) / rate
        out.append(t)
    return out


def attempt_tasks(n, n_questions):
    """(question index, sample) for attempts 0..n-1: once through the questions, then again with the next sample."""
    return [(j % n_questions, j // n_questions) for j in range(n)]


def _quantiles(values):
    return {"p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))} if values else None


def _load(a):
    from sars.env import SearchEnv, load_questions
    from sars.modeling import load_tokenizer
    qs = load_questions(os.path.join(a.data, f"{a.split}.jsonl"))
    if a.n:
        qs = qs[: a.n]
    corpus = os.path.join(a.data, "corpus.jsonl")
    setup = functools.partial(tokenizer_and_index, a.tokenizer, corpus, a.passage_words)
    return qs, load_tokenizer(a.tokenizer), SearchEnv(corpus, passage_words=a.passage_words), setup


def _one_pass(a, qs, tok, env, setup, out, *, salt, concurrency, argv, label, **kw):
    async def go():
        engine = VLLMEngine(a.base_url, a.served_model, cache_salt=salt)
        try:
            return await run_and_record(
                engine, tok, env, qs, out, workers=a.workers, worker_setup=setup,
                config={"argv": argv, "git_commit": git_commit(), "tokenizer": a.tokenizer, "data": a.data,
                        "split": a.split, "passage_words": a.passage_words, "bench": label},
                temperature=a.temperature, max_searches=a.max_searches, max_new_tokens=a.max_new_tokens,
                concurrency=concurrency, seed=a.seed, **kw)
        finally:
            await engine.aclose()
    return asyncio.run(go())


# ---------------------------------------------------------------- sweep

def cmd_sweep(a, argv):
    _fresh(a.out_dir)
    qs, tok, env, setup = _load(a)
    levels = [int(x) for x in a.concurrencies.split(",") if x]
    rows, runs = [], []
    for c in levels:
        out = os.path.join(a.out_dir, "runs", f"c{c}")
        rollouts, errors, m = _one_pass(a, qs, tok, env, setup, out, salt=f"{a.tag}-c{c}", concurrency=c, argv=argv,
                                        label="sweep", n_per_q=a.n_per_q)
        runs.append(out)
        rows.append({"concurrency": c, "workers": a.workers, "attempts": len(rollouts), "errors": len(errors),
                     "wall_s": m["wall_s"], "attempts_per_s": m["rates"]["episodes_per_s"],
                     "completion_tokens_per_s": m["rates"]["completion_tokens_per_s"],
                     "searches_per_attempt": m["summary"]["searches_per_q"] if m["summary"] else None,
                     "cached_tokens": m["counts"]["cached_tokens"], "prompt_tokens": m["counts"]["prompt_tokens"],
                     "client_cpu_s": sum(m["client"]["cpu_s"]), "client_cpu_cores": m["client"]["cpu_cores_used"],
                     "busiest_worker_core_share": m["client"]["busiest_worker_core_share"],
                     "cache_salt": f"{a.tag}-c{c}"})
        print(json.dumps(rows[-1]), flush=True)
        _write_sweep(a, argv, levels, rows, runs)    # after every level, so a stop never loses a finished one
    summary = _write_sweep(a, argv, levels, rows, runs)
    print(json.dumps(summary))
    return 3 if summary["total_errors"] else 0


def _write_sweep(a, argv, levels, rows, runs):
    peak = max(rows, key=lambda r: r["attempts_per_s"])
    done = [r["concurrency"] for r in rows]
    summary = {"workers": a.workers, "levels": levels, "levels_done": done, "complete": done == levels,
               "peak_attempts_per_s": peak["attempts_per_s"],
               "peak_concurrency": peak["concurrency"], "plateau_frac": a.plateau_frac,
               "plateau_concurrencies": [r["concurrency"] for r in rows
                                         if r["attempts_per_s"] >= a.plateau_frac * peak["attempts_per_s"]],
               "client_cpu_bound_levels": [r["concurrency"] for r in rows
                                           if r["busiest_worker_core_share"] >= a.cpu_bound_share],
               "cpu_bound_share": a.cpu_bound_share, "total_errors": sum(r["errors"] for r in rows)}
    write_outputs(a.out_dir, "sweep", "sweep.jsonl", rows, "sweep_summary.json", summary, runs,
                  {"argv": argv, "git_commit": git_commit()})
    return summary


# ---------------------------------------------------------------- h2

def _pass_row(which, run_dir):
    with open(os.path.join(run_dir, "manifest.json")) as f:
        m = json.load(f)
    return {"pass": which, "run_dir": run_dir, "wall_s": m["wall_s"], "attempts": m["counts"]["episodes"],
            "errors": m["counts"]["errors"], "cached_tokens": m["counts"]["cached_tokens"],
            "prompt_tokens": m["counts"]["prompt_tokens"], "attempts_per_s": m["rates"]["episodes_per_s"],
            "server_version": m["server"]["version"], "config": {k: m["config"].get(k) for k in SAME_WORK}}


def compare_h2(on_dir, off_dir, out_dir, config):
    """Wall-clock saved by the prefix cache on the same work. Refuses a pair that is not the same work, that had
    failed attempts, or whose cache-off pass still reports cached tokens."""
    on, off = _pass_row("on", on_dir), _pass_row("off", off_dir)
    for k in SAME_WORK:
        if on["config"][k] != off["config"][k]:
            raise ValueError(f"the two passes differ in {k}: {on['config'][k]!r} with the cache on, "
                             f"{off['config'][k]!r} with it off")
    if on["server_version"] != off["server_version"]:
        raise ValueError(f"the two passes ran on different server builds: {on['server_version']} and "
                         f"{off['server_version']}")
    if on["errors"] or off["errors"]:
        raise ValueError(f"failed attempts: {on['errors']} with the cache on, {off['errors']} with it off")
    if off["cached_tokens"]:
        raise ValueError(f"the cache-off pass reports {off['cached_tokens']} cached tokens, so its cache was on")
    if not on["cached_tokens"]:
        raise ValueError("the cache-on pass reports no cached tokens, so its cache was off or not reported")
    speedup = 100.0 * (off["wall_s"] - on["wall_s"]) / off["wall_s"]
    summary = {"wall_s_cache_on": on["wall_s"], "wall_s_cache_off": off["wall_s"], "speedup_pct": speedup,
               "bar_pct": H2_BAR_PCT, "h2": "pass" if speedup >= H2_BAR_PCT else "fail",
               "attempts": on["attempts"], "cached_tokens_cache_on": on["cached_tokens"],
               "cached_tokens_cache_off": off["cached_tokens"],
               "cached_share_cache_on": on["cached_tokens"] / on["prompt_tokens"] if on["prompt_tokens"] else None,
               "same_work": on["config"]}
    write_outputs(out_dir, "h2", "h2_passes.jsonl", [on, off], "h2_summary.json", summary, [on_dir, off_dir], config)
    return summary


def cmd_h2(a, argv):
    config = {"argv": argv, "git_commit": git_commit()}
    if a.cache_on_dir or a.cache_off_dir:
        if not (a.cache_on_dir and a.cache_off_dir):
            raise ValueError("give both --cache_on_dir and --cache_off_dir, or neither with --pass")
        _fresh(a.out_dir)
        summary = compare_h2(a.cache_on_dir, a.cache_off_dir, a.out_dir, config)
    else:
        if a.which not in ("on", "off"):
            raise ValueError("--pass on or --pass off says which server this is")
        _fresh(a.out_dir)
        qs, tok, env, setup = _load(a)
        mine = os.path.join(a.out_dir, f"cache_{a.which}")
        rollouts, errors, m = _one_pass(a, qs, tok, env, setup, mine, salt=f"{a.tag}-h2-{a.which}",
                                        concurrency=a.concurrency, argv=argv, label=f"h2-{a.which}", n_per_q=a.n_per_q)
        print(json.dumps({"pass": a.which, "attempts": len(rollouts), "errors": len(errors), "wall_s": m["wall_s"],
                          "cached_tokens": m["counts"]["cached_tokens"]}), flush=True)
        if errors:
            return 3
        other = os.path.join(a.out_dir, "cache_off" if a.which == "on" else "cache_on")
        if not os.path.exists(os.path.join(other, "manifest.json")):
            return 0
        on_dir, off_dir = (mine, other) if a.which == "on" else (other, mine)
        summary = compare_h2(on_dir, off_dir, a.out_dir, config)
    print(json.dumps(summary))
    return 0 if summary["h2"] == "pass" else 4


# ---------------------------------------------------------------- open loop

def _max_open(rows):
    events = sorted([(r["t_arrival"] + r["wait_ms"] / 1000, 1) for r in rows] +
                    [(r["t_arrival"] + r["e2e_ms"] / 1000, -1) for r in rows])
    best = cur = 0
    for _, step in events:
        cur += step
        best = max(best, cur)
    return best


def cmd_open_loop(a, argv):
    _fresh(a.out_dir)
    qs, tok, env, setup = _load(a)
    fractions = [float(x) for x in a.fractions.split(",") if x]
    tasks = attempt_tasks(a.n_attempts, len(qs))
    rows, rates, runs = [], [], []
    for frac in fractions:
        rate = frac * a.peak_rate
        arrivals = poisson_arrivals(a.n_attempts, rate, seed=a.seed)
        label = f"r{int(round(frac * 100))}"
        out = os.path.join(a.out_dir, "runs", label)
        rollouts, errors, m = _one_pass(a, qs, tok, env, setup, out, salt=f"{a.tag}-{label}",
                                        concurrency=max(a.workers, 1), argv=argv, label="open_loop",
                                        tasks=tasks, arrivals=arrivals)
        runs.append(out)
        by = {(r["qid"], r["sample"]): r for r in rollouts + errors}
        mine = []
        for j, (qi, k) in enumerate(tasks):
            r = by[(qs[qi].qid, k)]
            ok = "error" not in r
            mine.append({"fraction": frac, "target_rate": rate, "attempt": j, "qid": r["qid"], "sample": k,
                         "t_arrival": r["t_arrival"], "wait_ms": r["wait_ms"],
                         "ttft_ms": r["wait_ms"] + r["turns"][0]["ttft_ms"] if ok else None,
                         "e2e_ms": (r["t_end"] - r["t_arrival"]) * 1000 if ok else None,
                         "model_turns": len(r["turns"]) if ok else None, "error": r.get("error")})
        good = [r for r in mine if not r["error"]]
        rates.append({"fraction": frac, "target_rate": rate, "attempts": len(mine), "errors": len(errors),
                      "last_arrival_s": arrivals[-1], "offered_arrival_rate": len(arrivals) / arrivals[-1],
                      "drain_inclusive_throughput": len(mine) / m["wall_s"] if m["wall_s"] > 0 else None,
                      "achieved_rate": len(good) / m["wall_s"] if m["wall_s"] > 0 else None, "wall_s": m["wall_s"],
                      "wait_ms": _quantiles([r["wait_ms"] for r in mine]),
                      "ttft_ms": _quantiles([r["ttft_ms"] for r in good]),
                      "e2e_ms": _quantiles([r["e2e_ms"] for r in good]),
                      "max_wait_ms": max(r["wait_ms"] for r in mine), "max_open": _max_open(good),
                      "client_cpu_cores": m["client"]["cpu_cores_used"],
                      "busiest_worker_core_share": m["client"]["busiest_worker_core_share"]})
        rows += mine
        print(json.dumps(rates[-1]), flush=True)
    summary = {"peak_rate": a.peak_rate, "seed": a.seed, "n_attempts": a.n_attempts, "workers": a.workers,
               "arrivals": "Poisson: exponential gaps from random.Random(seed), the same draws at every rate",
               "ttft_ms": "arrival time to first token of the first model turn",
               "e2e_ms": "arrival time to the end of the attempt, searches included",
               "wait_ms": "arrival time to the moment the first request left the client",
               "offered_arrival_rate": "attempts divided by the last arrival time: the load put on the server",
               "drain_inclusive_throughput": "attempts divided by the whole wall-clock, which includes waiting "
                                             "for the last attempts to finish after arrivals stopped",
               "achieved_rate": "older name: attempts that succeeded divided by the whole wall-clock",
               "rates": rates, "total_errors": sum(x["errors"] for x in rates)}
    write_outputs(a.out_dir, "open_loop", "open_loop_attempts.jsonl", rows, "open_loop_summary.json", summary, runs,
                  {"argv": argv, "git_commit": git_commit()})
    return 3 if summary["total_errors"] else 0


# ---------------------------------------------------------------- command line

def _common(p):
    p.add_argument("--base_url", default="http://127.0.0.1:8000")
    p.add_argument("--served_model", default="", help="name the server serves: the adapter name for a LoRA")
    p.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--data", default="data")
    p.add_argument("--split", default="train")
    p.add_argument("--n", type=int, default=0, help="first n questions; 0 = all")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1, help="client processes")
    p.add_argument("--max_searches", type=int, default=4)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--passage_words", type=int, default=80)
    p.add_argument("--tag", default="", help="prefix of the cache salts; default is unique per run")
    p.add_argument("--out_dir", required=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    _common(s)
    s.add_argument("--concurrencies", default="16,32,64,128,256,512")
    s.add_argument("--n_per_q", type=int, default=1)
    s.add_argument("--plateau_frac", type=float, default=0.95,
                   help="a level is on the plateau if its rate is at least this share of the best rate")
    s.add_argument("--cpu_bound_share", type=float, default=0.9,
                   help="a level is flagged if its busiest worker used at least this share of one core")
    h = sub.add_parser("h2")
    _common(h)
    h.add_argument("--pass", dest="which", default="", choices=["", "on", "off"],
                   help="run one pass against the active server and say whether its prefix cache is on or off")
    h.add_argument("--cache_on_dir", default="", help="a recorded cache-on pass to compare")
    h.add_argument("--cache_off_dir", default="", help="a recorded cache-off pass to compare")
    h.add_argument("--concurrency", type=int, default=128)
    h.add_argument("--n_per_q", type=int, default=1)
    o = sub.add_parser("open_loop")
    _common(o)
    o.add_argument("--peak_rate", type=float, required=True, help="attempts per second at the measured peak")
    o.add_argument("--fractions", default="0.5,0.75,0.9")
    o.add_argument("--n_attempts", type=int, default=1000, help="attempts at each rate")
    a = ap.parse_args(argv)
    a.tag = a.tag or f"bench-{int(time.time())}"
    if a.cmd == "h2" and (a.cache_on_dir or a.cache_off_dir):
        return cmd_h2(a, argv)
    if not a.served_model:
        ap.error("--served_model is required to run rollouts")
    return {"sweep": cmd_sweep, "h2": cmd_h2, "open_loop": cmd_open_loop}[a.cmd](a, argv)


if __name__ == "__main__":
    sys.exit(main())
