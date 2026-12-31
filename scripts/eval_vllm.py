"""Greedy scoring of checkpoints through a running vLLM server, on the in-domain and zero-shot test sets.

    python scripts/eval_vllm.py --checkpoints frozen_s0=runs_v2/main/oapl_v2_s0/best_adapter \\
        refresh120_s0=runs_refresh/r120_s0/best_adapter --out_dir runs_eval/h1_s0
    python scripts/eval_vllm.py --served_model policy-v1 --out_dir runs_eval/policy_v1

Each checkpoint is loaded into the server under a name that carries the SHA-256 of its weights, scored on
every dataset with the same rollout client that writes training attempts, and unloaded again, so only one
adapter is ever loaded and no cached prefix from another adapter can match. The server needs
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True for --checkpoints; --served_model scores a name it already serves.

Writes <out_dir>/<checkpoint>/<dataset>/ (episodes.jsonl and the rest of a recorded run), eval_rows.jsonl,
eval_summary.json and manifest.json with a SHA-256 of each. A finished --out_dir is never overwritten.
Exit code 3 means at least one attempt failed.
"""
import argparse
import asyncio
import functools
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.vllm_client import VLLMEngine, run_and_record, tokenizer_and_index  # noqa: E402

WEIGHTS = "adapter_model.safetensors"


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


def _post(base_url, path, body):
    import httpx
    r = httpx.post(base_url.rstrip("/") + path, json=body, timeout=300.0)
    if r.status_code != 200:
        raise RuntimeError(f"POST {path} {body} -> HTTP {r.status_code}: {r.text[:300]}")


def _score(a, argv, served, label, dataset, data_dir, out):
    """One recorded greedy run of `served` on one dataset. Returns (rollouts, errors, manifest)."""
    from sars.env import SearchEnv, load_questions
    from sars.modeling import load_tokenizer
    qs = load_questions(os.path.join(data_dir, f"{a.split}.jsonl"))
    if a.n:
        qs = qs[: a.n]
    corpus = os.path.join(data_dir, "corpus.jsonl")
    tok, env = load_tokenizer(a.tokenizer), SearchEnv(corpus, passage_words=a.passage_words)
    setup = functools.partial(tokenizer_and_index, a.tokenizer, corpus, a.passage_words)

    async def go():
        engine = VLLMEngine(a.base_url, served)
        try:
            return await run_and_record(
                engine, tok, env, qs, out, workers=a.workers, worker_setup=setup,
                config={"argv": argv, "git_commit": git_commit(), "tokenizer": a.tokenizer, "data": data_dir,
                        "dataset": dataset, "checkpoint": label, "split": a.split, "passage_words": a.passage_words},
                greedy=True, max_searches=a.max_searches, max_new_tokens=a.max_new_tokens,
                concurrency=a.concurrency, seed=a.seed)
        finally:
            await engine.aclose()
    return asyncio.run(go())


def _write(out_dir, rows, wanted, config):
    em = {}
    for r in rows:
        em.setdefault(r["checkpoint"], {})[r["dataset"]] = r["em"]
    summary = {"complete": len(rows) == wanted, "runs_done": len(rows), "runs_wanted": wanted, "em": em,
               "total_errors": sum(r["errors"] for r in rows), "greedy": True}
    with open(os.path.join(out_dir, "eval_rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    manifest = {"schema": 1, "check": "eval_vllm", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": config,
                "files": {n: _sha(os.path.join(out_dir, n)) for n in ("eval_rows.jsonl", "eval_summary.json")},
                "runs": {r["run_dir"]: _sha(os.path.join(out_dir, r["run_dir"], "manifest.json")) for r in rows}}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_url", default="http://127.0.0.1:8000")
    ap.add_argument("--checkpoints", nargs="*", default=[], metavar="LABEL=DIR",
                    help="adapter directories to load, score and unload, each with a label for the tables")
    ap.add_argument("--served_model", default="", help="score a name the server already serves instead")
    ap.add_argument("--datasets", nargs="+", default=["hotpot=data", "2wiki=data_2wiki"], metavar="NAME=DIR",
                    help="each DIR holds <split>.jsonl and corpus.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=1000, help="first n questions of each set; 0 = all")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_searches", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--passage_words", type=int, default=80)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    pairs = [c.split("=", 1) for c in a.checkpoints]
    if any(len(p) != 2 or not all(p) for p in pairs) or any("=" not in d for d in a.datasets):
        ap.error("--checkpoints and --datasets take LABEL=DIR pairs")
    if bool(pairs) == bool(a.served_model):
        ap.error("give --checkpoints or --served_model, one of the two")
    labels = [p[0] for p in pairs]
    datasets = [d.split("=", 1) for d in a.datasets]
    if len(set(labels)) != len(labels) or len({d[0] for d in datasets}) != len(datasets):
        ap.error("checkpoint labels and dataset names must each be distinct")
    if os.path.exists(os.path.join(a.out_dir, "manifest.json")) or os.path.exists(os.path.join(a.out_dir, "eval_rows.jsonl")):
        raise FileExistsError(f"{a.out_dir} already holds an evaluation")
    os.makedirs(a.out_dir, exist_ok=True)
    jobs = [(label, os.path.abspath(path)) for label, path in pairs] or [(a.served_model, None)]
    config = {"argv": argv, "git_commit": git_commit(), "datasets": dict(datasets), "split": a.split, "n": a.n}
    rows, wanted = [], len(jobs) * len(datasets)
    for label, path in jobs:
        sha = _sha(os.path.join(path, WEIGHTS))["sha256"] if path else None
        served = f"eval-{label}-{sha[:12]}" if path else label
        if path:
            _post(a.base_url, "/v1/load_lora_adapter", {"lora_name": served, "lora_path": path})
        try:
            for dataset, data_dir in datasets:
                run_dir = os.path.join(label, dataset)
                rollouts, errors, m = _score(a, argv, served, label, dataset, data_dir, os.path.join(a.out_dir, run_dir))
                s = m["summary"] or {}
                rows.append({"checkpoint": label, "dataset": dataset, "served_model": served, "adapter_dir": path,
                             "adapter_sha256": sha, "n": len(rollouts), "errors": len(errors), "em": s.get("em"),
                             "f1": s.get("f1"), "searches_per_q": s.get("searches_per_q"),
                             "gold_found_share": s.get("gold_found_share"), "wall_s": m["wall_s"],
                             "attempts_per_s": m["rates"]["episodes_per_s"], "run_dir": run_dir})
                _write(a.out_dir, rows, wanted, config)       # after every run, so a stop keeps the finished ones
                print(json.dumps(rows[-1]), flush=True)
        finally:
            if path:
                _post(a.base_url, "/v1/unload_lora_adapter", {"lora_name": served})
    summary = _write(a.out_dir, rows, wanted, config)
    print(json.dumps(summary))
    return 3 if summary["total_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
