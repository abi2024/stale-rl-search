"""Rollouts or a greedy evaluation through a running vLLM server, with the raw record of the run.

    python scripts/vllm_rollouts.py --served_model policy-v1 --split tune --n 300 --greedy --out runs_vllm/tune_v1
    python scripts/vllm_rollouts.py --served_model policy-v1 --split train --n_per_q 16 --out rollouts_vllm/v1

Writes episodes.jsonl, errors.jsonl, metrics_before.prom, metrics_after.prom and manifest.json into --out.
The last line printed is the summary as JSON. Exit code 3 means at least one episode failed.
"""
import argparse
import asyncio
import functools
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.env import SearchEnv, load_questions
from sars.modeling import load_tokenizer
from sars.vllm_client import VLLMEngine, run_and_record, tokenizer_and_index


def git_commit():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


async def run(a, argv):
    qs = load_questions(os.path.join(a.data, f"{a.split}.jsonl"))
    if a.n:
        qs = qs[: a.n]
    env = SearchEnv(os.path.join(a.data, "corpus.jsonl"), passage_words=a.passage_words)
    tok = load_tokenizer(a.tokenizer)
    engine = VLLMEngine(a.base_url, a.served_model, cache_salt=a.cache_salt or None, top_k=a.top_k)
    config = {"argv": argv, "git_commit": git_commit(), "tokenizer": a.tokenizer, "data": a.data, "split": a.split,
              "passage_words": a.passage_words}
    setup = functools.partial(tokenizer_and_index, a.tokenizer, os.path.join(a.data, "corpus.jsonl"), a.passage_words)
    try:
        return await run_and_record(engine, tok, env, qs, a.out, config=config, workers=a.workers,
                                    worker_setup=setup, n_per_q=a.n_per_q,
                                    temperature=a.temperature, greedy=a.greedy, max_searches=a.max_searches,
                                    max_new_tokens=a.max_new_tokens, concurrency=a.concurrency, seed=a.seed)
    finally:
        await engine.aclose()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000")
    ap.add_argument("--served_model", required=True, help="name the server serves: the adapter name for a LoRA")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=0, help="first n questions; 0 = all")
    ap.add_argument("--n_per_q", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32, help="episodes open at once")
    ap.add_argument("--workers", type=int, default=1,
                    help="client processes; --concurrency is the total and is split between them")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_searches", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--passage_words", type=int, default=80)
    ap.add_argument("--cache_salt", default="")
    ap.add_argument("--top_k", type=int, default=0, help="value sent to mean 'no top-k'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rollouts, errors, manifest = asyncio.run(run(a, argv))
    print(json.dumps({**(manifest["summary"] or {"n": 0}), "errors": len(errors), "wall_s": manifest["wall_s"],
                      **manifest["rates"], "cached_tokens": manifest["counts"]["cached_tokens"]}))
    return 3 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
