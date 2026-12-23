"""Writes rollouts with the untrained model. Used for the cost check and for the frozen set."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import load_base, load_tokenizer
from sars.trainer import mixed_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n_per_q", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: this process handles questions with index %% n == i")
    ap.add_argument("--max_searches", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--passage_words", type=int, default=80)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    lim = ap.add_mutually_exclusive_group()
    lim.add_argument("--strict_limit", dest="strict_limit", action="store_true", default=True)
    lim.add_argument("--legacy_limit", dest="strict_limit", action="store_false", help="v1 search-limit behaviour")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    qs = load_questions(os.path.join(a.data, f"{a.split}.jsonl"))
    if a.limit:
        qs = qs[: a.limit]
    qs = [q for k, q in enumerate(qs) if k % n == i]
    env = SearchEnv(os.path.join(a.data, "corpus.jsonl"), passage_words=a.passage_words)
    tok, model = load_tokenizer(a.model), load_base(a.model)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    t0, total = time.time(), []
    with open(a.out, "w") as f:
        for b in range(0, len(qs), 50):
            rs = run_rollouts(model, tok, env, qs[b: b + 50], n_per_q=a.n_per_q, temperature=a.temperature,
                              max_searches=a.max_searches, batch_size=a.batch, seed=a.seed + b + 1000 * i,
                              max_new_tokens=a.max_new_tokens, strict_limit=a.strict_limit)
            for r in rs:
                f.write(json.dumps(r) + "\n")
            f.flush()
            total += rs
            dt = time.time() - t0
            rate, nq = mixed_rate(total)
            print(f"{len(total)} rollouts, {dt / len(total):.2f} s/rollout, "
                  f"EM {100 * sum(r['reward'] for r in total) / len(total):.1f}, "
                  f"mixed-outcome {100 * rate:.1f}% of {nq} questions, "
                  f"searches/rollout {sum(r['n_search'] for r in total) / len(total):.2f}", flush=True)


if __name__ == "__main__":
    main()
