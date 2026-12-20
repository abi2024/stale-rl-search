"""Trains one arm on the frozen rollouts, picks the checkpoint on the tuning set, scores it on test."""
import argparse
import glob
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora, load_base, load_tokenizer
from sars.trainer import build_groups, evaluate, load_rollouts, train_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["imit", "grpo", "oapl", "ggpo"])
    ap.add_argument("--rollouts", required=True, help="file or glob of frozen rollout files")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--data", default="data")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m", type=int, default=8, help="rollouts per question used in training")
    ap.add_argument("--updates", type=int, default=240)
    ap.add_argument("--groups_per_update", type=int, default=8)
    ap.add_argument("--ckpt_every", type=int, default=60)
    ap.add_argument("--n_tune", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=1000, help="0 skips the test evaluation (learning-rate check)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rollouts = []
    for p in sorted(glob.glob(a.rollouts)):
        rollouts += load_rollouts(p)
    groups = build_groups(rollouts, a.m, a.seed)
    print(f"{len(rollouts)} rollouts -> {len(groups)} mixed-outcome training questions", flush=True)
    env = SearchEnv(os.path.join(a.data, "corpus.jsonl"))
    tune = load_questions(os.path.join(a.data, "tune.jsonl"))[: a.n_tune]
    tok = load_tokenizer(a.model)
    model = add_lora(load_base(a.model), a.lora_r, a.lora_targets.split(","))
    t0 = time.time()
    curve, best = train_run(model, tok, env, groups, tune, arm=a.arm, lr=a.lr, updates=a.updates,
                            groups_per_update=a.groups_per_update, ckpt_every=a.ckpt_every, seed=a.seed,
                            max_len=a.max_len, micro=a.micro, eval_batch=a.eval_batch)
    result = {"config": vars(a), "n_groups": len(groups), "curve": curve, "best_tune": best,
              "train_minutes": (time.time() - t0) / 60}
    if a.n_test:
        test = load_questions(os.path.join(a.data, "test.jsonl"))[: a.n_test]
        summary, per_q = evaluate(model, tok, env, test, batch_size=a.eval_batch)
        result["test"] = summary
        with open(os.path.join(a.out, "test_per_question.jsonl"), "w") as f:
            for r in per_q:
                f.write(json.dumps(r) + "\n")
        print("TEST", json.dumps(summary), flush=True)
        model.save_pretrained(os.path.join(a.out, "best_adapter"))
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
