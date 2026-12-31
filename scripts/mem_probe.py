"""Measures how much GPU memory training really needs, phase by phase.

Runs a few trainer updates and logs PyTorch's own peak counters around each forward pass, each backward
pass, the optimizer step, and one scoring pass:
    max_memory_allocated   memory tensors actually used (what training needs)
    max_memory_reserved    memory PyTorch held from the card (what another process cannot have)
Each reading is the peak since the phase began, so it includes whatever was already held.

By default it trains on the groups with the longest attempts, because memory grows with length and the
worst case is what ends a run. Writes mem_phases.jsonl, mem_summary.json and manifest.json to --out_dir.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sars.trainer as trainer_mod  # noqa: E402
from sars.trainer import Trainer, build_groups, evaluate, load_rollouts  # noqa: E402

PHASES = ("forward", "backward", "optimizer_step", "eval")


class CudaMeter:
    """PyTorch's peak counters; zeros on a machine with no GPU."""

    def __init__(self):
        self.cuda = torch.cuda.is_available()

    def reset(self):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def allocated(self):
        return torch.cuda.max_memory_allocated() if self.cuda else 0

    def reserved(self):
        return torch.cuda.max_memory_reserved() if self.cuda else 0


def longest_first(groups):
    return sorted(groups, key=lambda g: -max(len(r["ids"]) for r in g))


def run_probe(model, tok, env, groups, tune_qs, out_dir, *, arm, lr, updates, groups_per_update, micro, max_len,
              loss_kwargs, eval_batch, max_new_tokens, meter=None, config=None):
    out_dir = os.fspath(out_dir)
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        raise FileExistsError(f"{out_dir} already holds a finished probe")
    os.makedirs(out_dir, exist_ok=True)
    meter = meter or CudaMeter()
    rows, state = [], {"update": None}

    def measured(phase, fn, **extra):
        def wrapper(*a, **k):
            meter.reset()
            out = fn(*a, **k)
            alloc = meter.allocated()
            rows.append({"update": state["update"], "phase": phase, "max_allocated_bytes": alloc,
                         "max_reserved_bytes": meter.reserved(), **{n: f() for n, f in extra.items()}})
            return out
        return wrapper

    trainer = Trainer(model, tok, arm, lr, max_len=max_len, micro=micro, loss_kwargs=loss_kwargs)
    real_logps, real_backward, real_step = trainer_mod._token_logps, torch.Tensor.backward, trainer.opt.step
    trainer_mod._token_logps = measured("forward", real_logps, grad=torch.is_grad_enabled)
    torch.Tensor.backward = measured("backward", real_backward)
    trainer.opt.step = measured("optimizer_step", real_step)
    t0 = time.time()
    try:
        for u in range(1, updates + 1):
            state["update"] = u
            start = ((u - 1) * groups_per_update) % len(groups)
            trainer.update([groups[(start + i) % len(groups)] for i in range(groups_per_update)])
    finally:
        trainer_mod._token_logps, torch.Tensor.backward = real_logps, real_backward
    state["update"] = None
    measured("eval", evaluate)(model, tok, env, tune_qs, batch_size=eval_batch, max_new_tokens=max_new_tokens)
    peak = {p: {"max_allocated_bytes": max(r["max_allocated_bytes"] for r in rows if r["phase"] == p),
                "max_reserved_bytes": max(r["max_reserved_bytes"] for r in rows if r["phase"] == p)}
            for p in PHASES}
    for p in peak.values():
        p["max_allocated_gb"], p["max_reserved_gb"] = p["max_allocated_bytes"] / 2 ** 30, p["max_reserved_bytes"] / 2 ** 30
    summary = {"updates": updates, "cuda": bool(getattr(meter, "cuda", False)), "peak": peak,
               "seconds": time.time() - t0, "longest_attempt_tokens": max(len(r["ids"]) for g in groups for r in g),
               "total_gb": (torch.cuda.get_device_properties(0).total_memory / 2 ** 30
                            if getattr(meter, "cuda", False) else None)}
    with open(os.path.join(out_dir, "mem_phases.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "mem_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    files = {}
    for name in ("mem_phases.jsonl", "mem_summary.json"):
        data = open(os.path.join(out_dir, name), "rb").read()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump({"schema": 1, "check": "mem_probe", "config": config or {}, "files": files}, f, indent=1)
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    from sars.env import SearchEnv, load_questions
    from sars.modeling import add_lora, load_base, load_tokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", required=True, help="file or glob of rollout files")
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--arm", default="oapl")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--updates", type=int, default=5)
    ap.add_argument("--groups_per_update", type=int, default=8)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--eval_batch", type=int, default=128)
    ap.add_argument("--n_tune", type=int, default=300)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--group_sampling", default="uniform")
    ap.add_argument("--beta2", type=float, default=0.5)
    ap.add_argument("--order", choices=["longest", "as_built"], default="longest")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    rollouts = []
    for p in sorted(glob.glob(a.rollouts)):
        rollouts += load_rollouts(p)
    groups = build_groups(rollouts, a.m, a.seed, mode=a.group_sampling)
    if a.order == "longest":
        groups = longest_first(groups)
    env = SearchEnv(os.path.join(a.data, "corpus.jsonl"))
    tune = load_questions(os.path.join(a.data, "tune.jsonl"))[: a.n_tune]
    tok = load_tokenizer(a.model)
    model = add_lora(load_base(a.model), a.lora_r, a.lora_targets.split(","))
    summary = run_probe(model, tok, env, groups, tune, a.out_dir, arm=a.arm, lr=a.lr, updates=a.updates,
                        groups_per_update=a.groups_per_update, micro=a.micro, max_len=a.max_len,
                        loss_kwargs={"beta2": a.beta2, "length_norm": True}, eval_batch=a.eval_batch,
                        max_new_tokens=a.max_new_tokens, config={"argv": argv, "n_groups": len(groups)})
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
