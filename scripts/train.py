"""Trains one arm on the frozen rollouts, picks the checkpoint on the tuning set, scores it on test."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora, load_base, load_tokenizer
from sars.trainer import build_groups, evaluate, load_rollouts, train_run


def git_commit():
    """Short commit hash of the code, or the GIT_COMMIT environment variable, or 'unknown'."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.check_output(["git", "-C", root, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


def git_sha():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        return subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_COMMIT", "unknown")


def vllm_version(vllm_bin):
    """The vLLM version installed beside `vllm_bin`, asked of that environment's own interpreter; None if absent."""
    python = os.path.join(os.path.dirname(vllm_bin), "python")
    if not os.path.exists(python):
        return None
    try:
        out = subprocess.check_output([python, "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
                                      stderr=subprocess.DEVNULL, timeout=60).decode().strip()
        return out or None
    except Exception:
        return None


def write_resolved_config(out, args, loss_kwargs):
    """Writes <out>/config_resolved.json before any training: every argument, the code version, the GPU and the
    library versions, so a run that dies still says what it was."""
    import peft
    import transformers
    cfg = {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": list(sys.argv),
           "args": dict(args), "loss_kwargs": dict(loss_kwargs), "git_sha": git_sha(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "env": {k: os.environ.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "OMP_NUM_THREADS", "HF_HOME")},
           "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                        "transformers": transformers.__version__, "peft": peft.__version__,
                        "vllm": vllm_version(args.get("vllm_bin") or "")}}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config_resolved.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["imit", "grpo", "tis_grpo", "oapl", "ggpo"])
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
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--group_sampling", choices=["stratified", "uniform", "all_mixed", "all_positive"],
                    default="uniform", help="stratified reproduces v1")
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--beta1", type=float, default=None)
    ap.add_argument("--beta2", type=float, default=None)
    ap.add_argument("--length_norm", action="store_true")
    ap.add_argument("--tis_cap", type=float, default=None)
    ap.add_argument("--clip_high", type=float, default=None)
    ap.add_argument("--kl_coef", type=float, default=None)
    ap.add_argument("--lr_schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--warmup_frac", type=float, default=0.0)
    ap.add_argument("--passage_words", type=int, default=80)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    lim = ap.add_mutually_exclusive_group()
    lim.add_argument("--strict_limit", dest="strict_limit", action="store_true", default=True)
    lim.add_argument("--legacy_limit", dest="strict_limit", action="store_false", help="v1 search-limit behaviour")
    ap.add_argument("--save_all_ckpts", action="store_true",
                    help="also save the adapter at every --ckpt_every evaluation, under <out>/checkpoints/ckpt_u<N>")
    ap.add_argument("--init_adapter", default="", help="start from a saved LoRA adapter instead of a fresh one")
    ap.add_argument("--refresh_at", default="", help="updates after which the rollouts are regenerated, e.g. 120")
    ap.add_argument("--refresh_n_per_q", type=int, default=16)
    ap.add_argument("--refresh_concurrency", type=int, default=256)
    ap.add_argument("--refresh_workers", type=int, default=1,
                    help="client processes for a refresh; --refresh_concurrency is split between them")
    ap.add_argument("--refresh_temperature", type=float, default=1.0)
    ap.add_argument("--refresh_n", type=int, default=0, help="first n training questions; 0 = all")
    ap.add_argument("--vllm_bin", default="/root/vllm-env/bin/vllm")
    ap.add_argument("--vllm_port", type=int, default=8000)
    ap.add_argument("--vllm_gpu_frac", type=float, default=0.90)
    ap.add_argument("--vllm_max_len", type=int, default=4096)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rollouts = []
    for p in sorted(glob.glob(a.rollouts)):
        rollouts += load_rollouts(p)
    if a.group_sampling == "all_positive" and a.arm != "imit":
        ap.error("--group_sampling all_positive has no wrong rollouts; it is only valid with --arm imit")
    loss_kwargs = {k: getattr(a, k) for k in ("beta", "beta1", "beta2", "tis_cap", "clip_high", "kl_coef")
                   if getattr(a, k) is not None}
    if a.length_norm:
        loss_kwargs["length_norm"] = True
    write_resolved_config(a.out, vars(a), loss_kwargs)
    groups = build_groups(rollouts, a.m, a.seed, mode=a.group_sampling)
    print(f"{len(rollouts)} rollouts -> {len(groups)} training groups ({a.group_sampling})", flush=True)
    env = SearchEnv(os.path.join(a.data, "corpus.jsonl"), passage_words=a.passage_words)
    tune = load_questions(os.path.join(a.data, "tune.jsonl"))[: a.n_tune]
    tok = load_tokenizer(a.model)
    if a.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(load_base(a.model), a.init_adapter, is_trainable=True)
        model.eval()
    else:
        model = add_lora(load_base(a.model), a.lora_r, a.lora_targets.split(","))
    refresh_at, refresh_fn = tuple(int(x) for x in a.refresh_at.split(",") if x), None
    if refresh_at:
        import functools
        from sars.refresh import make_refresh_fn, vllm_generate, vllm_serve_argv
        from sars.vllm_client import tokenizer_and_index
        train_qs = load_questions(os.path.join(a.data, "train.jsonl"))
        generate = vllm_generate(
            train_qs[: a.refresh_n] if a.refresh_n else train_qs, tok, env,
            serve_argv=vllm_serve_argv(a.vllm_bin, a.model, port=a.vllm_port, gpu_frac=a.vllm_gpu_frac,
                                       max_model_len=a.vllm_max_len, lora_rank=a.lora_r),
            base_url=f"http://127.0.0.1:{a.vllm_port}", config={"git_commit": git_commit(), "arm_seed": a.seed},
            n_per_q=a.refresh_n_per_q, temperature=a.refresh_temperature, concurrency=a.refresh_concurrency,
            seed=a.seed, max_new_tokens=a.max_new_tokens, workers=a.refresh_workers,
            worker_setup=functools.partial(tokenizer_and_index, a.model, os.path.join(a.data, "corpus.jsonl"),
                                           a.passage_words))
        refresh_fn = make_refresh_fn(os.path.join(a.out, "refreshes"), generate, m=a.m, seed=a.seed,
                                     mode=a.group_sampling)
    t0 = time.time()
    curve, best = train_run(model, tok, env, groups, tune, arm=a.arm, lr=a.lr, updates=a.updates,
                            groups_per_update=a.groups_per_update, ckpt_every=a.ckpt_every, seed=a.seed,
                            max_len=a.max_len, micro=a.micro, eval_batch=a.eval_batch, loss_kwargs=loss_kwargs,
                            lr_schedule=a.lr_schedule, warmup_frac=a.warmup_frac,
                            metrics_path=os.path.join(a.out, "train_metrics.jsonl"),
                            max_new_tokens=a.max_new_tokens, strict_limit=a.strict_limit,
                            refresh_at=refresh_at, refresh_fn=refresh_fn,
                            ckpt_dir=os.path.join(a.out, "checkpoints") if a.save_all_ckpts else None)
    config = dict(vars(a), loss_kwargs=loss_kwargs, git_commit=git_commit())
    result = {"config": config, "n_groups": len(groups), "curve": curve, "best_tune": best,
              "train_minutes": (time.time() - t0) / 60}
    if a.n_test:
        test = load_questions(os.path.join(a.data, "test.jsonl"))[: a.n_test]
        summary, per_q = evaluate(model, tok, env, test, batch_size=a.eval_batch,
                                  max_new_tokens=a.max_new_tokens, strict_limit=a.strict_limit)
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
