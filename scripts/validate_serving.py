"""Validity checks for serving rollouts through vLLM, run before any refresh-arm training.

    cache     five-arm LoRA prefix-cache check: does a request after an adapter swap reuse work done
              with the old weights?
    logprobs  engine-against-trainer check: do the logprobs vLLM reports for the tokens it sampled match
              the trainer's teacher-forced log-softmax of the same tokens?

Both write raw JSONL, a summary and a `manifest.json` with a SHA-256 of every file into `--out_dir`.

The cache check needs a server started with
    VLLM_ALLOW_RUNTIME_LORA_UPDATING=True vllm serve <model> --enable-lora --max-loras 2 \\
        --enable-prompt-tokens-details ...
and it must be able to read `--out_dir`, because the adapters it loads are copied there.
"""
import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sars.vllm_client import VLLMEngine  # noqa: E402

WEIGHTS = "adapter_model.safetensors"
ARMS = {1: "in place: same name, same path, files overwritten",
        2: "same name, new path",
        3: "versioned name: policy-v1 then policy-v2",
        4: "arm 1 plus a cache reset or a new cache_salt",
        5: "control: A replaced by A, same name and path"}


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def write_manifest(out_dir, files, **extra):
    """`manifest.json` with the size and SHA-256 of each named file in `out_dir`."""
    manifest = {"schema": 1, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra,
                "files": {n: {"bytes": os.path.getsize(os.path.join(out_dir, n)),
                              "sha256": sha256_file(os.path.join(out_dir, n))} for n in files}}
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return manifest


def _fresh_out_dir(out_dir):
    out_dir = os.fspath(out_dir)
    if os.path.exists(os.path.join(out_dir, "manifest.json")):
        raise FileExistsError(f"{out_dir} already holds a finished check")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


# ---------------------------------------------------------------- cache check

class Admin:
    """The adapter and cache routes of a vLLM server."""

    def __init__(self, base_url):
        import httpx
        self.http = httpx.Client(base_url=base_url.rstrip("/"), timeout=120.0)
        self.loaded = []

    def _post(self, path, body):
        r = self.http.post(path, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"POST {path} {body} -> HTTP {r.status_code}: {r.text[:300]}")

    def load(self, name, path, inplace=False):
        body = {"lora_name": name, "lora_path": os.fspath(path)}
        if inplace:
            body["load_inplace"] = True
        self._post("/v1/load_lora_adapter", body)
        if name not in self.loaded:
            self.loaded.append(name)

    def unload_all(self):
        for name in list(self.loaded):
            self._post("/v1/unload_lora_adapter", {"lora_name": name})
            self.loaded.remove(name)

    def reset_prefix_cache(self):
        self._post("/reset_prefix_cache", {})

    def server_info(self):
        v = self.http.get("/version")
        return {"version": v.json() if v.status_code == 200 else None}

    def close(self):
        self.http.close()


def _probe(base_url, model, prompts, *, salt, max_tokens, seed):
    """One greedy request per prompt, one at a time, so what is cached when is not left to scheduling."""
    async def go():
        engine = VLLMEngine(base_url, model, cache_salt=salt)
        try:
            out = []
            for i, p in enumerate(prompts):
                g = await engine.generate(p, max_tokens=max_tokens, temperature=0.0, seed=seed)
                out.append({"prompt_index": i, "cached_tokens": g.cached_tokens, "token_ids": list(g.token_ids),
                            "token_logprobs": list(g.token_logprobs)})
            return out
        finally:
            await engine.aclose()
    return asyncio.run(go())


def _place(src, dst):
    """Puts the adapter files of `src` at `dst`, overwriting files already there (the in-place case)."""
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if os.path.isfile(os.path.join(src, name)):
            shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    return dst


def compare(after, reference):
    """Per-token |logprob difference| up to the first token where the two answers part, and whether they part."""
    diffs = []
    for a, r, la, lr in zip(after["token_ids"], reference["token_ids"], after["token_logprobs"],
                            reference["token_logprobs"]):
        if a != r:
            return diffs, True
        diffs.append(abs(la - lr))
    return diffs, len(after["token_ids"]) != len(reference["token_ids"])


def _run_arm(arm, admin, base_url, a_dir, b_dir, work, prompts, tag, arm4_mode, max_tokens, seed, rows):
    if admin.loaded:
        raise RuntimeError(f"arm {arm} would start with adapters still loaded: {admin.loaded}")
    target = a_dir if arm == 5 else b_dir
    name = f"{tag}-policy-v1" if arm == 3 else f"{tag}-arm{arm}"
    path = _place(a_dir, os.path.join(work, f"arm{arm}", "adapter"))
    probe_name, salt, names, mode = name, None, [name], None

    def probe(phase, model, s):
        got = _probe(base_url, model, prompts, salt=s, max_tokens=max_tokens, seed=seed)
        rows.extend({"arm": arm, "phase": phase, "model": model, "cache_salt": s, **g} for g in got)
        return got

    admin.load(name, path)
    probe("warm_1", name, None)
    probe("warm_2", name, None)
    if arm in (1, 4, 5):
        _place(target, path)
        admin.load(name, path, inplace=True)
    if arm == 2:
        admin.load(name, _place(target, os.path.join(work, "arm2", "adapter_new_path")), inplace=True)
    if arm == 3:
        probe_name = f"{tag}-policy-v2"
        names.append(probe_name)
        admin.load(probe_name, _place(target, os.path.join(work, "arm3", "adapter_v2")))
    if arm == 4:
        mode = arm4_mode
        if arm4_mode == "reset":
            admin.reset_prefix_cache()
        else:
            salt = f"{tag}-arm4-v2"
    after = probe("after", probe_name, salt)
    admin.unload_all()
    ref_name = f"{tag}-arm{arm}-reference"
    admin.load(ref_name, _place(target, os.path.join(work, f"arm{arm}", "reference")))
    reference = probe("reference", ref_name, f"{tag}-reference-{arm}")
    admin.unload_all()
    per_prompt = []
    for x, r in zip(after, reference):
        diffs, diverged = compare(x, r)
        per_prompt.append({"prompt_index": x["prompt_index"], "cached_tokens": x["cached_tokens"],
                           "diverged": diverged, "max_diff": max(diffs) if diffs else 0.0, "diffs": diffs})
    out = {"arm": arm, "what": ARMS[arm], "names": names, "per_prompt": per_prompt,
           "token_diffs": [d for p in per_prompt for d in p["diffs"]]}
    if mode:
        out["mode"] = mode
    return out


def run_cache_check(base_url, adapter_a, adapter_b, prompts, out_dir, *, tag="validity", arm4_mode="salt",
                    max_tokens=16, seed=0, epsilon_floor=1e-4, arms=(5, 1, 2, 3, 4), config=None):
    """Runs the arms and writes cache_requests.jsonl, cache_summary.json and manifest.json. Returns the summary.

    Every adapter an arm loads is unloaded before the next arm starts, so no arm sees another's state and
    at most two adapters are ever loaded.
    epsilon is the 99th-percentile per-token difference in arm 5 (the same weights, reloaded in place).
    A stale hit is a request with cached_tokens > 0 whose answer differs from a clean answer by the new
    weights: either a different token, or a logprob more than max(10 * epsilon, epsilon_floor) away.
    """
    if arm4_mode not in ("salt", "reset"):
        raise ValueError(f"arm4_mode must be salt or reset, not {arm4_mode!r}")
    a_dir, b_dir = os.fspath(adapter_a), os.fspath(adapter_b)
    shas = {"a": {"path": a_dir, "sha256": sha256_file(os.path.join(a_dir, WEIGHTS))},
            "b": {"path": b_dir, "sha256": sha256_file(os.path.join(b_dir, WEIGHTS))}}
    if shas["a"]["sha256"] == shas["b"]["sha256"]:
        raise ValueError("adapters A and B hold the same weights; the check needs two different adapters")
    out_dir = _fresh_out_dir(out_dir)
    work = os.path.join(out_dir, "work")
    admin, rows, results = Admin(base_url), [], []
    try:
        server = admin.server_info()
        for arm in arms:
            results.append(_run_arm(arm, admin, base_url, a_dir, b_dir, work, prompts, tag, arm4_mode, max_tokens,
                                    seed, rows))
    finally:
        try:
            admin.unload_all()
        finally:
            admin.close()
    results.sort(key=lambda r: r["arm"])
    control = [r for r in results if r["arm"] == 5]
    eps = float(np.percentile(control[0]["token_diffs"], 99)) if control and control[0]["token_diffs"] else None
    threshold = max(10 * eps, epsilon_floor) if eps is not None else epsilon_floor
    for r in results:
        r["n_requests"] = len(r["per_prompt"])
        r["n_cached"] = sum(1 for p in r["per_prompt"] if (p["cached_tokens"] or 0) > 0)
        r["n_diverged"] = sum(1 for p in r["per_prompt"] if p["diverged"])
        r["n_stale"] = sum(1 for p in r["per_prompt"]
                           if (p["cached_tokens"] or 0) > 0 and (p["diverged"] or p["max_diff"] > threshold))
        d = r["token_diffs"]
        r["diff"] = ({"n": len(d), "median": float(np.median(d)), "p99": float(np.percentile(d, 99)),
                      "max": float(max(d)), "share_over_threshold": float(np.mean(np.array(d) > threshold))}
                     if d else {"n": 0})
        for p in r["per_prompt"]:
            del p["diffs"]
    by = {r["arm"]: r for r in results}
    ten_x = 10 * eps if eps is not None else None
    summary = {"raw_epsilon": eps, "ten_x_epsilon": ten_x, "epsilon_floor": epsilon_floor,
               "effective_threshold": threshold, "floor_triggered": ten_x is None or ten_x < epsilon_floor,
               "arms": results,
               "n_prompts": len(prompts), "max_tokens": max_tokens, "arm4_mode": arm4_mode}
    if 1 in by and 3 in by:
        if by[1]["n_cached"] == 0:
            summary["h3"] = "not shown: arm 1 has no cached tokens, so this server already invalidates the cache"
        elif by[1]["n_stale"] > 0 and by[3]["n_stale"] == 0:
            summary["h3"] = "pass: arm 1 shows stale hits and arm 3 shows none"
        else:
            summary["h3"] = f"fail: arm 1 has {by[1]['n_stale']} stale hits and arm 3 has {by[3]['n_stale']}"
    if 3 in by:
        summary["kill_switch_1_cache_line"] = "pass" if by[3]["n_stale"] == 0 else "fail"
    with open(os.path.join(out_dir, "cache_requests.jsonl"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(os.path.join(out_dir, "cache_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    shutil.rmtree(work, ignore_errors=True)
    write_manifest(out_dir, ["cache_requests.jsonl", "cache_summary.json"], check="cache", adapters=shas,
                   server=server, config=config or {})
    return summary


# ---------------------------------------------------------------- engine against trainer

def run_logprob_check(episodes, score, out_dir, *, batch_invariant, config, batch=8):
    """Compares, token by token, the logprob vLLM reported for each sampled token with the trainer's.

    `episodes` are rows of a recorded run's episodes.jsonl. `score(batch)` returns one 1-D tensor of
    per-position logprobs per episode, as `Trainer._logps` does (teacher-forced, log-softmax in float32).
    For an episode, S is the sum over its tokens of (engine - trainer); exp(S) - 1 is the relative error that
    gap puts on the episode's probability ratio.
    """
    out_dir = _fresh_out_dir(out_dir)
    rows, gaps, skipped = [], [], 0
    for b in range(0, len(episodes), batch):
        chunk = episodes[b: b + batch]
        for ep, lp in zip(chunk, score(chunk)):
            engine = [x for t in ep["turns"] for x in t["token_logprobs"]]
            trainer = [float(lp[j]) for s, e in ep["spans"] for j in range(max(s, 1), min(e, len(lp)))]
            if len(engine) != len(trainer) or not engine:
                skipped += 1
                continue
            d = np.array(engine) - np.array(trainer)
            s_sum = float(d.sum())
            gaps.append(np.abs(d))
            rows.append({"qid": ep["qid"], "sample": ep.get("sample"), "n_tokens": len(engine), "S": s_sum,
                         "exp_S_minus_1": float(np.expm1(s_sum)), "max_gap": float(np.abs(d).max()),
                         "median_gap": float(np.median(np.abs(d)))})
    allgaps = np.concatenate(gaps) if gaps else np.array([])
    s_all = np.array([r["S"] for r in rows])
    summary = {"n_episodes": len(rows), "n_skipped": skipped, "n_tokens": int(allgaps.size),
               "batch_invariant": bool(batch_invariant)}
    if rows:
        summary["token_gap"] = {"median": float(np.median(allgaps)), "p99": float(np.percentile(allgaps, 99)),
                                "max": float(allgaps.max())}
        summary["episode"] = {"median_abs_S": float(np.median(np.abs(s_all))),
                              "p99_abs_S": float(np.percentile(np.abs(s_all), 99)),
                              "max_abs_S": float(np.abs(s_all).max()), "mean_S": float(s_all.mean()),
                              "max_abs_exp_S_minus_1": float(np.abs(np.expm1(s_all)).max())}
    with open(os.path.join(out_dir, "logprob_episodes.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "logprob_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write_manifest(out_dir, ["logprob_episodes.jsonl", "logprob_summary.json"], check="logprobs", config=config)
    return summary


# ---------------------------------------------------------------- command line

def _cmd_cache(a, argv):
    from sars.agent import PromptFormat
    from sars.env import load_questions
    from sars.modeling import load_tokenizer
    fmt = PromptFormat(load_tokenizer(a.tokenizer))
    qs = load_questions(os.path.join(a.data, f"{a.split}.jsonl"))[: a.n_prompts]
    prompts = [fmt.start_ids(q.question) for q in qs]
    summary = run_cache_check(a.base_url, a.adapter_a, a.adapter_b, prompts, a.out_dir, tag=a.tag,
                              arm4_mode=a.arm4_mode, max_tokens=a.max_tokens, seed=a.seed,
                              epsilon_floor=a.epsilon_floor, config={"argv": argv, "qids": [q.qid for q in qs]})
    for r in summary["arms"]:
        print(f"arm {r['arm']}: cached {r['n_cached']}/{r['n_requests']}  stale {r['n_stale']}  "
              f"diverged {r['n_diverged']}  ({r['what']})")
    print(json.dumps({k: summary.get(k) for k in ("raw_epsilon", "ten_x_epsilon", "epsilon_floor",
                                                   "effective_threshold", "floor_triggered", "h3",
                                                   "kill_switch_1_cache_line")}))
    return 0 if summary.get("kill_switch_1_cache_line") == "pass" else 4


def _cmd_logprobs(a, argv):
    from peft import PeftModel
    from sars.modeling import load_base, load_tokenizer
    import torch
    from sars.trainer import _token_logps
    with open(os.path.join(a.run_dir, "episodes.jsonl")) as f:
        episodes = [json.loads(line) for line in f][: a.n]
    tok = load_tokenizer(a.model)
    model = PeftModel.from_pretrained(load_base(a.model), a.adapter) if a.adapter else load_base(a.model)
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def score(batch):   # the trainer's own scoring function: teacher-forced, log-softmax in float32
        with torch.no_grad():
            return _token_logps(model, batch, pad_id, a.max_len)

    config = {"argv": argv, "run_dir": a.run_dir, "model": a.model, "adapter": a.adapter,
              "adapter_sha256": sha256_file(os.path.join(a.adapter, WEIGHTS)) if a.adapter else None,
              "run_manifest_sha256": sha256_file(os.path.join(a.run_dir, "manifest.json"))}
    summary = run_logprob_check(episodes, score, a.out_dir,
                                batch_invariant=a.batch_invariant, config=config, batch=a.micro)
    print(json.dumps(summary))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--base_url", default="http://127.0.0.1:8000")
    c.add_argument("--adapter_a", required=True, help="directory of the adapter served first")
    c.add_argument("--adapter_b", required=True, help="directory of a different adapter swapped in")
    c.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    c.add_argument("--data", default="data")
    c.add_argument("--split", default="tune")
    c.add_argument("--n_prompts", type=int, default=20)
    c.add_argument("--max_tokens", type=int, default=16)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--arm4_mode", choices=["salt", "reset"], default="salt")
    c.add_argument("--epsilon_floor", type=float, default=1e-4)
    c.add_argument("--tag", default="", help="prefix of the adapter names; default is unique per run")
    c.add_argument("--out_dir", required=True)
    lp = sub.add_parser("logprobs")
    lp.add_argument("--run_dir", required=True, help="a run recorded by scripts/vllm_rollouts.py")
    lp.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    lp.add_argument("--adapter", default="", help="the adapter the run was served with; empty for the base model")
    lp.add_argument("--n", type=int, default=200)
    lp.add_argument("--max_len", type=int, default=4096)
    lp.add_argument("--micro", type=int, default=4)
    lp.add_argument("--batch_invariant", action="store_true",
                    help="record that the server ran with VLLM_BATCH_INVARIANT=1")
    lp.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "cache":
        a.tag = a.tag or f"validity-{int(time.time())}"
        return _cmd_cache(a, argv)
    return _cmd_logprobs(a, argv)


if __name__ == "__main__":
    sys.exit(main())
