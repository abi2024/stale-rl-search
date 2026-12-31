"""The serving validity checks, run against a stand-in server that has (or lacks) the stale-cache behaviour."""
import hashlib
import importlib.util
import json
import os

import pytest
import torch

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.trainer import Trainer
from tests.stub_vllm import StubVLLM, reply
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vs = _load("validate_serving")


class FakeLoRAServer:
    """Enough of vLLM's adapter and prefix-cache behaviour to tell the five arms apart.

    An adapter's "weights" are the bytes of its file, read when it is loaded. A cached prefix remembers the
    weights it was computed with. With `stale_bug`, the cache key is (name, path, salt, prompt), as the v0.35.0
    docs describe, so an in-place reload is answered from the old weights. Without it the key includes the weights.
    """

    def __init__(self, stale_bug=True):
        self.stale_bug, self.adapters, self.cache, self.resets, self.n = stale_bug, {}, {}, 0, 0
        self.events = []   # ("load" | "unload", name, adapters loaded just before)
        self.stub = StubVLLM(self.script, post_routes={"/v1/load_lora_adapter": self.load,
                                                        "/v1/unload_lora_adapter": self.unload,
                                                        "/reset_prefix_cache": self.reset})

    def load(self, body):
        name, path = body["lora_name"], body["lora_path"]
        self.events.append(("load", name, len(self.adapters)))
        if name in self.adapters and not body.get("load_inplace"):
            return 400, {"error": f"adapter {name} is already loaded"}
        if len(self.adapters) >= 2 and name not in self.adapters:
            return 400, {"error": "max_loras is 2"}
        with open(os.path.join(path, "adapter_model.safetensors"), "rb") as f:
            self.adapters[name] = {"path": path, "fp": hashlib.sha256(f.read()).hexdigest()}
        return 200, f"Success: LoRA adapter '{name}' added successfully"

    def unload(self, body):
        self.events.append(("unload", body["lora_name"], len(self.adapters)))
        if self.adapters.pop(body["lora_name"], None) is None:
            return 404, {"error": "no such adapter"}
        return 200, "Success"

    def reset(self, body):
        self.cache.clear()
        self.resets += 1
        return 200, {}

    def script(self, body, n):
        a = self.adapters.get(body["model"])
        if a is None:
            return reply([], status=404)
        key = (body["model"], a["path"], body.get("cache_salt"), tuple(body["prompt"]))
        if not self.stale_bug:
            key += (a["fp"],)
        hit = key in self.cache
        fp = self.cache.setdefault(key, a["fp"])
        h = hashlib.sha256((fp + json.dumps(body["prompt"])).encode()).digest()
        self.n += 1
        k = min(6, body["max_tokens"])
        return reply([10 + h[i] % 50 for i in range(k)],
                     logprobs=[-(h[i + 8] % 100) / 100 - 1e-5 * (self.n % 3) for i in range(k)],
                     cached_tokens=len(body["prompt"]) - 1 if hit else 0)


def _adapters(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    out = []
    for tag in ("a", "b"):
        d = tmp_path / f"adapter_{tag}"
        d.mkdir()
        (d / "adapter_model.safetensors").write_bytes(f"weights of {tag}".encode() * 50)
        (d / "adapter_config.json").write_text("{}")
        out.append(d)
    return out


def _run_cache(tmp_path, server, **kw):
    a, b = _adapters(tmp_path)
    prompts = [[1, 2, 3, 40 + i, 5, 6, 7] for i in range(4)]
    with server.stub as stub:
        return vs.run_cache_check(stub.url, a, b, prompts, tmp_path / "out", tag="t", max_tokens=6, **kw), a, b


def test_cache_check_tells_the_five_arms_apart_on_a_server_with_the_stale_cache(tmp_path):
    server = FakeLoRAServer(stale_bug=True)
    summary, a, b = _run_cache(tmp_path, server)
    arms = {r["arm"]: r for r in summary["arms"]}
    assert set(arms) == {1, 2, 3, 4, 5}
    assert arms[1]["n_cached"] == 4 and arms[1]["n_stale"] == 4          # in place: answered from the old weights
    assert arms[2]["n_stale"] == 0 and arms[3]["n_stale"] == 0 and arms[4]["n_stale"] == 0
    assert arms[3]["n_cached"] == 0 and arms[3]["names"] == ["t-policy-v1", "t-policy-v2"]
    assert arms[5]["n_cached"] == 4 and arms[5]["n_stale"] == 0 and arms[5]["n_diverged"] == 0
    assert 0 < summary["raw_epsilon"] <= 2e-5 + 1e-12 and summary["ten_x_epsilon"] == 10 * summary["raw_epsilon"]
    assert summary["epsilon_floor"] == 1e-4 and summary["effective_threshold"] == summary["ten_x_epsilon"]
    assert summary["floor_triggered"] is False                          # 10 x epsilon is above the floor here
    assert summary["h3"] == "pass: arm 1 shows stale hits and arm 3 shows none"
    assert summary["kill_switch_1_cache_line"] == "pass"
    assert not server.adapters                                           # everything it loaded was unloaded


def test_cache_check_writes_raw_rows_and_a_manifest_with_checksums_of_both_adapters(tmp_path):
    summary, a, b = _run_cache(tmp_path, FakeLoRAServer())
    out = tmp_path / "out"
    rows = [json.loads(l) for l in open(out / "cache_requests.jsonl")]
    assert len(rows) == 5 * 4 * 4                                        # arms x phases x prompts
    assert {r["phase"] for r in rows} == {"warm_1", "warm_2", "after", "reference"}
    assert all({"arm", "model", "cache_salt", "prompt_index", "cached_tokens", "token_ids", "token_logprobs"}
               <= set(r) for r in rows)
    assert all(r["cached_tokens"] > 0 for r in rows if r["phase"] == "warm_2")       # the cache was in play
    manifest = json.load(open(out / "manifest.json"))
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    assert manifest["adapters"]["a"]["sha256"] == sha(a / "adapter_model.safetensors")
    assert manifest["adapters"]["b"]["sha256"] == sha(b / "adapter_model.safetensors")
    assert manifest["adapters"]["a"]["sha256"] != manifest["adapters"]["b"]["sha256"]
    for name in ("cache_requests.jsonl", "cache_summary.json"):
        assert manifest["files"][name]["sha256"] == sha(out / name)
    assert json.load(open(out / "cache_summary.json")) == summary
    diffs = [d for r in summary["arms"] if r["arm"] == 5 for d in r["token_diffs"]]
    assert len(diffs) == 4 * 6 and max(diffs) <= 2e-5 + 1e-12


def test_cache_check_reports_no_stale_hits_when_the_server_already_invalidates(tmp_path):
    summary, _, _ = _run_cache(tmp_path, FakeLoRAServer(stale_bug=False))
    arms = {r["arm"]: r for r in summary["arms"]}
    assert arms[1]["n_cached"] == 0 and arms[1]["n_stale"] == 0
    assert summary["h3"].startswith("not shown: arm 1 has no cached tokens")
    assert summary["kill_switch_1_cache_line"] == "pass"


def test_epsilon_comes_from_the_control_arm_only(tmp_path):
    with_control, _, _ = _run_cache(tmp_path / "x", FakeLoRAServer(), arms=(5, 1))
    assert with_control["raw_epsilon"] is not None and with_control["raw_epsilon"] > 0
    without, _, _ = _run_cache(tmp_path / "y", FakeLoRAServer(), arms=(1, 2, 3, 4))
    assert without["raw_epsilon"] is None and without["ten_x_epsilon"] is None
    assert without["effective_threshold"] == 1e-4 and without["floor_triggered"] is True


def test_floor_sets_the_threshold_when_ten_epsilon_is_below_it_and_the_summary_says_so(tmp_path):
    summary, _, _ = _run_cache(tmp_path, FakeLoRAServer(), epsilon_floor=1e-2)
    assert summary["floor_triggered"] is True and summary["epsilon_floor"] == 1e-2
    assert summary["effective_threshold"] == 1e-2 > summary["ten_x_epsilon"] == 10 * summary["raw_epsilon"]
    assert {r["arm"]: r["n_stale"] for r in summary["arms"]} == {1: 4, 2: 0, 3: 0, 4: 0, 5: 0}


def test_every_arm_starts_with_nothing_loaded_and_never_exceeds_two_adapters(tmp_path):
    server = FakeLoRAServer()
    _run_cache(tmp_path, server)
    seen, first_loads = set(), {}
    for kind, name, n_before in server.events:
        if kind == "load" and name not in seen:
            seen.add(name)
            first_loads[name] = n_before
    for primary in ("t-arm1", "t-arm2", "t-policy-v1", "t-arm4", "t-arm5"):
        assert first_loads[primary] == 0                                           # nothing left from the arm before
    assert max(n for kind, _, n in server.events if kind == "load") <= 1          # so never more than two loaded
    unloads = [name for kind, name, _ in server.events if kind == "unload"]
    assert sorted(seen) == sorted(unloads) and len(seen) == 5 + 5 + 1 and not server.adapters


def test_arm_4_can_use_the_reset_endpoint_instead_of_a_salt(tmp_path):
    server = FakeLoRAServer()
    summary, _, _ = _run_cache(tmp_path, server, arm4_mode="reset")
    arm4 = [r for r in summary["arms"] if r["arm"] == 4][0]
    assert server.resets == 1 and arm4["n_stale"] == 0 and arm4["n_cached"] == 0 and arm4["mode"] == "reset"


def test_cache_check_refuses_two_identical_adapters_and_an_existing_run(tmp_path):
    a, b = _adapters(tmp_path)
    (b / "adapter_model.safetensors").write_bytes((a / "adapter_model.safetensors").read_bytes())
    with pytest.raises(ValueError, match="same weights"):
        vs.run_cache_check("http://127.0.0.1:1", a, b, [[1, 2]], tmp_path / "out", tag="t")
    (b / "adapter_model.safetensors").write_bytes(b"other weights")
    (tmp_path / "out2").mkdir()
    (tmp_path / "out2" / "manifest.json").write_text("{}")
    with pytest.raises(FileExistsError):
        vs.run_cache_check("http://127.0.0.1:1", a, b, [[1, 2]], tmp_path / "out2", tag="t")


# ---------------------------------------------------------------- engine against trainer

def _episodes(tmp_path, offsets):
    """Episodes in the client's format whose engine logprobs are the trainer's plus a known offset per episode."""
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    rs = [r for r in run_rollouts(model, tok, env, qs, n_per_q=2, max_new_tokens=8, batch_size=8, seed=1)
          if r["spans"]][: len(offsets)]
    tr = Trainer(model, tok, "oapl", lr=1e-3, max_len=4096, micro=2)
    lps = tr._logps(rs, grad=False)
    eps = []
    for r, lp, off in zip(rs, lps, offsets):
        turns = [{"turn": i, "token_logprobs": [float(lp[j]) + off for j in range(s, e)]}
                 for i, (s, e) in enumerate(r["spans"])]
        eps.append({"qid": r["qid"], "sample": r.get("sample", 0), "ids": r["ids"], "spans": r["spans"],
                    "turns": turns})
    return eps, (lambda batch: tr._logps(batch, grad=False))


def test_logprob_check_reports_token_gaps_episode_sums_and_exp_s_minus_one(tmp_path):
    offsets = [0.0, 0.01, -0.02]
    eps, score = _episodes(tmp_path, offsets)
    summary = vs.run_logprob_check(eps, score, tmp_path / "lp", batch_invariant=True, config={"k": 1})
    n_tok = [sum(e - s for s, e in ep["spans"]) for ep in eps]
    rows = [json.loads(l) for l in open(tmp_path / "lp" / "logprob_episodes.jsonl")]
    assert [r["n_tokens"] for r in rows] == n_tok and summary["n_episodes"] == 3 and summary["n_skipped"] == 0
    for r, off, n in zip(rows, offsets, n_tok):
        assert r["S"] == pytest.approx(off * n, abs=1e-4) and r["exp_S_minus_1"] == pytest.approx(
            torch.expm1(torch.tensor(off * n)).item(), abs=1e-4)
        assert r["max_gap"] == pytest.approx(abs(off), abs=1e-5)
    assert summary["token_gap"]["max"] == pytest.approx(0.02, abs=1e-5) and summary["n_tokens"] == sum(n_tok)
    assert summary["token_gap"]["median"] <= summary["token_gap"]["p99"] <= summary["token_gap"]["max"]
    assert summary["episode"]["max_abs_S"] == pytest.approx(max(abs(o * n) for o, n in zip(offsets, n_tok)), abs=1e-4)
    assert summary["batch_invariant"] is True
    manifest = json.load(open(tmp_path / "lp" / "manifest.json"))
    assert set(manifest["files"]) == {"logprob_episodes.jsonl", "logprob_summary.json"} and manifest["config"] == {"k": 1}


def test_logprob_check_skips_and_counts_an_episode_whose_tokens_do_not_line_up(tmp_path):
    eps, score = _episodes(tmp_path, [0.0, 0.0])
    eps[1]["turns"][0]["token_logprobs"] = eps[1]["turns"][0]["token_logprobs"][:-1]
    summary = vs.run_logprob_check(eps, score, tmp_path / "lp", batch_invariant=False, config={})
    assert summary["n_episodes"] == 1 and summary["n_skipped"] == 1 and summary["batch_invariant"] is False


def test_validity_scripts_hold_no_hardcoded_workspace_path():
    for name in ("validate_serving.py", "mem_probe.py"):
        assert "/workspace" not in open(os.path.join(ROOT, "scripts", name)).read()
