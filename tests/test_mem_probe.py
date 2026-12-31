"""The memory probe logs a peak for every phase of every update, and for the scoring pass."""
import importlib.util
import hashlib
import json
import os

import sars.trainer
from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.trainer import build_groups
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("mem_probe", os.path.join(ROOT, "scripts", "mem_probe.py"))
mp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp)


class FakeMeter:
    """Stands in for the CUDA peak counters: every reading is larger than the last."""

    def __init__(self):
        self.n, self.resets = 0, 0

    def reset(self):
        self.resets += 1

    def allocated(self):
        self.n += 1
        return 1000 + self.n

    def reserved(self):
        return 5000 + self.n


def test_probe_logs_each_phase_of_each_update_and_the_eval_pass(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    rs = run_rollouts(model, tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    groups = build_groups(rs, m=4, seed=0)
    original, meter = sars.trainer._token_logps, FakeMeter()
    summary = mp.run_probe(model, tok, env, groups, qs, tmp_path / "out", arm="oapl", lr=1e-2, updates=5,
                           groups_per_update=2, micro=2, max_len=2048, loss_kwargs={"length_norm": True},
                           eval_batch=4, max_new_tokens=8, meter=meter, config={"note": "test"})
    rows = [json.loads(l) for l in open(tmp_path / "out" / "mem_phases.jsonl")]
    for u in range(1, 6):
        phases = [r["phase"] for r in rows if r["update"] == u]
        assert {"forward", "backward", "optimizer_step"} == set(phases)
        assert phases.count("optimizer_step") == 1 and phases.index("forward") < phases.index("backward")
    assert [r["phase"] for r in rows if r["update"] is None] == ["eval"]
    assert {True, False} == {r["grad"] for r in rows if r["phase"] == "forward"}       # scoring and training passes
    assert all(r["max_reserved_bytes"] == r["max_allocated_bytes"] + 4000 for r in rows) and meter.resets == len(rows)
    assert set(summary["peak"]) == {"forward", "backward", "optimizer_step", "eval"}
    for phase, peak in summary["peak"].items():
        assert peak["max_allocated_bytes"] == max(r["max_allocated_bytes"] for r in rows if r["phase"] == phase)
    assert summary["updates"] == 5 and summary["cuda"] is False
    assert sars.trainer._token_logps is original                                         # the hooks were removed
    manifest = json.load(open(tmp_path / "out" / "manifest.json"))
    for name in ("mem_phases.jsonl", "mem_summary.json"):
        assert manifest["files"][name]["sha256"] == hashlib.sha256(open(tmp_path / "out" / name, "rb").read()).hexdigest()
    assert manifest["config"] == {"note": "test"}


def test_longest_first_puts_the_group_with_the_longest_attempt_first():
    groups = [[{"ids": [0] * 5}, {"ids": [0] * 9}], [{"ids": [0] * 30}], [{"ids": [0] * 12}, {"ids": [0] * 3}]]
    assert [max(len(r["ids"]) for r in g) for g in mp.longest_first(groups)] == [30, 12, 9]
