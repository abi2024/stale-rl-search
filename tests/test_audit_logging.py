"""Audit records for a training run: what was run, on which groups, and how far the policy moved."""
import importlib.util
import json
import os
import re
import socket
import stat
import sys

import torch

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.refresh import ServerProcess
from sars.trainer import Trainer, _mask, _pad, build_groups, train_run
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("train_script", os.path.join(ROOT, "scripts", "train.py"))
train_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_script)


def _setup(tmp_path, seed=1):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    rs = run_rollouts(tiny_model(tok), tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=seed)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    return tok, env, qs, rs


def _ratios(tr, groups):
    out = []
    for g in groups:
        leaf, ref = _pad(tr._logps(g, grad=False)).float(), _pad(tr._ref(g))
        mask = _pad(_mask(g, tr.max_len)).bool()
        out.append(torch.exp((leaf - ref).clamp(min=-20.0, max=20.0))[mask])
    return torch.cat(out)


def test_update_reports_the_p95_and_the_largest_importance_ratio(tmp_path):
    tok, env, qs, rs = _setup(tmp_path)
    groups = build_groups(rs, m=4, seed=0)[:2]
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    tr = Trainer(model, tok, "oapl", lr=5e-2, micro=2, loss_kwargs={"length_norm": True})
    tr.update(groups)
    assert tr.last_metrics["ratio_p95"] == 1.0 and tr.last_metrics["ratio_max"] == 1.0   # a new adapter changes nothing yet
    tr.update(groups)
    want = _ratios(tr, groups)        # what the policy looks like now, measured before the next update moves it
    tr.update(groups)
    m = tr.last_metrics
    assert abs(m["ratio_max"] - float(want.max())) < 1e-5
    assert abs(m["ratio_p95"] - float(torch.quantile(want, 0.95))) < 1e-5
    assert m["ratio_max"] >= m["ratio_p95"] > 0 and m["ratio_max"] != 1.0
    assert m["ratio_n"] == want.numel()


def test_ratio_logging_does_not_change_the_update(tmp_path):
    tok, env, qs, rs = _setup(tmp_path)
    groups = build_groups(rs, m=4, seed=0)[:2]

    def run(collect):
        torch.manual_seed(0)
        model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
        tr = Trainer(model, tok, "oapl", lr=5e-2, micro=2, loss_kwargs={"length_norm": True})
        tr.collect_ratios = collect
        losses = [tr.update(groups) for _ in range(3)]
        return losses, [p.detach().clone() for p in tr.params], tr.last_metrics

    (la, pa, ma), (lb, pb, mb) = run(True), run(False)
    assert la == lb and all(torch.equal(x, y) for x, y in zip(pa, pb))
    assert "ratio_max" in ma and "ratio_max" not in mb
    assert {k: v for k, v in ma.items() if not k.startswith("ratio_")} == mb


def test_training_log_names_the_groups_of_every_update_and_counts_distinct_ones(tmp_path):
    tok, env, qs, rs = _setup(tmp_path)
    groups = build_groups(rs, m=4, seed=0)
    assert len(groups) >= 2
    new_groups = build_groups([dict(r) for r in rs], m=4, seed=3)
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    path, lines = tmp_path / "train_metrics.jsonl", []
    train_run(model, tok, env, groups, qs, arm="oapl", lr=1e-2, updates=4, groups_per_update=1, ckpt_every=4,
              seed=0, micro=2, eval_batch=4, loss_kwargs={"length_norm": True}, metrics_path=path, max_new_tokens=8,
              log=lines.append, refresh_at=(2,), refresh_fn=lambda u, mdl: new_groups)
    rows = [json.loads(x) for x in open(path)]
    by_qid = {g[0]["qid"]: sorted(r["_idx"] for r in g) for g in groups}
    for row in rows[:2]:
        assert len(row["group_qids"]) == 1 and row["generation"] == 0
        assert [sorted(a) for a in row["group_attempts"]] == [by_qid[row["group_qids"][0]]]
    assert [r["generation"] for r in rows] == [0, 0, 1, 1]
    seen, counts = set(), []
    for r in rows:
        seen |= {(r["generation"], q) for q in r["group_qids"]}
        counts.append(len(seen))
    assert [r["n_distinct_groups"] for r in rows] == counts and counts[-1] >= 3
    assert [r["n_groups_available"] for r in rows] == [len(groups)] * 2 + [len(new_groups)] * 2
    first = [x for x in lines if "first batch" in x]
    assert len(first) == 1 and rows[0]["group_qids"][0] in first[0] and str(rows[0]["group_attempts"][0][0]) in first[0]


def test_resolved_config_records_arguments_code_and_library_versions(tmp_path):
    fake = tmp_path / "venv" / "bin"
    fake.mkdir(parents=True)
    (fake / "python").write_text("#!/bin/sh\necho 0.35.0\n")
    os.chmod(fake / "python", os.stat(fake / "python").st_mode | stat.S_IEXEC)
    out = tmp_path / "run"
    cfg = train_script.write_resolved_config(str(out), {"arm": "oapl", "lr": 1e-4, "vllm_bin": str(fake / "vllm")},
                                             {"beta2": 0.5, "length_norm": True})
    assert cfg == json.load(open(out / "config_resolved.json"))
    assert cfg["args"] == {"arm": "oapl", "lr": 1e-4, "vllm_bin": str(fake / "vllm")}
    assert cfg["loss_kwargs"] == {"beta2": 0.5, "length_norm": True}
    assert re.fullmatch(r"[0-9a-f]{40}|unknown", cfg["git_sha"])
    import peft, transformers
    assert cfg["versions"] == {"python": sys.version.split()[0], "torch": torch.__version__,
                               "transformers": transformers.__version__, "peft": peft.__version__, "vllm": "0.35.0"}
    assert cfg["gpu"] is None or isinstance(cfg["gpu"], str)
    assert cfg["argv"] == sys.argv and "written_utc" in cfg
    missing = train_script.write_resolved_config(str(tmp_path / "run2"), {"vllm_bin": str(tmp_path / "nope" / "vllm")}, {})
    assert missing["versions"]["vllm"] is None


def test_the_training_script_writes_the_config_before_it_trains():
    text = open(os.path.join(ROOT, "scripts", "train.py")).read()
    assert 0 < text.index("write_resolved_config(a.out") < text.index("train_run(model")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


SERVER = """
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
json.dump({k: os.environ.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF", "KEEP_ME")}, open(sys.argv[2], "w"))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def _server_env(tmp_path, env):
    port = _free_port()
    seen = tmp_path / f"env_{port}.json"
    with ServerProcess([sys.executable, "-c", SERVER, str(port), str(seen)], f"http://127.0.0.1:{port}",
                       log_path=tmp_path / "server.log", env=env, start_timeout=30, poll=0.1):
        return json.load(open(seen))


def test_the_served_process_never_gets_the_trainers_allocator_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("KEEP_ME", "inherited")
    assert _server_env(tmp_path, None) == {"PYTORCH_CUDA_ALLOC_CONF": None, "KEEP_ME": "inherited"}
    given = {**os.environ, "KEEP_ME": "given"}
    assert _server_env(tmp_path, given) == {"PYTORCH_CUDA_ALLOC_CONF": None, "KEEP_ME": "given"}
    assert given["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"         # the caller's own dict is untouched
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"    # and so is the trainer's
