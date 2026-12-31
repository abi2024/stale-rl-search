"""Greedy scoring of checkpoints through vLLM on the in-domain and zero-shot test sets."""
import hashlib
import importlib.util
import json
import os

import pytest

from tests.scripted import policy_ids
from tests.stub_vllm import StubVLLM, reply
from tests.tiny import tiny_data, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("eval_vllm", os.path.join(ROOT, "scripts", "eval_vllm.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
ITALY = "Question: Which river is in the capital of Italy?"
RUN_FILES = ["episodes.jsonl", "errors.jsonl", "manifest.json", "metrics_after.prom", "metrics_before.prom"]


class Server:
    """A stand-in server that only answers for adapters it has been asked to load. An adapter whose file
    starts with b"bad" never writes a tag, so it scores zero; any other follows the scripted policy."""

    def __init__(self, tok, preloaded=(), fail_on=""):
        self.tok, self.fail_on = tok, fail_on
        self.loaded = {name: b"good" for name in preloaded}
        self.events, self.most_loaded = [], len(self.loaded)
        self.stub = StubVLLM(self.script, post_routes={"/v1/load_lora_adapter": self.load,
                                                        "/v1/unload_lora_adapter": self.unload})

    def load(self, body):
        with open(os.path.join(body["lora_path"], "adapter_model.safetensors"), "rb") as f:
            self.loaded[body["lora_name"]] = f.read()
        self.events.append(("load", body["lora_name"]))
        self.most_loaded = max(self.most_loaded, len(self.loaded))
        return 200, "Success"

    def unload(self, body):
        self.events.append(("unload", body["lora_name"]))
        return (200, "Success") if self.loaded.pop(body["lora_name"], None) is not None else (404, {"error": "none"})

    def script(self, body, n):
        weights = self.loaded.get(body["model"])
        if weights is None:
            return reply([], status=404)
        if self.fail_on and self.fail_on in self.tok.decode(body["prompt"]):
            return reply([], status=400)
        if weights.startswith(b"bad"):
            return reply(self.tok("no tags at all", add_special_tokens=False)["input_ids"])
        return reply(policy_ids(self.tok, body["prompt"])[: body["max_tokens"]])

    def __enter__(self):
        self.stub.__enter__()
        return self

    def __exit__(self, *exc):
        return self.stub.__exit__(*exc)


def _setup(tmp_path):
    tiny_data(tmp_path / "hotpot")
    tiny_data(tmp_path / "wiki")
    tok = tiny_tokenizer()
    tok.save_pretrained(tmp_path / "tok")
    for name, data in (("good", b"good weights"), ("bad", b"bad weights")):
        os.makedirs(tmp_path / name)
        (tmp_path / name / "adapter_model.safetensors").write_bytes(data)
    return tok, ["--tokenizer", str(tmp_path / "tok"), "--datasets", f"hotpot={tmp_path / 'hotpot'}",
                 f"2wiki={tmp_path / 'wiki'}", "--concurrency", "4"]


def _rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_each_checkpoint_is_loaded_scored_greedily_on_both_sets_and_unloaded(tmp_path):
    tok, common = _setup(tmp_path)
    out = tmp_path / "eval"
    with Server(tok) as srv:
        code = ev.main(["--base_url", srv.stub.url, *common, "--checkpoints", f"u120={tmp_path / 'good'}",
                        f"u240={tmp_path / 'bad'}", "--out_dir", str(out)])
        sent = list(srv.stub.requests)
    assert code == 0 and srv.loaded == {} and srv.most_loaded == 1            # one adapter at a time, none left
    good = "eval-u120-" + hashlib.sha256(b"good weights").hexdigest()[:12]
    bad = "eval-u240-" + hashlib.sha256(b"bad weights").hexdigest()[:12]
    assert srv.events == [("load", good), ("unload", good), ("load", bad), ("unload", bad)]
    assert {b["temperature"] for b in sent} == {0.0} and {b["model"] for b in sent} == {good, bad}
    rows = _rows(out / "eval_rows.jsonl")
    assert [(r["checkpoint"], r["dataset"]) for r in rows] == [("u120", "hotpot"), ("u120", "2wiki"),
                                                               ("u240", "hotpot"), ("u240", "2wiki")]
    assert [r["em"] for r in rows] == [50.0, 50.0, 0.0, 0.0] and all(r["n"] == 4 and r["errors"] == 0 for r in rows)
    assert rows[0]["adapter_sha256"] == hashlib.sha256(b"good weights").hexdigest() and rows[0]["served_model"] == good
    for r in rows:
        run = out / r["checkpoint"] / r["dataset"]
        assert sorted(os.listdir(run)) == RUN_FILES and r["run_dir"] == os.path.join(r["checkpoint"], r["dataset"])
        eps = _rows(run / "episodes.jsonl")
        assert len(eps) == 4 and 100 * sum(e["reward"] for e in eps) / 4 == r["em"]
        assert json.load(open(run / "manifest.json"))["config"]["greedy"] is True
    summary = json.load(open(out / "eval_summary.json"))
    assert summary["complete"] is True and summary["total_errors"] == 0
    assert summary["em"] == {"u120": {"hotpot": 50.0, "2wiki": 50.0}, "u240": {"hotpot": 0.0, "2wiki": 0.0}}
    manifest = json.load(open(out / "manifest.json"))
    for name in ("eval_rows.jsonl", "eval_summary.json"):
        data = open(out / name, "rb").read()
        assert manifest["files"][name] == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert sorted(manifest["runs"]) == sorted(os.path.join(c, d) for c in ("u120", "u240") for d in ("hotpot", "2wiki"))


def test_finished_outputs_are_never_overwritten(tmp_path):
    tok, common = _setup(tmp_path)
    out = tmp_path / "eval"
    args = [*common, "--checkpoints", f"u120={tmp_path / 'good'}", "--out_dir", str(out)]
    with Server(tok) as srv:
        assert ev.main(["--base_url", srv.stub.url, *args]) == 0
        before = {n: open(out / n, "rb").read() for n in ("eval_rows.jsonl", "eval_summary.json", "manifest.json")}
        n_requests, events = len(srv.stub.requests), list(srv.events)
        with pytest.raises(FileExistsError):
            ev.main(["--base_url", srv.stub.url, *args])
        assert len(srv.stub.requests) == n_requests and srv.events == events  # refused before touching the server
    assert before == {n: open(out / n, "rb").read() for n in before}


def test_an_adapter_the_server_already_serves_is_scored_without_loading(tmp_path):
    tok, common = _setup(tmp_path)
    out = tmp_path / "eval"
    with Server(tok, preloaded=["policy-v1"]) as srv:
        code = ev.main(["--base_url", srv.stub.url, *common, "--served_model", "policy-v1", "--n", "2",
                        "--workers", "2", "--out_dir", str(out)])
    rows = _rows(out / "eval_rows.jsonl")
    assert code == 0 and srv.events == [] and [r["dataset"] for r in rows] == ["hotpot", "2wiki"]
    assert all(r["checkpoint"] == "policy-v1" and r["n"] == 2 and r["adapter_sha256"] is None for r in rows)
    assert json.load(open(out / "policy-v1" / "hotpot" / "manifest.json"))["client"]["workers"] == 2


def test_failed_attempts_are_counted_and_fail_the_command(tmp_path):
    tok, common = _setup(tmp_path)
    out = tmp_path / "eval"
    with Server(tok, fail_on=ITALY) as srv:
        code = ev.main(["--base_url", srv.stub.url, *common, "--checkpoints", f"u120={tmp_path / 'good'}",
                        "--out_dir", str(out)])
    rows = _rows(out / "eval_rows.jsonl")
    assert code == 3 and [r["errors"] for r in rows] == [1, 1] and [r["n"] for r in rows] == [3, 3]
    assert json.load(open(out / "eval_summary.json"))["total_errors"] == 2 and srv.loaded == {}


def test_a_stopped_evaluation_keeps_what_it_finished_and_unloads_the_adapter(tmp_path, monkeypatch):
    tok, common = _setup(tmp_path)
    out = tmp_path / "eval"
    real, calls = ev._score, []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt("stopped")
        return real(*a, **kw)

    monkeypatch.setattr(ev, "_score", flaky)
    with Server(tok) as srv:
        with pytest.raises(KeyboardInterrupt):
            ev.main(["--base_url", srv.stub.url, *common, "--checkpoints", f"u120={tmp_path / 'good'}",
                     "--out_dir", str(out)])
        assert srv.loaded == {}
    assert [(r["checkpoint"], r["dataset"]) for r in _rows(out / "eval_rows.jsonl")] == [("u120", "hotpot")]
    assert json.load(open(out / "eval_summary.json"))["complete"] is False


def test_checkpoints_need_distinct_labels_and_one_source(tmp_path):
    tok, common = _setup(tmp_path)
    with pytest.raises(SystemExit):
        ev.main([*common, "--out_dir", str(tmp_path / "a")])                                  # nothing to score
    with pytest.raises(SystemExit):
        ev.main([*common, "--checkpoints", f"a={tmp_path / 'good'}", f"a={tmp_path / 'bad'}", "--out_dir", str(tmp_path / "b")])
    with pytest.raises(SystemExit):
        ev.main([*common, "--checkpoints", f"a={tmp_path / 'good'}", "--served_model", "x", "--out_dir", str(tmp_path / "c")])
