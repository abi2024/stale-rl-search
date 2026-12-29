"""A recorded run leaves raw files that the tables can be rebuilt from, and that the trainer can read."""
import asyncio
import hashlib
import json
import os
import subprocess
import sys

import pytest

from sars.env import SearchEnv, load_questions
from sars.trainer import build_groups, load_rollouts
from sars.vllm_client import VLLMEngine, run_and_record
from tests.scripted import policy_ids
from tests.stub_vllm import StubVLLM, reply
from tests.tiny import tiny_data, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITALY = "Question: Which river is in the capital of Italy?"


def _script(tok, fail_on=""):
    def script(body, n):
        if fail_on and fail_on in tok.decode(body["prompt"]):
            return reply([], status=400)
        return reply(policy_ids(tok, body["prompt"])[: body["max_tokens"]])
    return script


def _record(tmp_path, out, fail_on="", **kw):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "test.jsonl")

    async def go(url):
        engine = VLLMEngine(url, "policy-v1", cache_salt="run-1")
        try:
            return await run_and_record(engine, tok, env, qs, out, config={"split": "test"}, greedy=True,
                                        concurrency=2, **kw)
        finally:
            await engine.aclose()

    with StubVLLM(_script(tok, fail_on)) as stub:
        return asyncio.run(go(stub.url))


def _rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_recorded_run_writes_episodes_metric_snapshots_and_a_matching_manifest(tmp_path):
    out = tmp_path / "run"
    rollouts, errors, manifest = _record(tmp_path, out)
    rows = _rows(out / "episodes.jsonl")
    assert sorted(r["qid"] for r in rows) == ["q1", "q2", "q3", "q4"] and errors == []
    assert sorted(rows, key=lambda r: r["qid"]) == sorted(rollouts, key=lambda r: r["qid"])
    assert manifest == json.load(open(out / "manifest.json"))
    turns = [t for r in rows for t in r["turns"]]
    assert manifest["counts"] == {
        "episodes": 4, "errors": 0, "model_turns": 10,     # q1 three turns, q2 five, q3 one, q4 one
        "prompt_tokens": sum(t["prompt_tokens"] for t in turns), "cached_tokens": 40,   # the stub reports 4 a turn
        "completion_tokens": sum(t["completion_tokens"] for t in turns)}
    assert (manifest["summary"]["em"], manifest["summary"]["n"]) == (50.0, 4)
    assert "vllm:prefix_cache_queries_total 0.0" in open(out / "metrics_before.prom").read()
    assert "vllm:prefix_cache_queries_total 1000.0" in open(out / "metrics_after.prom").read()   # ten requests
    assert manifest["server"]["version"] == {"version": "0.35.0"}
    assert manifest["config"]["split"] == "test" and manifest["config"]["cache_salt"] == "run-1"
    assert manifest["config"]["greedy"] is True and manifest["config"]["concurrency"] == 2
    for name in ("episodes.jsonl", "errors.jsonl", "metrics_before.prom", "metrics_after.prom"):
        data = open(out / name, "rb").read()
        assert manifest["files"][name] == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert manifest["wall_s"] > 0 and manifest["started_utc"] < manifest["ended_utc"]


def test_failed_episodes_are_written_to_errors_and_left_out_of_the_summary(tmp_path):
    out = tmp_path / "run"
    rollouts, errors, manifest = _record(tmp_path, out, fail_on=ITALY)
    assert [(e["qid"], e["sample"]) for e in _rows(out / "errors.jsonl")] == [("q2", 0)]
    assert "HTTP 400" in errors[0]["error"]
    assert (manifest["counts"]["episodes"], manifest["counts"]["errors"], manifest["summary"]["n"]) == (3, 1, 3)
    assert sorted(r["qid"] for r in _rows(out / "episodes.jsonl")) == ["q1", "q3", "q4"]


def test_a_recorded_run_is_never_overwritten(tmp_path):
    out = tmp_path / "run"
    _record(tmp_path, out)
    before = open(out / "episodes.jsonl", "rb").read()
    with pytest.raises(FileExistsError):
        _record(tmp_path, out)
    assert open(out / "episodes.jsonl", "rb").read() == before


def test_recorded_episodes_load_as_training_rollouts(tmp_path):
    out = tmp_path / "run"
    _record(tmp_path, out, n_per_q=2)
    groups = build_groups(load_rollouts(out / "episodes.jsonl"), m=2, seed=0, mode="all_positive")
    assert [sorted({r["qid"] for r in g}) for g in groups] == [["q1"], ["q3"]]
    assert all(len(g) == 2 and all(r["reward"] == 1.0 and r["spans"] for r in g) for g in groups)


def _cli(tmp_path, url, out):
    tok_dir = tmp_path / "tok"
    tiny_tokenizer().save_pretrained(tok_dir)
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "vllm_rollouts.py"), "--base_url", url,
           "--served_model", "policy-v1", "--tokenizer", str(tok_dir), "--data", str(tmp_path), "--split", "test",
           "--greedy", "--concurrency", "2", "--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=240)


def test_cli_scores_a_split_prints_the_summary_and_exits_zero(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    with StubVLLM(_script(tok)) as stub:
        p = _cli(tmp_path, stub.url, tmp_path / "run")
    assert p.returncode == 0, p.stderr[-2000:]
    printed = json.loads(p.stdout.strip().splitlines()[-1])
    assert (printed["em"], printed["n"], printed["errors"]) == (50.0, 4, 0)
    manifest = json.load(open(tmp_path / "run" / "manifest.json"))
    assert manifest["config"]["served_model"] == "policy-v1" and "--greedy" in manifest["config"]["argv"]


def test_cli_exits_nonzero_when_any_episode_failed(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    with StubVLLM(_script(tok, fail_on=ITALY)) as stub:
        p = _cli(tmp_path, stub.url, tmp_path / "run")
    assert p.returncode == 3
    assert json.loads(p.stdout.strip().splitlines()[-1])["errors"] == 1
