"""Rollouts split over several client processes give the same attempts, seeds and files as one process."""
import asyncio
import functools
import hashlib
import json
import os
import subprocess
import sys

import pytest

from sars.env import SearchEnv, load_questions
from sars.vllm_client import VLLMEngine, run_and_record, split_concurrency, split_tasks
from tests.scripted import policy_ids
from tests.stub_vllm import StubVLLM, reply
from tests.tiny import tiny_data, tiny_tokenizer
from tests.worker_setup import broken_setup, tiny_setup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITALY = "Question: Which river is in the capital of Italy?"
FILES = ("episodes.jsonl", "errors.jsonl", "metrics_before.prom", "metrics_after.prom", "manifest.json")
CLOCK = {"t_start", "t_end", "e2e_ms", "t_sched"}
TURN_CLOCK = {"t_send", "ttft_ms", "latency_ms", "bm25_ms"}


def _script(tok, fail_on=""):
    def script(body, n):
        if fail_on and fail_on in tok.decode(body["prompt"]):
            return reply([], status=400)
        return reply(policy_ids(tok, body["prompt"])[: body["max_tokens"]])
    return script


def _record(tmp_path, out, workers, fail_on="", setup=tiny_setup, **kw):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "test.jsonl")
    kw = {"n_per_q": 3, "temperature": 1.0, "concurrency": 8, "seed": 7, **kw}

    async def go(url):
        engine = VLLMEngine(url, "policy-v1", cache_salt="run-1")
        try:
            return await run_and_record(engine, tok, env, qs, out, config={"split": "test"}, workers=workers,
                                        worker_setup=functools.partial(setup, str(tmp_path)), **kw)
        finally:
            await engine.aclose()

    with StubVLLM(_script(tok, fail_on)) as stub:
        result = asyncio.run(go(stub.url))
        return result, list(stub.requests)


def _rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def _no_clock(r):
    r = {k: v for k, v in r.items() if k not in CLOCK}
    if "turns" in r:
        r["turns"] = [{k: v for k, v in t.items() if k not in TURN_CLOCK} for t in r["turns"]]
    return r


def test_concurrency_is_split_so_the_total_stays_the_same():
    assert split_concurrency(256, 8) == [32] * 8
    assert split_concurrency(10, 4) == [3, 3, 2, 2]
    assert split_concurrency(32, 1) == [32]
    with pytest.raises(ValueError):
        split_concurrency(3, 4)


def test_every_attempt_goes_to_exactly_one_worker():
    tasks = [(q, k) for q in range(5) for k in range(3)]
    parts = split_tasks(tasks, 4)
    assert sorted(t for p in parts for t in p) == tasks and len(parts) == 4
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1


def test_one_and_four_workers_send_the_same_seed_for_the_same_question_attempt_and_turn(tmp_path):
    (r1, _, _), sent1 = _record(tmp_path / "a", tmp_path / "a" / "run", workers=1)
    (r4, _, _), sent4 = _record(tmp_path / "b", tmp_path / "b" / "run", workers=4)
    seeds = lambda rs: {(r["qid"], r["sample"], t["turn"]): t["request_seed"] for r in rs for t in r["turns"]}
    assert seeds(r1) == seeds(r4) and len(seeds(r1)) == 30        # 3 attempts x (3 + 5 + 1 + 1) turns
    assert len(set(seeds(r1).values())) == 30                      # and no two requests share a seed
    wire = lambda sent: sorted((tuple(b["prompt"]), b["seed"]) for b in sent)
    assert wire(sent1) == wire(sent4)                              # the server saw the same requests


def test_four_workers_write_the_same_five_files_as_one_worker(tmp_path):
    (r1, e1, m1), _ = _record(tmp_path / "a", tmp_path / "a" / "run", workers=1)
    (r4, e4, m4), _ = _record(tmp_path / "b", tmp_path / "b" / "run", workers=4)
    out1, out4 = tmp_path / "a" / "run", tmp_path / "b" / "run"
    assert sorted(os.listdir(out4)) == sorted(FILES) == sorted(os.listdir(out1))
    rows1, rows4 = _rows(out1 / "episodes.jsonl"), _rows(out4 / "episodes.jsonl")
    key = lambda r: (["q1", "q2", "q3", "q4"].index(r["qid"]), r["sample"])
    assert [key(r) for r in rows4] == sorted(key(r) for r in rows4)          # merged in question, attempt order
    assert [_no_clock(r) for r in rows4] == [_no_clock(r) for r in sorted(rows1, key=key)]
    assert [_no_clock(r) for r in r4] == [_no_clock(r) for r in r1] and e1 == e4 == []
    assert m4["counts"] == m1["counts"] and m4["summary"] == m1["summary"]
    assert m4 == json.load(open(out4 / "manifest.json"))
    for name in FILES[:4]:
        data = open(out4 / name, "rb").read()
        assert m4["files"][name] == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert "vllm:prefix_cache_queries_total 0.0" in open(out4 / "metrics_before.prom").read()
    assert "vllm:prefix_cache_queries_total 3000.0" in open(out4 / "metrics_after.prom").read()   # thirty requests
    assert m4["client"]["workers"] == 4 and m4["client"]["concurrency_per_worker"] == [2, 2, 2, 2]
    assert len(m4["client"]["cpu_s"]) == 4 and all(c >= 0 for c in m4["client"]["cpu_s"])
    assert m1["client"]["workers"] == 1 and m1["client"]["concurrency_per_worker"] == [8]
    assert m4["config"]["workers"] == 4 and m4["config"]["concurrency"] == 8 and m4["wall_s"] > 0


def test_a_failed_attempt_in_any_worker_reaches_errors_jsonl(tmp_path):
    (rollouts, errors, manifest), _ = _record(tmp_path, tmp_path / "run", workers=4, fail_on=ITALY)
    assert [(e["qid"], e["sample"]) for e in _rows(tmp_path / "run" / "errors.jsonl")] == [("q2", 0), ("q2", 1), ("q2", 2)]
    assert all("HTTP 400" in e["error"] for e in errors)
    assert (manifest["counts"]["episodes"], manifest["counts"]["errors"], manifest["summary"]["n"]) == (9, 3, 9)


def test_a_worker_that_cannot_start_stops_the_run_and_says_why(tmp_path):
    with pytest.raises(RuntimeError, match="no index here"):
        _record(tmp_path, tmp_path / "run", workers=2, setup=broken_setup)
    assert not os.path.exists(tmp_path / "run" / "manifest.json")


def test_several_workers_need_a_way_to_build_their_own_tokenizer_and_index(tmp_path):
    tiny_data(tmp_path)

    async def go():
        engine = VLLMEngine("http://127.0.0.1:9", "policy-v1")
        try:
            await run_and_record(engine, tiny_tokenizer(), SearchEnv(tmp_path / "corpus.jsonl"),
                                 load_questions(tmp_path / "test.jsonl"), tmp_path / "run", config={}, workers=2)
        finally:
            await engine.aclose()

    with pytest.raises(ValueError, match="worker_setup"):
        asyncio.run(go())


def test_the_rollout_script_takes_workers(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    tok.save_pretrained(tmp_path / "tok")
    with StubVLLM(_script(tok)) as stub:
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "vllm_rollouts.py"), "--base_url", stub.url,
               "--served_model", "policy-v1", "--tokenizer", str(tmp_path / "tok"), "--data", str(tmp_path),
               "--split", "test", "--n_per_q", "2", "--concurrency", "4", "--workers", "2", "--out", str(tmp_path / "run")]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    manifest = json.load(open(tmp_path / "run" / "manifest.json"))
    assert manifest["client"]["workers"] == 2 and manifest["counts"]["episodes"] == 8
    assert json.loads(p.stdout.strip().splitlines()[-1])["n"] == 8
