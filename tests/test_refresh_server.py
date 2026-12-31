"""The real generator: start a server for the new adapter, write the attempts through the client, stop the server."""
import json
import os
import socket
import sys
import time
import urllib.request

import pytest

from sars.env import SearchEnv, load_questions
from sars.refresh import vllm_generate
from sars.trainer import build_groups
from tests.tiny import tiny_data, tiny_tokenizer
from tests.worker_setup import tiny_setup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _up(url):
    try:
        return urllib.request.urlopen(url + "/health", timeout=2).status == 200
    except OSError:
        return False


def _generator(tmp_path, *extra, **kw):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    tok.save_pretrained(tmp_path / "tok")
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    seen = []

    def serve_argv(adapter_dir, name):
        seen.append((str(adapter_dir), name))
        return [sys.executable, "-m", "tests.stub_server_main", "--port", str(port),
                "--tokenizer", str(tmp_path / "tok"), *extra]

    gen = vllm_generate(qs, tok, env, serve_argv=serve_argv, base_url=url, cwd=ROOT, start_timeout=60,
                        config={"split": "train"}, n_per_q=2, temperature=1.0, concurrency=4, seed=0, **kw)
    return gen, url, seen


def test_generator_serves_the_named_adapter_records_the_attempts_and_stops_the_server(tmp_path):
    gen, url, seen = _generator(tmp_path)
    adapter_dir = tmp_path / "run" / "refresh_u2"
    adapter_dir.mkdir(parents=True)
    rollouts = gen(adapter_dir, "refresh_u2")
    assert seen == [(str(adapter_dir), "refresh_u2")]
    assert len(rollouts) == 8 and build_groups(rollouts, m=2, seed=0) is not None
    manifest = json.load(open(adapter_dir / "rollouts" / "manifest.json"))
    assert manifest["config"]["served_model"] == "refresh_u2" and manifest["counts"]["episodes"] == 8
    assert sum(1 for _ in open(adapter_dir / "rollouts" / "episodes.jsonl")) == 8
    assert "stub: serving" in (adapter_dir / "server.log").read_text()
    assert not _up(url)                                                # the server is gone, so the card is free


def test_generator_with_two_workers_returns_the_same_attempts_and_refuses_failures(tmp_path):
    import functools
    setup = functools.partial(tiny_setup, str(tmp_path))
    gen, url, _ = _generator(tmp_path, workers=2, worker_setup=setup)
    one, _, _ = _generator(tmp_path)
    a, b = tmp_path / "run" / "two", tmp_path / "run" / "one"
    a.mkdir(parents=True), b.mkdir(parents=True)
    key = lambda rs: [(r["qid"], r["sample"], r["ids"], [t["request_seed"] for t in r["turns"]]) for r in rs]
    assert key(gen(a, "two", update=3)) == key(one(b, "one", update=3))
    assert json.load(open(a / "rollouts" / "manifest.json"))["client"]["workers"] == 2
    bad, _, _ = _generator(tmp_path, "--fail_on", "Question: Which river is in the capital of Italy?", workers=2, worker_setup=setup)
    c = tmp_path / "run" / "bad"
    c.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="2 of 8 attempts failed"):
        bad(c, "bad")
    assert not _up(url)


def test_generator_reports_why_the_server_never_came_up(tmp_path):
    gen, url, _ = _generator(tmp_path, "--die")
    adapter_dir = tmp_path / "run" / "refresh_u2"
    adapter_dir.mkdir(parents=True)
    t0 = time.time()
    with pytest.raises(RuntimeError, match="no GPU memory left"):
        gen(adapter_dir, "refresh_u2")
    assert time.time() - t0 < 30                                       # noticed at once, not at the start timeout


def test_generator_refuses_a_refresh_with_failed_attempts_and_still_stops_the_server(tmp_path):
    gen, url, _ = _generator(tmp_path, "--fail_on", "Question: Which river is in the capital of Italy?")
    adapter_dir = tmp_path / "run" / "refresh_u2"
    adapter_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="2 of 8 attempts failed"):
        gen(adapter_dir, "refresh_u2")
    assert not _up(url)
    assert sum(1 for _ in open(adapter_dir / "rollouts" / "errors.jsonl")) == 2   # the failures stay on record


def test_serve_command_names_the_adapter_and_carries_the_measured_settings(tmp_path):
    from sars.refresh import vllm_serve_argv
    argv = vllm_serve_argv("/root/vllm-env/bin/vllm", "Qwen/Qwen3-4B-Instruct-2507", port=8000, gpu_frac=0.9,
                           max_model_len=4096, lora_rank=16)(tmp_path / "refresh_u120", "refresh_u120")
    assert argv[:3] == ["/root/vllm-env/bin/vllm", "serve", "Qwen/Qwen3-4B-Instruct-2507"]
    pairs = dict(zip(argv[3:], argv[4:]))
    assert pairs["--lora-modules"] == f"refresh_u120={tmp_path / 'refresh_u120'}"
    assert pairs["--port"] == "8000" and pairs["--gpu-memory-utilization"] == "0.9"
    assert pairs["--max-model-len"] == "4096" and pairs["--max-lora-rank"] == "16" and pairs["--dtype"] == "bfloat16"
    assert {"--enable-lora", "--enable-prompt-tokens-details"} <= set(argv) and pairs["--generation-config"] == "vllm"


def test_refresh_seed_differs_between_updates_and_between_arm_seeds():
    from sars.refresh import refresh_seed
    from sars.vllm_client import request_seed
    assert refresh_seed(0, 30) != refresh_seed(0, 60) and refresh_seed(0, 30) != refresh_seed(1, 30)
    assert refresh_seed(0, 30) == refresh_seed(0, 30) and 0 <= refresh_seed(0, 30) < 2 ** 31
    first = {request_seed(refresh_seed(0, 30), q, k, t) for q in ("q1", "q2") for k in range(16) for t in range(5)}
    second = {request_seed(refresh_seed(0, 60), q, k, t) for q in ("q1", "q2") for k in range(16) for t in range(5)}
    assert len(first) == len(second) == 160 and not first & second


def test_two_refreshes_of_one_run_send_different_request_seeds(tmp_path):
    gen, url, _ = _generator(tmp_path)
    seeds = {}
    for update in (30, 60):
        adapter_dir = tmp_path / "run" / f"refresh_u{update}"
        adapter_dir.mkdir(parents=True)
        rollouts = gen(adapter_dir, f"refresh_u{update}", update=update)
        seeds[update] = {t["request_seed"] for r in rollouts for t in r["turns"]}
        manifest = json.load(open(adapter_dir / "rollouts" / "manifest.json"))
        assert manifest["config"]["refresh_update"] == update and manifest["config"]["arm_seed"] == 0
    assert seeds[30] and seeds[60] and not seeds[30] & seeds[60]
