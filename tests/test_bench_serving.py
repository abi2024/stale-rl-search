"""The serving benchmark: throughput sweep, the paired cache-on/cache-off comparison for H2, open-loop load."""
import hashlib
import importlib.util
import json
import os

import pytest

from tests.scripted import policy_ids
from tests.stub_vllm import StubVLLM, reply
from tests.tiny import tiny_data, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("bench_serving", os.path.join(ROOT, "scripts", "bench_serving.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
ITALY = "Question: Which river is in the capital of Italy?"


def _rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def _stub(tok, first_delay=0.0, cached=4, fail_on=""):
    def script(body, n):
        if fail_on and fail_on in tok.decode(body["prompt"]):
            return reply([], status=400)
        return reply(policy_ids(tok, body["prompt"])[: body["max_tokens"]], first_delay=first_delay,
                     cached_tokens=cached)
    return StubVLLM(script)


def _common(tmp_path, url):
    tiny_data(tmp_path)
    tiny_tokenizer().save_pretrained(tmp_path / "tok")
    return ["--base_url", url, "--served_model", "policy-v1", "--tokenizer", str(tmp_path / "tok"),
            "--data", str(tmp_path), "--split", "train"]


def _manifest_matches(out_dir, names):
    manifest = json.load(open(os.path.join(out_dir, "manifest.json")))
    for name in names:
        data = open(os.path.join(out_dir, name), "rb").read()
        assert manifest["files"][name] == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return manifest


def test_poisson_arrivals_are_fixed_by_the_seed_and_scale_with_the_rate():
    a = bench.poisson_arrivals(1000, 10.0, seed=0)
    assert a == bench.poisson_arrivals(1000, 10.0, seed=0) and a != bench.poisson_arrivals(1000, 10.0, seed=1)
    assert len(a) == 1000 and all(y > x for x, y in zip(a, a[1:])) and a[0] > 0
    assert 0.09 < a[-1] / 1000 < 0.11                                     # mean gap is 1 / rate
    half = bench.poisson_arrivals(1000, 5.0, seed=0)
    assert all(abs(h - 2 * x) < 1e-9 for h, x in zip(half, a))            # same draws, stretched
    gaps = sorted(y - x for x, y in zip([0.0] + a, a))
    assert gaps[0] < 0.01 and gaps[-1] > 0.3                              # exponential gaps, not a fixed step


def test_attempts_cycle_through_the_questions():
    assert bench.attempt_tasks(6, 4) == [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1)]


def test_sweep_records_rate_tokens_searches_and_client_cpu_for_each_concurrency(tmp_path):
    out = tmp_path / "sweep"
    with _stub(tiny_tokenizer()) as stub:
        code = bench.main(["sweep", *_common(tmp_path, stub.url), "--n_per_q", "2", "--concurrencies", "2,4",
                           "--workers", "1", "--tag", "t", "--out_dir", str(out)])
        salts = {b.get("cache_salt") for b in stub.requests}
    assert code == 0 and salts == {"t-c2", "t-c4"}                        # each level starts with its own cache
    rows = _rows(out / "sweep.jsonl")
    assert [r["concurrency"] for r in rows] == [2, 4]
    for r in rows:
        assert r["attempts"] == 8 and r["errors"] == 0 and r["workers"] == 1
        assert r["attempts_per_s"] > 0 and r["completion_tokens_per_s"] > 0
        assert r["searches_per_attempt"] == pytest.approx(1.5)            # q1 two searches, q2 four, q3 and q4 none
        assert r["client_cpu_cores"] >= 0 and r["busiest_worker_core_share"] >= 0
        assert os.path.exists(out / "runs" / f"c{r['concurrency']}" / "manifest.json")
    summary = json.load(open(out / "sweep_summary.json"))
    assert summary["peak_attempts_per_s"] == max(r["attempts_per_s"] for r in rows)
    assert set(summary["plateau_concurrencies"]) <= {2, 4} and summary["peak_concurrency"] in (2, 4)
    assert summary["total_errors"] == 0
    _manifest_matches(out, ["sweep.jsonl", "sweep_summary.json"])


def test_sweep_with_two_workers_reports_cpu_for_both_and_fails_on_errors(tmp_path):
    out = tmp_path / "sweep"
    with _stub(tiny_tokenizer(), fail_on=ITALY) as stub:
        code = bench.main(["sweep", *_common(tmp_path, stub.url), "--concurrencies", "4", "--workers", "2",
                           "--out_dir", str(out)])
    row = _rows(out / "sweep.jsonl")[0]
    assert code == 3 and row["errors"] == 1 and row["attempts"] == 3 and row["workers"] == 2
    assert len(json.load(open(out / "runs" / "c4" / "manifest.json"))["client"]["cpu_s"]) == 2


def test_a_sweep_stopped_early_keeps_the_levels_it_finished(tmp_path, monkeypatch):
    out = tmp_path / "sweep"
    real, calls = bench._one_pass, []

    def flaky(*args, **kw):
        calls.append(kw["concurrency"])
        if len(calls) == 3:
            raise KeyboardInterrupt("stopped by the deadline")
        return real(*args, **kw)

    monkeypatch.setattr(bench, "_one_pass", flaky)
    with _stub(tiny_tokenizer()) as stub:
        with pytest.raises(KeyboardInterrupt):
            bench.main(["sweep", *_common(tmp_path, stub.url), "--concurrencies", "4,2,3", "--out_dir", str(out)])
    assert [r["concurrency"] for r in _rows(out / "sweep.jsonl")] == [4, 2]
    summary = json.load(open(out / "sweep_summary.json"))
    assert summary["levels"] == [4, 2, 3] and summary["levels_done"] == [4, 2] and summary["complete"] is False
    assert summary["peak_concurrency"] in (4, 2)
    manifest = _manifest_matches(out, ["sweep.jsonl", "sweep_summary.json"])
    assert sorted(manifest["runs"]) == [os.path.join("runs", "c2"), os.path.join("runs", "c4")]


def test_a_finished_sweep_says_it_is_complete(tmp_path):
    out = tmp_path / "sweep"
    with _stub(tiny_tokenizer()) as stub:
        bench.main(["sweep", *_common(tmp_path, stub.url), "--concurrencies", "2", "--out_dir", str(out)])
    summary = json.load(open(out / "sweep_summary.json"))
    assert summary["complete"] is True and summary["levels_done"] == [2]


def test_training_refreshes_at_the_locked_concurrency_by_default():
    text = open(os.path.join(ROOT, "scripts", "train.py")).read()
    assert '"--refresh_concurrency", type=int, default=256' in text


def _h2_pass(tmp_path, out, which, first_delay, cached, extra=()):
    with _stub(tiny_tokenizer(), first_delay=first_delay, cached=cached) as stub:
        return bench.main(["h2", *_common(tmp_path, stub.url), "--pass", which, "--concurrency", "2",
                           "--out_dir", str(out), *extra])


def test_h2_runs_one_pass_per_server_and_compares_when_both_exist(tmp_path):
    out = tmp_path / "h2"
    assert _h2_pass(tmp_path, out, "off", first_delay=0.08, cached=0) == 0
    assert not os.path.exists(out / "h2_summary.json")                    # one pass is not a result
    assert _h2_pass(tmp_path, out, "on", first_delay=0.0, cached=4) == 0
    s = json.load(open(out / "h2_summary.json"))
    assert s["wall_s_cache_off"] > s["wall_s_cache_on"] > 0
    assert s["speedup_pct"] == pytest.approx(100 * (1 - s["wall_s_cache_on"] / s["wall_s_cache_off"]))
    assert s["speedup_pct"] >= 30 and s["bar_pct"] == 30 and s["h2"] == "pass"
    assert s["cached_tokens_cache_off"] == 0 and s["cached_tokens_cache_on"] > 0
    assert _rows(out / "h2_passes.jsonl")[0]["pass"] in ("on", "off") and len(_rows(out / "h2_passes.jsonl")) == 2
    _manifest_matches(out, ["h2_passes.jsonl", "h2_summary.json"])


def test_h2_fails_when_the_cache_saves_less_than_the_bar(tmp_path):
    a, b, out = tmp_path / "on", tmp_path / "off", tmp_path / "cmp"
    assert _h2_pass(tmp_path, a, "on", first_delay=0.05, cached=4) == 0
    assert _h2_pass(tmp_path, b, "off", first_delay=0.05, cached=0) == 0
    code = bench.main(["h2", "--cache_on_dir", str(a / "cache_on"), "--cache_off_dir", str(b / "cache_off"),
                       "--out_dir", str(out)])
    s = json.load(open(out / "h2_summary.json"))
    assert code == 4 and s["h2"] == "fail" and s["speedup_pct"] < 30


def test_h2_refuses_pairs_that_are_not_the_same_work_or_not_really_cache_off(tmp_path):
    a, b, c = tmp_path / "on", tmp_path / "off", tmp_path / "off2"
    _h2_pass(tmp_path, a, "on", 0.0, 4)
    _h2_pass(tmp_path, b, "off", 0.0, 0, extra=("--n_per_q", "2"))
    with pytest.raises(ValueError, match="n_per_q"):
        bench.main(["h2", "--cache_on_dir", str(a / "cache_on"), "--cache_off_dir", str(b / "cache_off"),
                    "--out_dir", str(tmp_path / "x")])
    _h2_pass(tmp_path, c, "off", 0.0, 4)                                   # "off" server that still reports hits
    with pytest.raises(ValueError, match="cached tokens"):
        bench.main(["h2", "--cache_on_dir", str(a / "cache_on"), "--cache_off_dir", str(c / "cache_off"),
                    "--out_dir", str(tmp_path / "y")])


def test_open_loop_starts_every_attempt_on_schedule_and_reports_delay_and_latency(tmp_path):
    out = tmp_path / "ol"
    with _stub(tiny_tokenizer(), first_delay=0.15) as stub:               # slow server: attempts pile up
        code = bench.main(["open_loop", *_common(tmp_path, stub.url), "--peak_rate", "80", "--n_attempts", "12",
                           "--workers", "1", "--tag", "t", "--out_dir", str(out)])
        salts = {b.get("cache_salt") for b in stub.requests}
    assert code == 0 and salts == {"t-r50", "t-r75", "t-r90"}            # no rate warms the cache for the next
    for label in ("r50", "r75", "r90"):
        assert json.load(open(out / "runs" / label / "manifest.json"))["config"]["cache_salt"] == f"t-{label}"
    rows = _rows(out / "open_loop_attempts.jsonl")
    assert len(rows) == 36 and {r["fraction"] for r in rows} == {0.5, 0.75, 0.9}
    for frac in (0.5, 0.75, 0.9):
        mine = [r for r in rows if r["fraction"] == frac]
        want = bench.poisson_arrivals(12, frac * 80, seed=0)
        assert [r["attempt"] for r in mine] == list(range(12))
        assert [r["t_arrival"] for r in mine] == pytest.approx(want)
        assert all(r["wait_ms"] < 100 for r in mine)                      # none waited for the 150 ms answers ahead
        assert all(r["ttft_ms"] >= 150 and r["e2e_ms"] >= r["ttft_ms"] for r in mine)
    s = json.load(open(out / "open_loop_summary.json"))
    assert [x["fraction"] for x in s["rates"]] == [0.5, 0.75, 0.9] and s["peak_rate"] == 80 and s["seed"] == 0
    for x in s["rates"]:
        assert x["target_rate"] == pytest.approx(x["fraction"] * 80) and x["attempts"] == 12 and x["errors"] == 0
        for k in ("wait_ms", "ttft_ms", "e2e_ms"):
            assert x[k]["p95"] >= x[k]["p50"] >= 0
        assert x["max_open"] >= 2                                         # more than one attempt was in flight
        last = bench.poisson_arrivals(12, x["target_rate"], seed=0)[-1]
        assert x["last_arrival_s"] == pytest.approx(last)
        assert x["offered_arrival_rate"] == pytest.approx(12 / last)      # what was asked of the server
        assert x["drain_inclusive_throughput"] == pytest.approx(12 / x["wall_s"])   # includes the wait for the tail
        assert x["drain_inclusive_throughput"] < x["offered_arrival_rate"]
        assert x["achieved_rate"] == pytest.approx(x["drain_inclusive_throughput"])  # old name kept: no errors here
    _manifest_matches(out, ["open_loop_attempts.jsonl", "open_loop_summary.json"])


def test_open_loop_with_two_workers_keeps_the_schedule_and_counts_errors(tmp_path):
    out = tmp_path / "ol"
    with _stub(tiny_tokenizer(), fail_on=ITALY) as stub:
        code = bench.main(["open_loop", *_common(tmp_path, stub.url), "--peak_rate", "40", "--n_attempts", "8",
                           "--fractions", "0.5", "--workers", "2", "--out_dir", str(out)])
    rows = _rows(out / "open_loop_attempts.jsonl")
    assert code == 3 and len(rows) == 8
    assert [r["t_arrival"] for r in rows] == pytest.approx(bench.poisson_arrivals(8, 20.0, seed=0))
    assert [bool(r["error"]) for r in rows] == [False, True, False, False] * 2   # q2 fails on both passes
    s = json.load(open(out / "open_loop_summary.json"))["rates"][0]
    assert s["errors"] == 2 and s["attempts"] == 8


def test_no_script_or_module_names_the_pod_volume():
    for folder in ("scripts", "sars"):
        for name in os.listdir(os.path.join(ROOT, folder)):
            if name.endswith(".py"):
                assert "/workspace" not in open(os.path.join(ROOT, folder, name)).read(), name
