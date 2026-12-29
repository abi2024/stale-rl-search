"""The vLLM rollout client must write the same rollouts as the audited Hugging Face path."""
import asyncio

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.trainer import evaluate
from sars.vllm_client import run_rollouts_async, summarize
from tests.scripted import ScriptedEngine, ScriptedModel
from tests.tiny import tiny_data, tiny_tokenizer

SHARED = ("qid", "sample", "ids", "spans", "answer", "reward", "f1", "n_search", "gold_found")


def _setup(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    return tok, SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "test.jsonl")


def _run(engine, tok, env, qs, **kw):
    return asyncio.run(run_rollouts_async(engine, tok, env, qs, **kw))


def test_client_writes_the_same_rollouts_as_run_rollouts(tmp_path):
    """Covers a two-search success, the search limit, text after the closing tag and invalid output."""
    tok, env, qs = _setup(tmp_path)
    want = run_rollouts(ScriptedModel(tok), tok, env, qs, n_per_q=2, greedy=True, batch_size=3)
    got, errors = _run(ScriptedEngine(tok), tok, env, qs, n_per_q=2, greedy=True, concurrency=3)
    assert errors == []
    assert [{k: r[k] for k in SHARED} for r in got] == [{k: r[k] for k in SHARED} for r in want]
    first = {r["qid"]: r for r in got if r["sample"] == 0}
    assert {q: r["answer"] for q, r in first.items()} == {"q1": "Seine", "q2": "", "q3": "Berlin", "q4": ""}
    assert {q: r["n_search"] for q, r in first.items()} == {"q1": 2, "q2": 4, "q3": 0, "q4": 0}
    assert {q: r["reward"] for q, r in first.items()} == {"q1": 1.0, "q2": 0.0, "q3": 1.0, "q4": 0.0}


def test_turn_logprobs_cover_exactly_the_tokens_kept_in_the_rollout(tmp_path):
    """q3 writes on after </answer>. The rollout keeps the tokens up to the tag, and so must the logprobs."""
    tok, env, qs = _setup(tmp_path)
    got, _ = _run(ScriptedEngine(tok), tok, env, qs, greedy=True, concurrency=1)
    r = next(x for x in got if x["qid"] == "q3")
    (start, end), turn = r["spans"][0], r["turns"][0]
    written = tok("<answer>Berlin</answer> and then some more words", add_special_tokens=False)["input_ids"]
    assert 0 < end - start < len(written)
    assert turn["token_logprobs"] == [-0.01 * (i + 1) for i in range(end - start)]
    assert turn["completion_tokens"] == len(written)
    assert (turn["prompt_tokens"], turn["cached_tokens"]) == (start, start // 2)
    assert (turn["action"], turn["query"], turn["bm25_ms"]) == ("answer", None, None)
    assert (turn["ttft_ms"], turn["latency_ms"]) == (1.5, 4.0)


def test_search_turns_record_the_query_the_hits_and_the_retrieval_time(tmp_path):
    tok, env, qs = _setup(tmp_path)
    got, _ = _run(ScriptedEngine(tok), tok, env, qs, greedy=True, concurrency=1)
    turns = next(x for x in got if x["qid"] == "q1")["turns"]
    assert [t["action"] for t in turns] == ["search", "search", "answer"]
    assert [t["query"] for t in turns] == ["capital of France", "river Paris", None]
    assert turns[0]["hit_titles"][0] == "Paris"
    assert turns[0]["bm25_ms"] >= 0 and turns[2]["bm25_ms"] is None
    assert turns[1]["prompt_tokens"] > turns[0]["prompt_tokens"]


def test_episode_time_spans_all_of_its_turns(tmp_path):
    tok, env, qs = _setup(tmp_path)
    got, _ = _run(ScriptedEngine(tok, delay=0.02), tok, env, qs, greedy=True, concurrency=4)
    r = next(x for x in got if x["qid"] == "q1")          # three model turns of at least 20 ms each
    assert r["e2e_ms"] >= 60
    assert r["t_sched"] <= r["t_start"] <= r["t_end"]


def test_concurrency_limit_is_reached_and_never_exceeded(tmp_path):
    tok, env, qs = _setup(tmp_path)
    engine = ScriptedEngine(tok, delay=0.01)
    got, errors = _run(engine, tok, env, qs, n_per_q=4, greedy=True, concurrency=3)
    assert (len(got), errors) == (16, [])
    assert engine.max_in_flight == 3


def test_request_seeds_repeat_across_runs_and_differ_across_requests(tmp_path):
    tok, env, qs = _setup(tmp_path)

    def seeds(seed):
        engine = ScriptedEngine(tok)
        _run(engine, tok, env, qs, n_per_q=3, temperature=1.0, concurrency=1, seed=seed)
        return [c["seed"] for c in engine.calls]

    a = seeds(7)
    assert a == seeds(7)
    assert len(set(a)) == len(a)
    assert set(a).isdisjoint(seeds(8))


def test_greedy_sends_temperature_zero_and_sampling_sends_the_requested_one(tmp_path):
    tok, env, qs = _setup(tmp_path)
    greedy, sampled = ScriptedEngine(tok), ScriptedEngine(tok)
    _run(greedy, tok, env, qs, greedy=True, temperature=1.0, concurrency=2)
    _run(sampled, tok, env, qs, temperature=0.7, concurrency=2)
    assert {c["temperature"] for c in greedy.calls} == {0.0}
    assert {c["temperature"] for c in sampled.calls} == {0.7}
    assert {c["max_tokens"] for c in sampled.calls} == {64}


def test_a_failed_episode_is_reported_as_an_error_and_never_scored(tmp_path):
    """A lost request must not turn into a wrong answer: that would lower exact match silently."""
    tok, env, qs = _setup(tmp_path)
    got, errors = _run(ScriptedEngine(tok, fail_on="Question: Which river is in the capital of Italy?"), tok, env, qs, n_per_q=2, greedy=True,
                       concurrency=2)
    assert sorted(r["qid"] for r in got) == ["q1", "q1", "q3", "q3", "q4", "q4"]
    assert sorted((e["qid"], e["sample"]) for e in errors) == [("q2", 0), ("q2", 1)]
    assert all("server went away" in e["error"] for e in errors)


def test_summary_equals_the_one_evaluate_reports(tmp_path):
    tok, env, qs = _setup(tmp_path)
    want, want_per_q = evaluate(ScriptedModel(tok), tok, env, qs, batch_size=4)
    got, _ = _run(ScriptedEngine(tok), tok, env, qs, greedy=True, concurrency=2)
    summary, per_q = summarize(got)
    assert (summary, per_q) == (want, want_per_q)
    assert (summary["em"], summary["searches_per_q"], summary["n"]) == (50.0, 1.5, 4)
