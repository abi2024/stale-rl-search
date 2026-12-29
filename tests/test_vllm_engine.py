"""The HTTP side of the rollout client, against a local server that streams like vLLM."""
import asyncio

import pytest

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.vllm_client import EngineContractError, EngineHTTPError, VLLMEngine, run_rollouts_async
from tests.scripted import ScriptedModel, policy_ids
from tests.stub_vllm import StubVLLM, reply
from tests.tiny import tiny_data, tiny_tokenizer

PROMPT = [11, 12, 13, 14, 15, 16, 17, 18]


def _generate(stub, **engine_kw):
    async def go():
        engine = VLLMEngine(stub.url, "policy-v1", **engine_kw)
        try:
            return await engine.generate(PROMPT, max_tokens=64, temperature=1.0, seed=99)
        finally:
            await engine.aclose()
    return asyncio.run(go())


def test_request_carries_token_ids_and_spells_out_every_sampling_setting():
    """Left unset, the server fills sampling settings from the model's generation config (top-k, top-p)."""
    with StubVLLM(lambda body, n: reply([5])) as stub:
        _generate(stub)
        _generate(stub, cache_salt="sweep-3")
    first, salted = stub.requests
    assert first["prompt"] == PROMPT and first["model"] == "policy-v1"
    assert (first["max_tokens"], first["temperature"], first["top_p"], first["top_k"], first["seed"]) == (64, 1.0, 1.0, 0, 99)
    assert first["stop"] == ["</search>", "</answer>"] and first["include_stop_str_in_output"] is True
    assert first["logprobs"] == 1 and first["return_token_ids"] is True
    assert first["stream"] is True and first["stream_options"] == {"include_usage": True}
    assert "cache_salt" not in first and salted["cache_salt"] == "sweep-3"


def test_stream_is_read_into_tokens_logprobs_usage_and_timings():
    script = lambda body, n: reply([5, 6, 7], [-0.1, -0.2, -0.3], cached_tokens=6, first_delay=0.05, delay=0.03)
    with StubVLLM(script) as stub:
        g = _generate(stub)
    assert (g.token_ids, g.token_logprobs, g.finish_reason) == ([5, 6, 7], [-0.1, -0.2, -0.3], "stop")
    assert (g.prompt_tokens, g.cached_tokens, g.completion_tokens) == (8, 6, 3)
    assert 50 <= g.ttft_ms < g.latency_ms          # first token after 50 ms
    assert g.latency_ms - g.ttft_ms >= 55          # two more tokens, 30 ms apart


def test_cached_tokens_are_none_when_the_server_does_not_report_them():
    with StubVLLM(lambda body, n: reply([5], cached_tokens=None)) as stub:
        assert _generate(stub).cached_tokens is None


def test_a_logprob_count_that_differs_from_the_token_count_is_refused():
    with StubVLLM(lambda body, n: reply([5, 6, 7], [-0.1, -0.2])) as stub:
        with pytest.raises(EngineContractError, match="3 tokens.*2 logprobs"):
            _generate(stub)


def test_a_stream_without_token_ids_is_refused_and_names_the_option():
    with StubVLLM(lambda body, n: reply([5, 6], send_token_ids=False)) as stub:
        with pytest.raises(EngineContractError, match="return_token_ids"):
            _generate(stub)


def test_a_prompt_count_that_differs_from_what_was_sent_is_refused():
    """One extra prompt token means the server added one (a BOS, say), so its context is not ours."""
    with StubVLLM(lambda body, n: reply([5], prompt_tokens=9)) as stub:
        with pytest.raises(EngineContractError, match="sent 8 prompt tokens.*counted 9"):
            _generate(stub)


def test_a_stream_without_usage_is_refused():
    with StubVLLM(lambda body, n: reply([5], send_usage=False)) as stub:
        with pytest.raises(EngineContractError, match="usage"):
            _generate(stub)


def test_server_errors_are_retried_until_one_succeeds():
    with StubVLLM(lambda body, n: reply([5], status=503 if n < 3 else 200)) as stub:
        g = _generate(stub, retries=2, retry_wait=0.0)
        assert g.token_ids == [5] and len(stub.requests) == 3


def test_retries_stop_at_the_limit():
    with StubVLLM(lambda body, n: reply([5], status=503)) as stub:
        with pytest.raises(EngineHTTPError, match="503"):
            _generate(stub, retries=2, retry_wait=0.0)
        assert len(stub.requests) == 3


def test_a_rejected_request_is_not_retried():
    with StubVLLM(lambda body, n: reply([5], status=400)) as stub:
        with pytest.raises(EngineHTTPError, match="400"):
            _generate(stub, retries=2, retry_wait=0.0)
        assert len(stub.requests) == 1


def test_metrics_text_and_server_info_come_from_the_server_root():
    async def go(url):
        engine = VLLMEngine(url + "/v1", "policy-v1")   # a base URL ending in /v1 is accepted too
        try:
            return await engine.metrics_text(), await engine.server_info()
        finally:
            await engine.aclose()

    with StubVLLM(lambda body, n: reply([5])) as stub:
        text, info = asyncio.run(go(stub.url))
    assert "vllm:prefix_cache_queries_total 0.0" in text
    assert info["version"] == {"version": "0.35.0"}
    assert [m["id"] for m in info["models"]["data"]] == ["base", "policy-v1"]


def test_rollouts_over_http_equal_the_hugging_face_path(tmp_path):
    """End to end: the same scripted policy behind the stub server and behind run_rollouts."""
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "test.jsonl")
    want = run_rollouts(ScriptedModel(tok), tok, env, qs, n_per_q=2, greedy=True, batch_size=4)

    async def go(url):
        engine = VLLMEngine(url, "policy-v1")
        try:
            return await run_rollouts_async(engine, tok, env, qs, n_per_q=2, greedy=True, concurrency=4)
        finally:
            await engine.aclose()

    with StubVLLM(lambda body, n: reply(policy_ids(tok, body["prompt"])[: body["max_tokens"]])) as stub:
        got, errors = asyncio.run(go(stub.url))
        temperatures = {b["temperature"] for b in stub.requests}
    assert errors == []
    keys = ("qid", "sample", "ids", "spans", "answer", "reward", "n_search")
    assert [{k: r[k] for k in keys} for r in got] == [{k: r[k] for k in keys} for r in want]
    assert temperatures == {0.0}
    assert got[0]["turns"][0]["cached_tokens"] == 4
