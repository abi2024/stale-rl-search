"""Rollouts through a vLLM server instead of `model.generate`.

The episode rules are those of `sars.agent.run_rollouts` with strict_limit=True (the v2 setting), and the
prompt is sent as the same token ids, so a rollout written here can be trained on unchanged. Each rollout
also carries one record per model turn: timings, the engine's logprob for every kept token, cached prompt
tokens and the retrieval time.
"""
import asyncio
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone

from .agent import LIMIT_MSG, STOP, PromptFormat, _cut_at_stop
from .env import parse_action


@dataclass
class Generation:
    """One model turn as the engine returned it."""
    token_ids: list
    token_logprobs: list
    finish_reason: str | None
    prompt_tokens: int | None
    cached_tokens: int | None
    completion_tokens: int | None
    ttft_ms: float
    latency_ms: float


def request_seed(seed, qid, sample, turn):
    """A sampling seed that is fixed by (run seed, question, sample, turn) and differs between them."""
    digest = hashlib.sha256(f"{seed}|{qid}|{sample}|{turn}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _timed_search(env, query):
    t = time.perf_counter()
    result = env.search([query])[0]
    return result, (time.perf_counter() - t) * 1000


async def _episode(engine, tok, fmt, env, q, sample, *, temperature, max_searches, max_new_tokens, max_ctx,
                   seed, pool, t0):
    loop = asyncio.get_running_loop()
    ids, spans, turns, hits = fmt.start_ids(q.question), [], [], []
    n_search, answer = 0, ""
    t_start = time.perf_counter()
    for turn in range(max_searches + 1):
        rseed = request_seed(seed, q.qid, sample, turn)
        t_send = time.perf_counter() - t0
        gen = await engine.generate(ids, max_tokens=max_new_tokens, temperature=temperature, seed=rseed)
        new = _cut_at_stop(tok, gen.token_ids)
        start = len(ids)
        ids = ids + new
        if new:
            spans.append([start, start + len(new)])
        kind, arg = parse_action(tok.decode(new))
        rec = {"turn": turn, "request_seed": rseed, "t_send": t_send,
               "prompt_tokens": gen.prompt_tokens, "cached_tokens": gen.cached_tokens,
               "completion_tokens": gen.completion_tokens, "token_logprobs": list(gen.token_logprobs[: len(new)]),
               "finish_reason": gen.finish_reason, "ttft_ms": gen.ttft_ms, "latency_ms": gen.latency_ms,
               "action": kind, "query": arg if kind == "search" else None, "bm25_ms": None, "hit_titles": None}
        turns.append(rec)
        do_search = kind == "search" and n_search < max_searches
        done = not do_search
        if kind == "answer":
            answer = arg
        if len(ids) > max_ctx:
            done = True  # as in run_rollouts, a search already asked for still runs
        if do_search:
            (obs, titles), rec["bm25_ms"] = await loop.run_in_executor(pool, _timed_search, env, arg)
            rec["hit_titles"] = titles
            n_search += 1
            hits.extend(titles)
            if n_search >= max_searches:
                obs = obs + "\n" + LIMIT_MSG
            ids = ids + fmt.obs_ids(obs)
        if done:
            break
    t_end = time.perf_counter()
    return {"qid": q.qid, "sample": sample, "ids": ids, "spans": spans, "answer": answer,
            "reward": env.reward(answer, q), "f1": env.f1(answer, q), "n_search": n_search,
            "gold_found": int(bool(q.gold_titles) and set(q.gold_titles) <= set(hits)),
            "turns": turns, "t_start": t_start - t0, "t_end": t_end - t0, "e2e_ms": (t_end - t_start) * 1000}


async def run_rollouts_async(engine, tok, env, questions, *, n_per_q=1, temperature=1.0, greedy=False,
                             max_searches=4, max_new_tokens=64, max_ctx=3000, concurrency=32, seed=0,
                             on_episode=None):
    """Runs n_per_q episodes per question with at most `concurrency` episodes open at once.

    Returns (rollouts, errors). Rollouts are in the order run_rollouts uses. An episode whose request
    failed is returned in `errors` and is not scored. Times are seconds since the call started."""
    fmt = PromptFormat(tok)
    gate = asyncio.Semaphore(concurrency)
    pool = ThreadPoolExecutor(max_workers=1)  # BM25 runs off the event loop, one query at a time
    t0 = time.perf_counter()

    async def one(q, sample):
        t_sched = time.perf_counter() - t0
        async with gate:
            try:
                r = await _episode(engine, tok, fmt, env, q, sample, temperature=0.0 if greedy else temperature,
                                   max_searches=max_searches, max_new_tokens=max_new_tokens, max_ctx=max_ctx,
                                   seed=seed, pool=pool, t0=t0)
            except Exception as e:  # reported to the caller, never scored as a wrong answer
                r = {"qid": q.qid, "sample": sample, "error": f"{type(e).__name__}: {e}"}
        r["t_sched"] = t_sched
        if on_episode:
            on_episode(r)
        return r

    try:
        results = await asyncio.gather(*(one(q, k) for q in questions for k in range(n_per_q)))
    finally:
        pool.shutdown(wait=False)
    return [r for r in results if "error" not in r], [r for r in results if "error" in r]


def summarize(rollouts):
    """The summary and per-question rows that `sars.trainer.evaluate` reports, from finished rollouts."""
    n = len(rollouts)
    summary = {
        "n": n,
        "em": 100 * sum(r["reward"] for r in rollouts) / n,
        "f1": 100 * sum(r["f1"] for r in rollouts) / n,
        "searches_per_q": sum(r["n_search"] for r in rollouts) / n,
        "zero_search_share": 100 * sum(r["n_search"] == 0 for r in rollouts) / n,
        "gold_found_share": 100 * sum(r["gold_found"] for r in rollouts) / n,
    }
    per_q = [{"qid": r["qid"], "em": r["reward"], "f1": r["f1"], "n_search": r["n_search"], "answer": r["answer"],
              "gold_found": r["gold_found"], "agent_tokens": sum(e - s for s, e in r["spans"])}
             for r in rollouts]
    return summary, per_q



class EngineContractError(RuntimeError):
    """The server answered, but not with what a rollout needs."""


class EngineHTTPError(RuntimeError):
    """The server refused the request or failed."""

    def __init__(self, status, text):
        super().__init__(f"HTTP {status}: {text[:300]}")
        self.status = status


class VLLMEngine:
    """One model turn per `generate` call, over vLLM's OpenAI-compatible `/v1/completions`.

    The prompt goes as token ids, so the server sees the context the trainer will score. Every sampling
    setting is sent explicitly: left unset, vLLM fills them from the model's generation config.
    `model` is the served name, which for a LoRA adapter is the adapter's name."""

    def __init__(self, base_url, model, *, cache_salt=None, top_k=0, timeout=300.0, retries=2, retry_wait=1.0,
                 max_connections=1024, api_key=None):
        import httpx

        root = base_url.rstrip("/")
        self.root = root[: -len("/v1")] if root.endswith("/v1") else root
        self.model, self.cache_salt, self.top_k = model, cache_salt, top_k
        self.retries, self.retry_wait = retries, retry_wait
        self._transport_errors = (httpx.TransportError,)
        self.http = httpx.AsyncClient(
            base_url=self.root, timeout=httpx.Timeout(timeout, connect=10.0),
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else None)

    def request_body(self, prompt_ids, *, max_tokens, temperature, seed):
        body = {"model": self.model, "prompt": list(prompt_ids), "max_tokens": max_tokens,
                "temperature": temperature, "top_p": 1.0, "top_k": self.top_k, "seed": seed,
                "stop": list(STOP), "include_stop_str_in_output": True, "logprobs": 1, "return_token_ids": True,
                "stream": True, "stream_options": {"include_usage": True}}
        if self.cache_salt:
            body["cache_salt"] = self.cache_salt
        return body

    async def generate(self, prompt_ids, *, max_tokens, temperature, seed):
        body = self.request_body(prompt_ids, max_tokens=max_tokens, temperature=temperature, seed=seed)
        for attempt in range(self.retries + 1):
            try:
                return await self._stream(body)
            except EngineHTTPError as e:
                if e.status < 500 or attempt == self.retries:
                    raise
            except self._transport_errors:
                if attempt == self.retries:
                    raise
            await asyncio.sleep(self.retry_wait)

    async def _stream(self, body):
        ids, logprobs, finish, usage, t_first = [], [], None, None, None
        t0 = time.perf_counter()
        async with self.http.stream("POST", "/v1/completions", json=body) as resp:
            if resp.status_code != 200:
                raise EngineHTTPError(resp.status_code, (await resp.aread()).decode(errors="replace"))
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    got = choice.get("token_ids") or []
                    if got and t_first is None:
                        t_first = time.perf_counter()
                    ids += got
                    logprobs += (choice.get("logprobs") or {}).get("token_logprobs") or []
                    finish = choice.get("finish_reason") or finish
        t_end = time.perf_counter()
        if usage is None:
            raise EngineContractError("the stream carried no usage block (stream_options.include_usage)")
        if usage.get("completion_tokens") and not ids:
            raise EngineContractError("the stream carried no token_ids: the server must support return_token_ids")
        if len(ids) != len(logprobs):
            raise EngineContractError(f"the stream carried {len(ids)} tokens but {len(logprobs)} logprobs")
        if usage.get("prompt_tokens") != len(body["prompt"]):
            raise EngineContractError(f"sent {len(body['prompt'])} prompt tokens but the server counted "
                                      f"{usage.get('prompt_tokens')}")
        details = usage.get("prompt_tokens_details") or {}
        return Generation(token_ids=ids, token_logprobs=logprobs, finish_reason=finish,
                          prompt_tokens=usage.get("prompt_tokens"), cached_tokens=details.get("cached_tokens"),
                          completion_tokens=usage.get("completion_tokens"),
                          ttft_ms=((t_first or t_end) - t0) * 1000, latency_ms=(t_end - t0) * 1000)

    async def metrics_text(self):
        """The server's raw Prometheus text."""
        resp = await self.http.get("/metrics")
        resp.raise_for_status()
        return resp.text

    async def server_info(self):
        """Served model names and the vLLM version, as the server reports them."""
        models = await self.http.get("/v1/models")
        models.raise_for_status()
        version = await self.http.get("/version")
        return {"models": models.json(), "version": version.json() if version.status_code == 200 else None}

    async def aclose(self):
        await self.http.aclose()



def _file_record(path):
    with open(path, "rb") as f:
        data = f.read()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


async def run_and_record(engine, tok, env, questions, out_dir, *, config, **rollout_kw):
    """Runs rollouts and leaves the raw record of the run in `out_dir`. Returns (rollouts, errors, manifest).

    episodes.jsonl       one finished rollout per line, in the order they finished; trainable as is
    errors.jsonl         one line per episode whose request failed
    metrics_before.prom  the server's /metrics text before the first request
    metrics_after.prom   the same after the last one
    manifest.json        settings, server version, counts, summary and a sha256 of each file above

    A directory that already holds a run is refused, so a recorded run is never overwritten."""
    out_dir = os.fspath(out_dir)
    path = lambda name: os.path.join(out_dir, name)
    if os.path.exists(path("episodes.jsonl")) or os.path.exists(path("manifest.json")):
        raise FileExistsError(f"{out_dir} already holds a recorded run")
    os.makedirs(out_dir, exist_ok=True)
    server = await engine.server_info()
    with open(path("metrics_before.prom"), "w") as f:
        f.write(await engine.metrics_text())
    started, t0 = _utc_now(), time.perf_counter()
    with open(path("episodes.jsonl"), "w") as ep, open(path("errors.jsonl"), "w") as er:
        def on_episode(r):
            f = er if "error" in r else ep
            f.write(json.dumps(r) + "\n")
            f.flush()
        rollouts, errors = await run_rollouts_async(engine, tok, env, questions, on_episode=on_episode, **rollout_kw)
    wall, ended = time.perf_counter() - t0, _utc_now()
    with open(path("metrics_after.prom"), "w") as f:
        f.write(await engine.metrics_text())
    turns = [t for r in rollouts for t in r["turns"]]
    cached = [t["cached_tokens"] for t in turns]
    completion = sum(t["completion_tokens"] or 0 for t in turns)
    manifest = {
        "schema": 1, "started_utc": started, "ended_utc": ended, "wall_s": wall,
        "config": {**config, **rollout_kw, "server_root": engine.root, "served_model": engine.model,
                   "cache_salt": engine.cache_salt, "top_k": engine.top_k, "n_questions": len(questions)},
        "server": server,
        "counts": {"episodes": len(rollouts), "errors": len(errors), "model_turns": len(turns),
                   "prompt_tokens": sum(t["prompt_tokens"] or 0 for t in turns),
                   "cached_tokens": None if any(c is None for c in cached) else sum(cached),
                   "completion_tokens": completion},
        "rates": {"episodes_per_s": len(rollouts) / wall, "completion_tokens_per_s": completion / wall},
        "summary": summarize(rollouts)[0] if rollouts else None,
        "files": {name: _file_record(path(name))
                  for name in ("episodes.jsonl", "errors.jsonl", "metrics_before.prom", "metrics_after.prom")},
    }
    with open(path("manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    return rollouts, errors, manifest
