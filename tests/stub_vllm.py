"""A local HTTP server that answers like `vllm serve` for the few routes the rollout client uses.

It streams `/v1/completions` as server-sent events in the shape vLLM documents for
`return_token_ids` and `logprobs`, and serves `/metrics`, `/v1/models` and `/version`.
It is written from the vLLM v0.35.0 documentation and has not been compared with a live server.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def reply(token_ids, logprobs=None, **over):
    """One scripted answer. Keys in `over` replace the defaults below."""
    r = {"status": 200, "token_ids": list(token_ids),
         "logprobs": [-0.25 * (i + 1) for i in range(len(token_ids))] if logprobs is None else list(logprobs),
         "finish_reason": "stop", "prompt_tokens": None, "cached_tokens": 4, "first_delay": 0.0, "delay": 0.0,
         "send_token_ids": True, "send_usage": True}
    r.update(over)
    return r


class StubVLLM:
    """`script(body, call_number)` returns a `reply(...)`; every request body is kept in `.requests`."""

    def __init__(self, script, port=0, post_routes=None):
        self.post_routes = post_routes or {}   # path -> fn(body) -> (status, json-able or text)
        self.script, self.requests, self.completions = script, [], 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, status=200):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/metrics":
                    text = ("# TYPE vllm:prefix_cache_queries counter\n"
                            f"vllm:prefix_cache_queries_total {stub.completions * 100}.0\n"
                            f"vllm:prefix_cache_hits_total {stub.completions * 40}.0\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(text)))
                    self.end_headers()
                    self.wfile.write(text)
                elif self.path == "/v1/models":
                    self._json({"object": "list", "data": [{"id": "base", "object": "model"},
                                                           {"id": "policy-v1", "object": "model", "parent": "base"}]})
                elif self.path == "/health":
                    self._json({})
                elif self.path == "/version":
                    self._json({"version": "0.35.0"})
                else:
                    self._json({"error": "not found"}, 404)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else {}
                if self.path in stub.post_routes:
                    status, payload = stub.post_routes[self.path](body)
                    return self._json(payload, status)
                with stub.lock:
                    stub.requests.append(body)
                    n = len(stub.requests)
                r = stub.script(body, n)
                if r["status"] != 200:
                    return self._json({"error": {"message": "scripted failure", "code": r["status"]}}, r["status"])
                with stub.lock:
                    stub.completions += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def event(obj):
                    self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")
                    self.wfile.flush()

                ids, lps = r["token_ids"], r["logprobs"]
                for i in range(max(len(ids), len(lps), 1)):
                    time.sleep(r["first_delay"] if i == 0 else r["delay"])
                    choice = {"index": 0, "text": f"t{i}", "stop_reason": None,
                              "finish_reason": r["finish_reason"] if i == max(len(ids), len(lps), 1) - 1 else None,
                              "logprobs": {"text_offset": [i], "tokens": [f"t{i}"], "top_logprobs": [{}],
                                           "token_logprobs": lps[i: i + 1]}}
                    if r["send_token_ids"]:
                        choice["token_ids"] = ids[i: i + 1]
                        if i == 0:
                            choice["prompt_token_ids"] = body["prompt"]
                    event({"id": "cmpl-1", "object": "text_completion", "model": body["model"],
                           "choices": [choice], "usage": None})
                if r["send_usage"]:
                    p = len(body["prompt"]) if r["prompt_tokens"] is None else r["prompt_tokens"]
                    event({"id": "cmpl-1", "object": "text_completion", "model": body["model"], "choices": [],
                           "usage": {"prompt_tokens": p, "completion_tokens": len(ids), "total_tokens": p + len(ids),
                                     "prompt_tokens_details": None if r["cached_tokens"] is None
                                     else {"cached_tokens": r["cached_tokens"]}}})
                event(b"[DONE]")

        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
