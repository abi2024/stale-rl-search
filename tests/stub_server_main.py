"""Runs the stand-in server as its own process, the way `vllm serve` runs: `python -m tests.stub_server_main`."""
import argparse
import sys
import time

from sars.modeling import load_tokenizer
from tests.scripted import policy_ids
from tests.stub_vllm import StubVLLM, reply

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--fail_on", default="")
ap.add_argument("--die", action="store_true", help="print a reason and exit before serving")
a = ap.parse_args()
if a.die:
    print("stub: no GPU memory left", flush=True)
    sys.exit(1)
tok = load_tokenizer(a.tokenizer)


def script(body, n):
    if a.fail_on and a.fail_on in tok.decode(body["prompt"]):
        return reply([], status=400)
    return reply(policy_ids(tok, body["prompt"])[: body["max_tokens"]])


with StubVLLM(script, port=a.port):
    print("stub: serving", flush=True)
    while True:
        time.sleep(1)
