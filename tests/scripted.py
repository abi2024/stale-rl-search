"""A scripted policy that can drive both rollout paths, so the two can be compared token for token.

`ScriptedModel` stands in for the Hugging Face model inside `sars.agent.run_rollouts` (the audited path).
`ScriptedEngine` stands in for the vLLM server inside `sars.vllm_client` (the new path).
Both ask the same `policy_text` what the agent writes next, given the prompt so far.
"""
import asyncio

import torch

from sars.vllm_client import Generation

SEARCH_FRANCE = "<search>capital of France</search>"


def policy_text(prompt):
    """What the scripted agent writes, chosen by the question and by how many results it has seen.

    The question is matched on its own line, because search results repeat words from other questions."""
    seen = prompt.count("[1] ")
    if "Question: Which river is in the capital of Italy?" in prompt:   # q2: never answers, hits the search limit
        return SEARCH_FRANCE
    if "Question: Which river flows through the capital of France?" in prompt:  # q1: two searches, then right
        return [SEARCH_FRANCE, "<search>river Paris</search>", "<answer>Seine</answer>"][min(seen, 2)]
    if "Question: What is the capital of Germany?" in prompt:           # q3: answers, then writes on after the tag
        return "<answer>Berlin</answer> and then some more words"
    return "no tags at all"                                             # q4: invalid output


def policy_ids(tok, prompt_ids):
    return tok(policy_text(tok.decode(prompt_ids)), add_special_tokens=False)["input_ids"]


class ScriptedModel:
    """Just enough of a Hugging Face model for run_rollouts: `.device` and a batched `.generate`."""

    device = torch.device("cpu")

    def __init__(self, tok):
        self.tok = tok

    def generate(self, input_ids, attention_mask, max_new_tokens, **_):
        new = []
        for ids, att in zip(input_ids.tolist(), attention_mask.tolist()):
            prompt = [t for t, a in zip(ids, att) if a]
            new.append(policy_ids(self.tok, prompt)[:max_new_tokens])
        width = max(len(n) for n in new)
        pad = self.tok.pad_token_id
        rows = [ids + n + [pad] * (width - len(n)) for ids, n in zip(input_ids.tolist(), new)]
        return torch.tensor(rows)


class ScriptedEngine:
    """Answers `generate` from the script and records what the client asked for."""

    def __init__(self, tok, delay=0.0, fail_on=""):
        self.tok, self.delay, self.fail_on = tok, delay, fail_on
        self.calls, self.in_flight, self.max_in_flight = [], 0, 0

    async def generate(self, prompt_ids, *, max_tokens, temperature, seed):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            if self.fail_on and self.fail_on in self.tok.decode(prompt_ids):
                raise RuntimeError("server went away")
            ids = policy_ids(self.tok, prompt_ids)[:max_tokens]
            self.calls.append({"prompt_ids": list(prompt_ids), "max_tokens": max_tokens,
                               "temperature": temperature, "seed": seed})
            return Generation(token_ids=ids, token_logprobs=[-0.01 * (i + 1) for i in range(len(ids))],
                              finish_reason="stop", prompt_tokens=len(prompt_ids), cached_tokens=len(prompt_ids) // 2,
                              completion_tokens=len(ids), ttft_ms=1.5, latency_ms=4.0)
        finally:
            self.in_flight -= 1
