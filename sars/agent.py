"""Agent: prompt format and batched multi-turn rollouts.

A rollout is stored as one token sequence (`ids`) plus the spans of tokens the
model itself wrote (`spans`). Training reuses exactly these ids, so the
probabilities used in the losses refer to the same tokens that were sampled.
"""
import torch

from .env import parse_action

SYSTEM = (
    "You answer questions by searching a small Wikipedia corpus. "
    "On each turn write exactly one of:\n"
    "<search>your query</search> to look something up, or\n"
    "<answer>short answer</answer> to finish.\n"
    "Search for one fact at a time. The final answer must be as short as possible."
)
SYSTEM_NO_SEARCH = (
    "Answer the question from memory. Reply with exactly:\n"
    "<answer>short answer</answer>\nThe answer must be as short as possible."
)
STOP = ["</search>", "</answer>"]
LIMIT_MSG = "Search limit reached. Give your final answer now."


def _render(tok, messages):
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class PromptFormat:
    """Derives the text that separates turns from the model's own chat template."""

    def __init__(self, tok):
        self.tok = tok
        a, u = "@@ASSISTANT@@", "@@USER@@"
        full = _render(tok, [{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                             {"role": "assistant", "content": a}, {"role": "user", "content": u}])
        i, j = full.index(a), full.index(u)
        self.sep_before_obs = full[i + len(a): j]
        self.sep_after_obs = full[j + len(u):]

    def start_ids(self, question, search=True, system_extra=""):
        system = SYSTEM if search else SYSTEM_NO_SEARCH
        if system_extra:
            system = system + " " + system_extra
        text = _render(self.tok, [{"role": "system", "content": system},
                                  {"role": "user", "content": f"Question: {question}"}])
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def obs_ids(self, observation):
        text = self.sep_before_obs + observation + self.sep_after_obs
        return self.tok(text, add_special_tokens=False)["input_ids"]


def _cut_at_stop(tok, new_ids):
    """Shortest prefix of new_ids whose text contains a closing tag."""
    special = set(tok.all_special_ids)
    ids = []
    for t in new_ids:
        if t in special:
            break
        ids.append(t)
        tail = tok.decode(ids[-12:])
        if any(s in tail for s in STOP):
            break
    return ids


@torch.no_grad()
def run_rollouts(model, tok, env, questions, *, n_per_q=1, temperature=1.0, greedy=False,
                 max_searches=4, max_new_tokens=64, batch_size=32, max_ctx=3000, search=True, seed=0,
                 system_extra="", strict_limit=True):
    """Returns one dict per rollout: qid, ids, spans, answer, reward, f1, n_search, gold_found.

    strict_limit=True (v2): the limit message is appended to the observation of the last allowed
    search, the agent gets exactly one more turn, and a search attempted after the limit ends the
    episode. strict_limit=False reproduces v1: the message is only shown after a rejected search,
    which is recorded as an extra model-written turn, and the agent then gets a further turn."""
    fmt = PromptFormat(tok)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(seed)
    eps = []
    for q in questions:
        for k in range(n_per_q):
            eps.append({"q": q, "ids": fmt.start_ids(q.question, search, system_extra), "spans": [], "n_search": 0,
                        "done": False, "answer": "", "hits": [], "sample": k})
    max_turns = (max_searches if search else 0) + (1 if strict_limit else 2)
    for _ in range(max_turns):
        active = [e for e in eps if not e["done"]]
        if not active:
            break
        for b in range(0, len(active), batch_size):
            chunk = active[b: b + batch_size]
            L = max(len(e["ids"]) for e in chunk)
            inp = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for r, e in enumerate(chunk):
                inp[r, L - len(e["ids"]):] = torch.tensor(e["ids"])
                att[r, L - len(e["ids"]):] = 1
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                      stop_strings=STOP, tokenizer=tok)
            if greedy:
                kw.update(do_sample=False)
            else:
                kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
            out = model.generate(input_ids=inp.to(model.device), attention_mask=att.to(model.device), **kw)
            new = out[:, L:].tolist()
            queries, who = [], []
            for e, row in zip(chunk, new):
                ids = _cut_at_stop(tok, row)
                start = len(e["ids"])
                e["ids"] = e["ids"] + ids
                if ids:
                    e["spans"].append([start, start + len(ids)])
                kind, arg = parse_action(tok.decode(ids))
                if kind == "answer":
                    e["answer"], e["done"] = arg, True
                elif kind == "search" and search:
                    if e["n_search"] >= max_searches:
                        if strict_limit:
                            e["done"] = True
                        else:
                            e["ids"] = e["ids"] + fmt.obs_ids(LIMIT_MSG)
                    else:
                        queries.append(arg)
                        who.append(e)
                else:
                    e["done"] = True
                if len(e["ids"]) > max_ctx:
                    e["done"] = True
            if queries:
                for e, (obs, titles) in zip(who, env.search(queries)):
                    e["n_search"] += 1
                    e["hits"].extend(titles)
                    if strict_limit and e["n_search"] >= max_searches:
                        obs = obs + "\n" + LIMIT_MSG
                    e["ids"] = e["ids"] + fmt.obs_ids(obs)
    out = []
    for e in eps:
        q = e["q"]
        out.append({"qid": q.qid, "sample": e["sample"], "ids": e["ids"], "spans": e["spans"],
                    "answer": e["answer"], "reward": env.reward(e["answer"], q), "f1": env.f1(e["answer"], q),
                    "n_search": e["n_search"],
                    "gold_found": int(bool(q.gold_titles) and set(q.gold_titles) <= set(e["hits"]))})
    return out
