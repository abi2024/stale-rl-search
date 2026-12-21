"""Training loop shared by all arms. Only the loss function differs between arms."""
import json
import random
import time

import torch
import torch.nn.functional as F

from .agent import run_rollouts
from .losses import LOSSES


def load_rollouts(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def build_groups(rollouts, m, seed):
    """One group per mixed-outcome question: m rollouts with at least one right and one wrong."""
    by_q = {}
    for i, r in enumerate(rollouts):
        r["_idx"] = i
        by_q.setdefault(r["qid"], []).append(r)
    rng = random.Random(seed)
    groups = []
    for qid in sorted(by_q):
        rs = by_q[qid]
        right = [r for r in rs if r["reward"] > 0 and r["spans"]]
        wrong = [r for r in rs if r["reward"] == 0 and r["spans"]]
        if not right or not wrong or len(right) + len(wrong) < m:
            continue
        pick = [rng.choice(right), rng.choice(wrong)]
        rest = [r for r in right + wrong if r is not pick[0] and r is not pick[1]]
        pick += rng.sample(rest, m - 2)
        groups.append(pick)
    return groups


def mixed_rate(rollouts):
    by_q = {}
    for r in rollouts:
        by_q.setdefault(r["qid"], []).append(r["reward"])
    mixed = sum(1 for v in by_q.values() if 0 < sum(v) < len(v))
    return mixed / max(len(by_q), 1), len(by_q)


def _parts(model):
    """The transformer body and the output layer, with or without a LoRA wrapper."""
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(core, core.base_model_prefix), core.get_output_embeddings()


def _token_logps(model, rollouts, pad_id, max_len):
    """Per-token log-probabilities for a small batch. Returns a list of 1-D tensors.

    Only tokens the model wrote (inside a rollout's spans) are scored; every other position is 0.
    The output layer is applied to those positions alone, because full-vocabulary logits for every
    token of a long search transcript do not fit in GPU memory.
    """
    ids = [r["ids"][:max_len] for r in rollouts]
    L = max(len(x) for x in ids)
    inp = torch.full((len(ids), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids), L), dtype=torch.long)
    want = torch.zeros((len(ids), L), dtype=torch.bool)
    for i, (x, r) in enumerate(zip(ids, rollouts)):
        inp[i, : len(x)] = torch.tensor(x)
        att[i, : len(x)] = 1
        for s, e in r["spans"]:
            want[i, max(s, 1): min(e, len(x))] = True
    inp, att, want = inp.to(model.device), att.to(model.device), want.to(model.device)
    body, head = _parts(model)
    hidden = body(input_ids=inp, attention_mask=att).last_hidden_state
    rows, cols = want.nonzero(as_tuple=True)
    logits = head(hidden[rows, cols - 1]).float()  # position t-1 predicts token t
    picked = -F.cross_entropy(logits, inp[rows, cols], reduction="none")
    lp = torch.zeros((len(ids), L), dtype=picked.dtype, device=picked.device).index_put((rows, cols), picked)
    return [lp[i, : len(x)] for i, x in enumerate(ids)]


def _pad(seqs):
    L = max(s.shape[0] for s in seqs)
    out = seqs[0].new_zeros((len(seqs), L))
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s
    return out


def _mask(rollouts, max_len):
    out = []
    for r in rollouts:
        n = min(len(r["ids"]), max_len)
        m = torch.zeros(n)
        for s, e in r["spans"]:
            m[max(s, 1): min(e, n)] = 1
        out.append(m)
    return out


class Trainer:
    def __init__(self, model, tok, arm, lr, max_len=2048, micro=2, loss_kwargs=None):
        self.model, self.tok, self.arm = model, tok, arm
        self.loss_fn = LOSSES[arm]
        self.loss_kwargs = loss_kwargs or {}
        self.max_len, self.micro = max_len, micro
        params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        self.params = params
        self.ref_cache = {}
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def _logps(self, rollouts, grad):
        out = []
        for b in range(0, len(rollouts), self.micro):
            chunk = rollouts[b: b + self.micro]
            if grad:
                out += _token_logps(self.model, chunk, self.pad_id, self.max_len)
            else:
                with torch.no_grad():
                    out += [x.detach() for x in _token_logps(self.model, chunk, self.pad_id, self.max_len)]
        return out

    def _ref(self, group):
        """Log-probabilities under the untrained weights (adapter switched off). Cached."""
        need = [r for r in group if r["_idx"] not in self.ref_cache]
        if need:
            with self.model.disable_adapter():
                for r, lp in zip(need, self._logps(need, grad=False)):
                    self.ref_cache[r["_idx"]] = lp.float().cpu()
        return [self.ref_cache[r["_idx"]].to(self.model.device) for r in group]

    def group_step(self, group, scale):
        """Accumulates the gradient of one group's loss. Returns the loss value."""
        dev = self.model.device
        ref = _pad(self._ref(group))
        mask = _pad(_mask(group, self.max_len)).to(dev)
        r = torch.tensor([g["reward"] for g in group], dtype=torch.float32, device=dev)
        # Pass 1 (no gradient): loss value and its gradient with respect to each token log-probability.
        leaf = _pad(self._logps(group, grad=False)).float().requires_grad_()
        loss = self.loss_fn(leaf, ref, mask, r, **self.loss_kwargs)
        (g,) = torch.autograd.grad(loss, leaf)
        # Pass 2 (with gradient, in small batches): chain rule through the model.
        for b in range(0, len(group), self.micro):
            chunk = group[b: b + self.micro]
            lps = _token_logps(self.model, chunk, self.pad_id, self.max_len)
            surr = sum((g[b + i, : lp.shape[0]] * lp.float()).sum() for i, lp in enumerate(lps))
            (surr * scale).backward()
        return float(loss.detach())

    def update(self, groups):
        self.opt.zero_grad(set_to_none=True)
        losses = [self.group_step(g, 1.0 / len(groups)) for g in groups]
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        return sum(losses) / len(losses)


def evaluate(model, tok, env, questions, *, batch_size=32, max_searches=4, search=True, greedy=True,
             n_per_q=1, temperature=1.0, seed=0, system_extra=""):
    rs = run_rollouts(model, tok, env, questions, n_per_q=n_per_q, greedy=greedy, temperature=temperature,
                      max_searches=max_searches, batch_size=batch_size, search=search, seed=seed,
                      system_extra=system_extra)
    n = len(rs)
    summary = {
        "n": n,
        "em": 100 * sum(r["reward"] for r in rs) / n,
        "f1": 100 * sum(r["f1"] for r in rs) / n,
        "searches_per_q": sum(r["n_search"] for r in rs) / n,
        "zero_search_share": 100 * sum(r["n_search"] == 0 for r in rs) / n,
        "gold_found_share": 100 * sum(r["gold_found"] for r in rs) / n,
    }
    per_q = [{"qid": r["qid"], "em": r["reward"], "f1": r["f1"], "n_search": r["n_search"], "answer": r["answer"]}
             for r in rs]
    return summary, per_q


def train_run(model, tok, env, groups, tune_qs, *, arm, lr, updates, groups_per_update, ckpt_every,
              seed, max_len=2048, micro=2, eval_batch=32, max_searches=4, loss_kwargs=None, log=print):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    trainer = Trainer(model, tok, arm, lr, max_len=max_len, micro=micro, loss_kwargs=loss_kwargs)
    rng = random.Random(seed)
    order, pos = list(range(len(groups))), 0
    rng.shuffle(order)
    curve, best = [], None
    t0 = time.time()

    def checkpoint(u):
        nonlocal best
        model.eval()
        s, _ = evaluate(model, tok, env, tune_qs, batch_size=eval_batch, max_searches=max_searches)
        s.update(update=u, minutes=(time.time() - t0) / 60)
        curve.append(s)
        log(f"[{arm} seed={seed}] update {u}: tune EM {s['em']:.1f} F1 {s['f1']:.1f} "
            f"searches/q {s['searches_per_q']:.2f}")
        if best is None or s["em"] > best[0]["em"]:
            state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            best = (s, state)

    checkpoint(0)
    for u in range(1, updates + 1):
        batch = []
        for _ in range(groups_per_update):
            if pos == len(order):
                rng.shuffle(order)
                pos = 0
            batch.append(groups[order[pos]])
            pos += 1
        loss = trainer.update(batch)
        if u % 10 == 0:
            log(f"[{arm} seed={seed}] update {u} loss {loss:.5f}")
        if u % ckpt_every == 0 or u == updates:
            checkpoint(u)
    set_peft_model_state_dict(model, best[1])
    return curve, best[0]
