"""Training loop shared by all arms. Only the loss function differs between arms."""
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from .agent import run_rollouts
from .losses import LOSSES


def load_rollouts(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


GROUP_MODES = ("stratified", "uniform", "all_mixed", "all_positive")


def build_groups(rollouts, m, seed, mode="stratified"):
    """Training groups, one per question. Only rollouts with at least one model-written span count.

    stratified   v1 behaviour: mixed-outcome questions; one right and one wrong rollout are forced
                 in, the other m - 2 are drawn at random.
    uniform      mixed-outcome questions; m rollouts drawn uniformly without replacement; the
                 draw is kept only if it contains at least one right and one wrong rollout.
    all_mixed    mixed-outcome questions; every valid rollout in one group (no subsampling).
    all_positive every question with at least one right rollout (mixed and always-right);
                 min(m, number right) right rollouts. For the imitation arm only.
    """
    if mode not in GROUP_MODES:
        raise ValueError(f"unknown group sampling mode {mode!r}")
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
        if mode == "all_positive":
            if right:
                groups.append(rng.sample(right, min(m, len(right))))
            continue
        if not right or not wrong:
            continue
        if mode == "all_mixed":
            groups.append(right + wrong)
            continue
        if len(right) + len(wrong) < m:
            continue
        if mode == "uniform":
            pick = rng.sample(right + wrong, m)
            if any(r["reward"] > 0 for r in pick) and any(r["reward"] == 0 for r in pick):
                groups.append(pick)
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


_SUM_KEYS = ("tok_n", "tok_lr_sum", "tok_k3_sum", "tok_k2_sum", "seq_pos_sum", "seq_neg_sum", "n_pos", "n_neg",
             "len_pos_sum", "len_neg_sum", "tok_pos", "tok_neg", "pos_hi", "neg_lo", "neg_hi", "trunc_spans")


def _group_sums(leaf, ref, mask, r, group, max_len):
    """Raw sums for the training diagnostics, from quantities pass 1 already holds."""
    d = (leaf.detach() - ref) * mask
    x = (ref - leaf.detach()).clamp(min=-20.0, max=20.0)
    k3 = (torch.exp(x) - x - 1.0) * mask
    k2 = 0.5 * ((leaf.detach() - ref).clamp(min=-20.0, max=20.0) ** 2) * mask
    ratio = torch.exp((leaf.detach() - ref).clamp(min=-20.0, max=20.0))
    pos, neg = (r > 0).float(), (r == 0).float()
    n = mask.sum(-1)
    mp, mn = mask * pos[:, None], mask * neg[:, None]
    return {
        "tok_n": float(mask.sum()), "tok_lr_sum": float(d.sum()), "tok_k3_sum": float(k3.sum()), "tok_k2_sum": float(k2.sum()),
        "seq_pos_sum": float((d.sum(-1) * pos).sum()), "seq_neg_sum": float((d.sum(-1) * neg).sum()),
        "n_pos": float(pos.sum()), "n_neg": float(neg.sum()),
        "len_pos_sum": float((n * pos).sum()), "len_neg_sum": float((n * neg).sum()),
        "tok_pos": float(mp.sum()), "tok_neg": float(mn.sum()),
        "pos_hi": float(((ratio > 1.2).float() * mp).sum()),
        "neg_lo": float(((ratio < 0.8).float() * mn).sum()),
        "neg_hi": float(((ratio > 1.2).float() * mn).sum()),
        "trunc_spans": float(sum(any(e > max_len for _, e in g["spans"]) for g in group)),
    }


def lr_at(step, total, base_lr, schedule="constant", warmup_frac=0.0):
    """Learning rate for update `step` (1-based). cosine: linear warm-up, then decay to 0.1 * base."""
    if schedule == "constant" or not total:
        return base_lr
    if schedule != "cosine":
        raise ValueError(f"unknown lr schedule {schedule!r}")
    warm = int(round(warmup_frac * total))
    if step <= warm:
        return base_lr * step / max(warm, 1)
    progress = (step - warm) / max(total - warm, 1)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


class Trainer:
    def __init__(self, model, tok, arm, lr, max_len=2048, micro=2, loss_kwargs=None,
                 lr_schedule="constant", warmup_frac=0.0, total_updates=None):
        self.model, self.tok, self.arm = model, tok, arm
        self.loss_fn = LOSSES[arm]
        self.loss_kwargs = loss_kwargs or {}
        self.max_len, self.micro = max_len, micro
        params = [p for p in model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        self.params = params
        self.ref_cache, self.ref_state = {}, None
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.base_lr, self.lr_schedule, self.warmup_frac = lr, lr_schedule, warmup_frac
        self.total_updates, self.step = total_updates, 0
        self.last_metrics = {}
        self._sums = None
        self.collect_ratios, self._ratios = True, []   # diagnostics only: nothing here feeds the loss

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

    def set_rollout_policy(self, adapter_state):
        """Call at every refresh. `adapter_state` is the adapter that wrote the new attempts (None = the
        untrained model). The cache is emptied because new attempts reuse the old list positions."""
        self.ref_state = adapter_state
        self.ref_cache = {}

    def _ref(self, group):
        """Log-probabilities under the policy that wrote the attempts. Cached.

        That policy is the untrained model (adapter switched off) until `set_rollout_policy` names an adapter.
        """
        need = [r for r in group if r["_idx"] not in self.ref_cache]
        if need and self.ref_state is None:
            with self.model.disable_adapter():
                lps = self._logps(need, grad=False)
        elif need:
            from peft import get_peft_model_state_dict, set_peft_model_state_dict
            current = {k: v.detach().clone() for k, v in get_peft_model_state_dict(self.model).items()}
            set_peft_model_state_dict(self.model, self.ref_state)
            try:
                lps = self._logps(need, grad=False)
            finally:
                set_peft_model_state_dict(self.model, current)
        for r, lp in zip(need, lps if need else []):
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
        if self._sums is not None:
            for k, v in _group_sums(leaf, ref, mask, r, group, self.max_len).items():
                self._sums[k] += v
            if self.collect_ratios:   # the per-token ratio current / writing policy, as _group_sums defines it
                ratio = torch.exp((leaf.detach() - ref).clamp(min=-20.0, max=20.0))
                self._ratios.append(ratio[mask.bool()].float().cpu())
        # Pass 2 (with gradient, in small batches): chain rule through the model.
        for b in range(0, len(group), self.micro):
            chunk = group[b: b + self.micro]
            lps = _token_logps(self.model, chunk, self.pad_id, self.max_len)
            surr = sum((g[b + i, : lp.shape[0]] * lp.float()).sum() for i, lp in enumerate(lps))
            (surr * scale).backward()
        return float(loss.detach())

    def update(self, groups):
        self.step += 1
        lr = lr_at(self.step, self.total_updates, self.base_lr, self.lr_schedule, self.warmup_frac)
        for pg in self.opt.param_groups:
            pg["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        self._sums = {k: 0.0 for k in _SUM_KEYS}
        self._ratios = []
        losses = [self.group_step(g, 1.0 / len(groups)) for g in groups]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, 1.0))
        self.opt.step()
        s, self._sums = self._sums, None
        div = lambda a, b: a / b if b else 0.0
        mean_loss = sum(losses) / len(losses)
        self.last_metrics = {
            "loss": mean_loss, "grad_norm": grad_norm, "lr": lr,
            "tok_kl_mean": div(s["tok_lr_sum"], s["tok_n"]), "tok_kl_k3": div(s["tok_k3_sum"], s["tok_n"]),
            "tok_kl_k2": div(s["tok_k2_sum"], s["tok_n"]),
            "seq_kl_pos": div(s["seq_pos_sum"], s["n_pos"]), "seq_kl_neg": div(s["seq_neg_sum"], s["n_neg"]),
            "tok_len_pos": div(s["len_pos_sum"], s["n_pos"]), "tok_len_neg": div(s["len_neg_sum"], s["n_neg"]),
            "clip_frac_pos_hi": div(s["pos_hi"], s["tok_pos"]), "clip_frac_neg_lo": div(s["neg_lo"], s["tok_neg"]),
            "clip_frac_neg_hi": div(s["neg_hi"], s["tok_neg"]), "trunc_spans": int(s["trunc_spans"]),
        }
        if self.collect_ratios:
            ratios, self._ratios = (torch.cat(self._ratios) if self._ratios else torch.ones(1)), []
            self.last_metrics.update(ratio_p95=float(torch.quantile(ratios, 0.95)), ratio_max=float(ratios.max()),
                                     ratio_n=int(ratios.numel()))
        return mean_loss


def evaluate(model, tok, env, questions, *, batch_size=32, max_searches=4, search=True, greedy=True,
             n_per_q=1, temperature=1.0, seed=0, system_extra="", max_new_tokens=64, strict_limit=True):
    rs = run_rollouts(model, tok, env, questions, n_per_q=n_per_q, greedy=greedy, temperature=temperature,
                      max_searches=max_searches, batch_size=batch_size, search=search, seed=seed,
                      system_extra=system_extra, max_new_tokens=max_new_tokens, strict_limit=strict_limit)
    n = len(rs)
    summary = {
        "n": n,
        "em": 100 * sum(r["reward"] for r in rs) / n,
        "f1": 100 * sum(r["f1"] for r in rs) / n,
        "searches_per_q": sum(r["n_search"] for r in rs) / n,
        "zero_search_share": 100 * sum(r["n_search"] == 0 for r in rs) / n,
        "gold_found_share": 100 * sum(r["gold_found"] for r in rs) / n,
    }
    per_q = [{"qid": r["qid"], "em": r["reward"], "f1": r["f1"], "n_search": r["n_search"], "answer": r["answer"],
              "gold_found": r["gold_found"], "agent_tokens": sum(e - s for s, e in r["spans"])}
             for r in rs]
    return summary, per_q


def train_run(model, tok, env, groups, tune_qs, *, arm, lr, updates, groups_per_update, ckpt_every,
              seed, max_len=2048, micro=2, eval_batch=32, max_searches=4, loss_kwargs=None, log=print,
              lr_schedule="constant", warmup_frac=0.0, metrics_path=None, max_new_tokens=64,
              strict_limit=True, refresh_at=(), refresh_fn=None, ckpt_dir=None):
    """`refresh_at` lists updates after which `refresh_fn(update, model)` returns new groups written by the
    current adapter. They replace the old groups, and that adapter becomes the reference for them."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    trainer = Trainer(model, tok, arm, lr, max_len=max_len, micro=micro, loss_kwargs=loss_kwargs,
                      lr_schedule=lr_schedule, warmup_frac=warmup_frac, total_updates=updates)
    metrics_f = open(metrics_path, "w") if metrics_path else None
    rng = random.Random(seed)
    order, pos = list(range(len(groups))), 0
    rng.shuffle(order)
    curve, best = [], None
    generation, seen_groups = 0, set()   # audit trail: which groups each update used
    t0 = time.time()

    def checkpoint(u):
        nonlocal best
        model.eval()
        s, _ = evaluate(model, tok, env, tune_qs, batch_size=eval_batch, max_searches=max_searches,
                        max_new_tokens=max_new_tokens, strict_limit=strict_limit)
        s.update(update=u, minutes=(time.time() - t0) / 60)
        curve.append(s)
        log(f"[{arm} seed={seed}] update {u}: tune EM {s['em']:.1f} F1 {s['f1']:.1f} "
            f"searches/q {s['searches_per_q']:.2f}")
        if best is None or s["em"] > best[0]["em"]:
            state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            best = (s, state)
        if ckpt_dir and u > 0:   # a copy on disk only: selection above and the weights in memory are untouched
            model.save_pretrained(os.path.join(ckpt_dir, f"ckpt_u{u}"))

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
        qids = [g[0]["qid"] for g in batch]
        attempts = [[r.get("_idx") for r in g] for g in batch]
        seen_groups |= {(generation, q) for q in qids}
        if u == 1:
            log(f"[{arm} seed={seed}] first batch: questions {qids} attempts {attempts}")
        if metrics_f:
            metrics_f.write(json.dumps({"update": u, **trainer.last_metrics, "generation": generation,
                                        "group_qids": qids, "group_attempts": attempts,
                                        "n_distinct_groups": len(seen_groups),
                                        "n_groups_available": len(groups)}) + "\n")
            metrics_f.flush()
        if u % 10 == 0:
            log(f"[{arm} seed={seed}] update {u} loss {loss:.5f}")
        if u % ckpt_every == 0 or u == updates:
            checkpoint(u)
        if u in refresh_at and u < updates:
            writer = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            groups = refresh_fn(u, model)
            order, pos = list(range(len(groups))), 0
            rng.shuffle(order)
            trainer.set_rollout_policy(writer)
            generation += 1
            log(f"[{arm} seed={seed}] refresh after update {u}: {len(groups)} new groups")
    if metrics_f:
        metrics_f.close()
    set_peft_model_state_dict(model, best[1])
    return curve, best[0]
