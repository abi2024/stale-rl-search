"""Tests for the v2 audit fixes. Every v1 default is checked separately by the older test files."""
import json
import math

import torch

from sars.agent import LIMIT_MSG, PromptFormat, run_rollouts
from sars.env import SearchEnv, load_questions
from sars.losses import LOSSES, ggpo_loss, grpo_loss, oapl_loss, tis_grpo_loss
from sars.modeling import add_lora
from sars.trainer import Trainer, build_groups, evaluate, lr_at, train_run
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer


def _case(lens, delta, T=100):
    """m rollouts; rollout i has lens[i] model-written tokens, each with log-ratio delta[i]."""
    m = len(lens)
    mask = torch.zeros(m, T)
    for i, n in enumerate(lens):
        mask[i, :n] = 1
    ref = torch.full((m, T), -2.0)
    logp = (ref + torch.tensor(delta)[:, None]).clone().requires_grad_()
    return logp, ref, mask


def _grad(loss, logp):
    (g,) = torch.autograd.grad(loss, logp)
    return g


# ---------------------------------------------------------------- length normalisation

def test_length_norm_gives_short_and_long_rollouts_the_same_total_gradient():
    """Rollouts 0 and 1 differ only in length (10 vs 100 tokens). With length_norm the summed gradient
    on each must match; without it (v1) the per-token gradient matches, so the sum scales with length."""
    r = torch.tensor([1.0, 1.0, 0.0, 0.0])
    for fn, kw in ((oapl_loss, {}), (ggpo_loss, {})):
        logp, ref, mask = _case([10, 100, 10, 100], [0.3, 0.3, -0.2, -0.2])
        g = _grad(fn(logp, ref, mask, r, length_norm=True, **kw), logp)
        sums = (g * mask).sum(-1)
        assert torch.allclose(sums[0], sums[1], rtol=1e-5), fn.__name__
        assert torch.allclose(sums[2], sums[3], rtol=1e-5), fn.__name__
        assert sums[0].abs() > 0


def test_v1_losses_are_unchanged_when_length_norm_is_off():
    r = torch.tensor([1.0, 0.0, 0.0, 1.0])
    logp, ref, mask = _case([10, 100, 30, 60], [0.3, -0.1, 0.2, -0.4])
    s = ((logp - ref) * mask).sum(-1)
    v = torch.logsumexp(r, 0) - math.log(4)
    assert torch.allclose(oapl_loss(logp, ref, mask, r), ((1e-3 * s - (r - v)) ** 2).mean())
    adj = r - 0.01 * s
    gap = 0.01 * (torch.logsumexp(adj / 0.01, 0) - math.log(4)) - adj.mean()
    assert torch.allclose(ggpo_loss(logp, ref, mask, r), gap / (0.01 * mask.sum(-1).mean() * math.sqrt(3)))


def test_ggpo_length_norm_token_gradient_matches_closed_form():
    """d loss / d logp[i, t] = (1/m - w_i) / (n_i * sqrt(m - 1)), w = softmax(adj / beta)."""
    beta, lens, delta = 0.01, [10, 100, 25, 40], [0.004, -0.003, 0.002, -0.001]
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    logp, ref, mask = _case(lens, delta)
    g = _grad(ggpo_loss(logp, ref, mask, r, beta=beta, length_norm=True), logp)
    adj = r - beta * torch.tensor(delta)
    w = torch.softmax(adj / beta, 0)
    m = len(lens)
    for i, n in enumerate(lens):
        want = (1 / m - w[i]) / (n * math.sqrt(m - 1))
        assert torch.allclose(g[i, :n], torch.full((n,), float(want)), rtol=1e-4, atol=1e-9)
        assert torch.all(g[i, n:] == 0)


# ---------------------------------------------------------------- truncated importance sampling

def test_tis_grpo_gradient_is_minus_capped_weight_times_advantage():
    """d loss / d logp[i, t] = -w_i * adv_i / (n_i * m), w_i = min(ratio_i, cap). The 1 / m is the group mean."""
    cap, lens = 2.0, [10, 100, 25, 40]
    delta = [1.5, -0.4, 0.2, -3.0]          # exp(1.5) = 4.48 > cap
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    logp, ref, mask = _case(lens, delta)
    g = _grad(tis_grpo_loss(logp, ref, mask, r, tis_cap=cap), logp)
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    m = len(lens)
    for i, n in enumerate(lens):
        w = min(math.exp(delta[i]), cap)
        want = -w * float(adv[i]) / (n * m)
        assert torch.allclose(g[i, :n], torch.full((n,), want), rtol=1e-5)
    assert g[0, 0].abs() > 0                # ratio above the cap still gets gradient


def test_clipped_grpo_switches_off_where_tis_grpo_does_not():
    """A right rollout the policy already up-weights past 1 + clip: PPO clipping gives zero gradient there."""
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    logp, ref, mask = _case([10, 10, 10, 10], [1.5, 0.0, 0.0, 0.0])
    assert torch.all(_grad(grpo_loss(logp, ref, mask, r), logp)[0] == 0)
    assert torch.all(_grad(tis_grpo_loss(logp, ref, mask, r), logp)[0, :10] != 0)


def test_tis_grpo_and_grpo_stay_finite_at_extreme_log_ratios():
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    for d in (80.0, -80.0):
        logp, ref, mask = _case([10, 100, 25, 40], [d, d, -d, 0.1])
        for kw in ({}, {"kl_coef": 0.1}):
            loss = tis_grpo_loss(logp, ref, mask, r, **kw)
            assert torch.isfinite(loss) and torch.isfinite(_grad(loss, logp)).all()
    logp, ref, mask = _case([10, 100, 25, 40], [80.0, 80.0, 80.0, 80.0])
    loss = grpo_loss(logp, ref, mask, r, kl_coef=0.05, clip_high=1.28)
    assert torch.isfinite(loss) and torch.isfinite(_grad(loss, logp)).all()


def test_grpo_defaults_match_v1_formula_and_clip_high_widens_the_upper_bound():
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    logp, ref, mask = _case([10, 100, 25, 40], [0.25, -0.1, 0.05, -0.3])
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    ratio = torch.exp(logp - ref)
    a = adv[:, None]
    v1 = -((torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a) * mask).sum(-1) / mask.sum(-1)).mean()
    assert torch.allclose(grpo_loss(logp, ref, mask, r), v1)
    # exp(0.25) = 1.284: clipped at 1.2 (zero gradient on a right rollout) but inside 1.5
    assert torch.all(_grad(grpo_loss(logp, ref, mask, r), logp)[0] == 0)
    assert torch.all(_grad(grpo_loss(logp, ref, mask, r, clip_high=1.5), logp)[0, :10] != 0)


def test_kl_term_is_zero_at_the_reference_and_positive_away_from_it():
    r = torch.tensor([1.0, 0.0])
    logp, ref, mask = _case([10, 20], [0.0, 0.0])
    assert torch.allclose(tis_grpo_loss(logp, ref, mask, r, kl_coef=1.0), tis_grpo_loss(logp, ref, mask, r))
    logp, ref, mask = _case([10, 20], [0.5, -0.5])
    assert tis_grpo_loss(logp, ref, mask, r, kl_coef=1.0) > tis_grpo_loss(logp, ref, mask, r)
    assert "tis_grpo" in LOSSES


def test_kl_penalty_gradient_is_bounded_on_a_suppressed_wrong_rollout():
    """Frozen data: a wrong rollout pushed to log-ratio d. The old k3 penalty gave a gradient of about
    kl_coef * exp(-d) / (n * m) = 6e5 at d = -20; the k2 penalty gives at most kl_coef * 20 / (n * m).
    At d <= -20 the clamp is active, so the penalty gradient there is exactly zero (no restoring force)."""
    kl, n = 0.05, 10
    r = torch.tensor([1.0, 0.0, 1.0, 0.0])
    for fn in (tis_grpo_loss, grpo_loss):
        for d, want in ((-20.0, 0.0), (-19.0, kl * -19.0 / (n * 4)), (-80.0, 0.0)):
            logp, ref, mask = _case([n] * 4, [0.0, d, 0.0, 0.0])
            g = _grad(fn(logp, ref, mask, r, kl_coef=kl), logp)
            g_no_kl = _grad(fn(logp, ref, mask, r, kl_coef=0.0), logp)
            assert torch.isfinite(g).all() and g.abs().max() < 0.1
            assert torch.allclose((g - g_no_kl)[1, :n], torch.full((n,), want), atol=1e-6)
            assert fn(logp, ref, mask, r, kl_coef=kl) < 10


# ---------------------------------------------------------------- group sampling

def _fake_rollouts():
    rs = []
    for qid, k in (("mixed_1", 1), ("mixed_8", 8), ("mixed_15", 15), ("never", 0), ("always", 16)):
        for j in range(16):
            rs.append({"qid": qid, "reward": 1.0 if j < k else 0.0, "spans": [[5, 9]], "ids": list(range(9))})
    return rs


def test_build_groups_stratified_is_the_v1_behaviour():
    g = build_groups(_fake_rollouts(), 8, 0)                       # default mode
    key = lambda groups: [[x["_idx"] for x in grp] for grp in groups]
    assert key(g) == key(build_groups(_fake_rollouts(), 8, 0, mode="stratified"))
    # v1 forces one right and one wrong rollout in, so the single right rollout of mixed_1 is in every seed's group
    for seed in range(20):
        grp = next(x for x in build_groups(_fake_rollouts(), 8, seed) if x[0]["qid"] == "mixed_1")
        assert sum(x["reward"] for x in grp) == 1
    assert sorted(x[0]["qid"] for x in g) == ["mixed_1", "mixed_15", "mixed_8"]
    for grp in g:
        assert len(grp) == 8 and 0 < sum(x["reward"] for x in grp) < 8


def test_build_groups_uniform_keeps_only_mixed_draws_and_does_not_force_rare_outcomes():
    kept = {"mixed_1": 0, "mixed_8": 0, "mixed_15": 0}
    for seed in range(200):
        for grp in build_groups(_fake_rollouts(), 8, seed, mode="uniform"):
            assert len(grp) == 8 and len({x["_idx"] for x in grp}) == 8
            assert 0 < sum(x["reward"] for x in grp) < 8
            kept[grp[0]["qid"]] += 1
    # a question with 1 right of 16 yields a mixed draw of 8 half the time; 8 of 16 almost always
    assert 60 <= kept["mixed_1"] <= 140 and 60 <= kept["mixed_15"] <= 140 and kept["mixed_8"] >= 195


def test_build_groups_all_mixed_and_all_positive():
    g = build_groups(_fake_rollouts(), 8, 0, mode="all_mixed")
    assert sorted(len(x) for x in g) == [16, 16, 16]
    assert sorted(x[0]["qid"] for x in g) == ["mixed_1", "mixed_15", "mixed_8"]
    g = build_groups(_fake_rollouts(), 8, 0, mode="all_positive")
    by = {x[0]["qid"]: x for x in g}
    assert sorted(by) == ["always", "mixed_1", "mixed_15", "mixed_8"]
    assert {q: len(x) for q, x in by.items()} == {"always": 8, "mixed_1": 1, "mixed_15": 8, "mixed_8": 8}
    assert all(x["reward"] > 0 for grp in g for x in grp)
    try:
        build_groups(_fake_rollouts(), 8, 0, mode="nope")
        assert False
    except ValueError:
        pass


# ---------------------------------------------------------------- strict search limit

class AlwaysSearch:
    """Stands in for the model: every turn it writes <search>foo</search>."""
    device = torch.device("cpu")

    def __init__(self, tok):
        self.ids = tok("<search>foo</search>", add_special_tokens=False)["input_ids"]
        self.calls = 0

    def generate(self, input_ids, attention_mask, **kw):
        self.calls += 1
        new = torch.tensor([self.ids] * input_ids.shape[0])
        return torch.cat([input_ids, new], 1)


def _env(tmp_path):
    tiny_data(tmp_path)
    return tiny_tokenizer(), SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")


def test_strict_limit_warns_with_the_last_allowed_search_and_never_records_a_fifth(tmp_path):
    tok, env, qs = _env(tmp_path)
    for max_searches in (2, 4):
        model = AlwaysSearch(tok)
        rs = run_rollouts(model, tok, env, qs[:2], max_searches=max_searches, batch_size=4, strict_limit=True)
        assert model.calls == max_searches + 1          # one turn after the limit, then stop
        for r in rs:
            assert r["n_search"] == max_searches
            assert len(r["spans"]) == max_searches + 1
            text = tok.decode(r["ids"])
            assert text.count(LIMIT_MSG) == 1
            # the message sits in the observation of the last allowed search, before the final turn
            before_last_turn = tok.decode(r["ids"][: r["spans"][max_searches][0]])
            assert LIMIT_MSG in before_last_turn
            assert LIMIT_MSG not in tok.decode(r["ids"][: r["spans"][max_searches - 1][0]])
            assert r["answer"] == "" and r["reward"] == 0.0


def test_legacy_limit_reproduces_v1_extra_turn(tmp_path):
    tok, env, qs = _env(tmp_path)
    model = AlwaysSearch(tok)
    rs = run_rollouts(model, tok, env, qs[:2], max_searches=4, batch_size=4, strict_limit=False)
    assert model.calls == 6                              # v1: max_searches + 2 turns
    for r in rs:
        assert r["n_search"] == 4 and len(r["spans"]) == 6
        assert tok.decode(r["ids"]).count(LIMIT_MSG) == 2  # shown only after each rejected search


# ---------------------------------------------------------------- trainer diagnostics, schedule, evaluate

METRIC_KEYS = {"loss", "grad_norm", "lr", "tok_kl_mean", "tok_kl_k3", "tok_kl_k2", "seq_kl_pos", "seq_kl_neg", "tok_len_pos",
               "tok_len_neg", "clip_frac_pos_hi", "clip_frac_neg_lo", "clip_frac_neg_hi", "trunc_spans"}


def test_lr_schedule_warms_up_then_decays_to_a_tenth():
    assert all(lr_at(s, 10, 1.0) == 1.0 for s in range(1, 11))
    lrs = [lr_at(s, 10, 1.0, "cosine", 0.2) for s in range(1, 11)]
    assert lrs[0] == 0.5 and lrs[1] == 1.0
    assert all(a > b for a, b in zip(lrs[1:], lrs[2:]))
    assert abs(lrs[-1] - 0.1) < 1e-9


def test_trainer_update_reports_metrics_and_follows_the_schedule(tmp_path):
    tok, env, qs = _env(tmp_path)
    for arm, kw in (("tis_grpo", {"tis_cap": 2.0, "kl_coef": 0.01}), ("ggpo", {"length_norm": True}),
                    ("oapl", {"length_norm": True}), ("grpo", {"clip_high": 1.28}), ("imit", {})):
        model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
        rs = run_rollouts(model, tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
        for i, r in enumerate(rs):
            r["reward"] = float(i % 2)
        groups = build_groups(rs, m=4, seed=0, mode="uniform") or build_groups(rs, m=4, seed=0)
        tr = Trainer(model, tok, arm, lr=1e-2, micro=2, loss_kwargs=kw, lr_schedule="cosine", warmup_frac=0.5,
                     total_updates=4)
        seen = []
        for _ in range(4):
            out = tr.update(groups[:2])
            assert isinstance(out, float) and out == tr.last_metrics["loss"]
            assert set(tr.last_metrics) == METRIC_KEYS | {"ratio_p95", "ratio_max", "ratio_n"}
            assert all(math.isfinite(float(v)) for v in tr.last_metrics.values()), (arm, tr.last_metrics)
            seen.append(tr.last_metrics["lr"])
        assert seen[0] == 0.5e-2 and seen[1] == 1e-2 and seen[2] < seen[1] and abs(seen[3] - 1e-3) < 1e-12
        assert tr.last_metrics["tok_len_pos"] > 0 and tr.last_metrics["grad_norm"] >= 0


def test_train_run_writes_one_metrics_line_per_update_and_evaluate_has_new_fields(tmp_path):
    tok, env, qs = _env(tmp_path)
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    rs = run_rollouts(model, tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    groups = build_groups(rs, m=4, seed=0)
    path = tmp_path / "train_metrics.jsonl"
    train_run(model, tok, env, groups, qs, arm="tis_grpo", lr=1e-2, updates=3, groups_per_update=2, ckpt_every=3,
              seed=0, micro=2, eval_batch=4, log=lambda *_: None, lr_schedule="cosine", warmup_frac=0.34,
              metrics_path=str(path), max_new_tokens=8)
    lines = [json.loads(l) for l in open(path)]
    assert [l["update"] for l in lines] == [1, 2, 3] and METRIC_KEYS <= set(lines[0])
    summary, per_q = evaluate(model, tok, env, qs, batch_size=4, max_new_tokens=8, strict_limit=True)
    assert len(per_q) == 4
    for p in per_q:
        assert p["gold_found"] in (0, 1) and isinstance(p["agent_tokens"], int) and 0 <= p["agent_tokens"] <= 8 * 5


def test_warm_start_reference_is_the_untrained_model_not_the_warm_start_adapter(tmp_path):
    """--init_adapter path: Trainer._ref must score the frozen rollouts under the model that wrote them."""
    from peft import PeftModel
    from sars.trainer import _pad
    tok, env, qs = _env(tmp_path)
    rs = run_rollouts(tiny_model(tok), tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    group = build_groups(rs, m=4, seed=0)[0]
    trained = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    for p in trained.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.2)
    trained.save_pretrained(tmp_path / "adapter")
    fresh = add_lora(tiny_model(tok), r=4, targets=["c_attn"])          # no-op adapter = untrained model
    want = _pad(Trainer(fresh, tok, "oapl", lr=1e-3)._logps(group, grad=False)).float()
    warm = PeftModel.from_pretrained(tiny_model(tok), str(tmp_path / "adapter"), is_trainable=True)
    tr = Trainer(warm, tok, "oapl", lr=1e-3)
    assert tr.params
    assert torch.allclose(_pad(tr._ref(group)), want, atol=1e-5)
    start = _pad(tr._logps(group, grad=False)).float()
    assert (start - want).abs().max() > 0.05                             # the starting policy did move
    tr.update([group])
    tr.ref_cache.clear()
    assert torch.allclose(_pad(tr._ref(group)), want, atol=1e-5)         # and training never changes it
