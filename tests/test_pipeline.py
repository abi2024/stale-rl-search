"""End-to-end run on CPU: rollouts -> groups -> two updates per arm -> evaluation."""
import torch

from sars.agent import PromptFormat, run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.trainer import Trainer, _mask, _pad, build_groups, evaluate, train_run
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer


def _setup(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env = SearchEnv(tmp_path / "corpus.jsonl")
    qs = load_questions(tmp_path / "train.jsonl")
    return tok, env, qs


def test_prompt_separators_come_from_the_chat_template():
    fmt = PromptFormat(tiny_tokenizer())
    assert fmt.sep_before_obs == "<|im_end|>\n<|im_start|>user\n"
    assert fmt.sep_after_obs == "<|im_end|>\n<|im_start|>assistant\n"


def test_rollout_spans_cover_exactly_the_model_written_tokens(tmp_path):
    tok, env, qs = _setup(tmp_path)
    model = tiny_model(tok)
    rs = run_rollouts(model, tok, env, qs, n_per_q=2, max_new_tokens=8, batch_size=4)
    assert len(rs) == 8
    fmt = PromptFormat(tok)
    for r in rs:
        start = len(fmt.start_ids(next(q.question for q in qs if q.qid == r["qid"])))
        assert r["spans"][0][0] == start
        assert all(0 < s < e <= len(r["ids"]) for s, e in r["spans"])
        assert r["reward"] in (0.0, 1.0)


def test_training_and_evaluation_run_for_every_arm(tmp_path):
    tok, env, qs = _setup(tmp_path)
    for arm in ("imit", "grpo", "oapl", "ggpo"):
        model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
        rs = run_rollouts(model, tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
        for i, r in enumerate(rs):
            r["reward"] = float(i % 2)  # fabricate mixed outcomes; the random model never answers correctly
        groups = build_groups(rs, m=4, seed=0)
        assert len(groups) == 4 and all(0 < sum(g["reward"] for g in grp) < 4 for grp in groups)
        # At initialization the adapter is a no-op, so the model equals the writing model.
        tr = Trainer(model, tok, arm, lr=1e-2, micro=2)
        ref = _pad(tr._ref(groups[0]))
        cur = _pad(tr._logps(groups[0], grad=False)).float()
        assert torch.allclose(ref, cur, atol=1e-5)
        before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        curve, best = train_run(model, tok, env, groups, qs, arm=arm, lr=1e-2, updates=2, groups_per_update=2,
                                ckpt_every=1, seed=0, micro=2, eval_batch=4, log=lambda *_: None)
        assert len(curve) == 3 and all(torch.isfinite(torch.tensor(c["em"])) for c in curve)
        moved = any(not torch.equal(p, before[n]) for n, p in model.named_parameters() if p.requires_grad)
        assert moved or best["update"] == 0
        summary, per_q = evaluate(model, tok, env, qs, batch_size=4)
        assert summary["n"] == 4 and len(per_q) == 4


def test_two_pass_gradient_equals_direct_gradient(tmp_path):
    """The memory-saving two-pass update must give the same gradient as differentiating the loss directly."""
    from sars.losses import LOSSES
    from sars.trainer import _token_logps

    tok, env, qs = _setup(tmp_path)
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    for p in model.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=0.05)  # move off the no-op initialization
    rs = run_rollouts(model, tok, env, qs[:1], n_per_q=4, max_new_tokens=8, batch_size=4, seed=3)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    group = build_groups(rs, m=4, seed=0)[0]
    for arm in ("grpo", "oapl", "ggpo", "imit"):
        tr = Trainer(model, tok, arm, lr=1e-3, micro=2)
        model.zero_grad()
        tr.group_step(group, 1.0)
        two_pass = torch.cat([p.grad.flatten() for p in tr.params])
        model.zero_grad()
        ref = _pad(tr._ref(group))
        mask = _pad(_mask(group, 2048))
        r = torch.tensor([g["reward"] for g in group])
        logp = _pad(_token_logps(model, group, tr.pad_id, 2048)).float()
        LOSSES[arm](logp, ref, mask, r).backward()
        direct = torch.cat([p.grad.flatten() for p in tr.params])
        assert torch.allclose(two_pass, direct, rtol=1e-3, atol=1e-7), arm
