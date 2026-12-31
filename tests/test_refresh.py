"""After a refresh, the reference is the adapter that wrote the new attempts, and no old cached value survives."""
import torch
from peft import get_peft_model_state_dict

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.trainer import Trainer, _pad, build_groups
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer


def _setup(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    rs = run_rollouts(tiny_model(tok), tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    return tok, build_groups(rs, m=4, seed=0)


def _moved_lora(tok, std):
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    torch.manual_seed(int(std * 1000))
    for p in model.parameters():
        if p.requires_grad:
            torch.nn.init.normal_(p, std=std)
    return model


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def test_reference_after_set_rollout_policy_is_the_writing_adapter(tmp_path):
    tok, groups = _setup(tmp_path)
    group = groups[0]
    writer = _moved_lora(tok, 0.2)
    want = _pad(Trainer(writer, tok, "oapl", lr=1e-3)._logps(group, grad=False)).float()
    current = _moved_lora(tok, 0.3)                                    # training has moved on from the writer
    tr = Trainer(current, tok, "oapl", lr=1e-3)
    untrained = _pad(tr._ref(group)).float()
    tr.set_rollout_policy(_state(writer))
    got = _pad(tr._ref(group)).float()
    assert torch.allclose(got, want, atol=1e-5)
    assert (got - untrained).abs().max() > 0.05                        # not the untrained model
    assert (got - _pad(tr._logps(group, grad=False)).float()).abs().max() > 0.05   # not the current adapter


def test_set_rollout_policy_empties_the_reference_cache(tmp_path):
    """New attempts reuse list positions; a cached value from an old attempt must not be served for them."""
    tok, groups = _setup(tmp_path)
    old, new = groups[0], [dict(r) for r in groups[1]]
    for r_new, r_old in zip(new, old):
        r_new["_idx"] = r_old["_idx"]                                  # same positions, different attempts
    writer = _moved_lora(tok, 0.2)
    tr = Trainer(_moved_lora(tok, 0.3), tok, "oapl", lr=1e-3)
    tr._ref(old)
    assert tr.ref_cache
    tr.set_rollout_policy(_state(writer))
    assert not tr.ref_cache
    want = _pad(Trainer(writer, tok, "oapl", lr=1e-3)._logps(new, grad=False)).float()
    assert torch.allclose(_pad(tr._ref(new)).float(), want, atol=1e-5)


def test_computing_the_reference_leaves_the_training_adapter_unchanged(tmp_path):
    tok, groups = _setup(tmp_path)
    tr = Trainer(_moved_lora(tok, 0.3), tok, "oapl", lr=1e-3)
    before = _state(tr.model)
    tr.set_rollout_policy(_state(_moved_lora(tok, 0.2)))
    tr._ref(groups[0])
    after = _state(tr.model)
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    assert all(p.requires_grad for p in tr.params)


def test_train_run_swaps_in_refreshed_groups_and_names_their_writer(tmp_path, monkeypatch):
    from sars.trainer import train_run
    tok, groups = _setup(tmp_path)
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    old, new = groups[:1], [[dict(r, tag="new") for r in g] for g in groups[1:2]]
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    seen, calls, policies = [], [], []

    def refresh_fn(u, m):
        calls.append((u, _state(m)))
        return new

    real_update, real_set = Trainer.update, Trainer.set_rollout_policy
    monkeypatch.setattr(Trainer, "update",
                        lambda self, batch: (seen.append({r.get("tag", "old") for g in batch for r in g}),
                                             real_update(self, batch))[1])
    monkeypatch.setattr(Trainer, "set_rollout_policy",
                        lambda self, state: (policies.append(state), real_set(self, state))[1])
    train_run(model, tok, env, old, qs, arm="oapl", lr=1e-2, updates=4, groups_per_update=1, ckpt_every=4, seed=0,
              micro=2, eval_batch=4, log=lambda *_: None, max_new_tokens=8, loss_kwargs={"length_norm": True},
              refresh_at=(2,), refresh_fn=refresh_fn)
    assert [u for u, _ in calls] == [2]                                # called once, after update 2
    assert seen == [{"old"}, {"old"}, {"new"}, {"new"}]                # old attempts are replaced, not mixed in
    writer = calls[0][1]
    assert len(policies) == 1 and all(torch.equal(policies[0][k], writer[k]) for k in writer)
    after = _state(model)
    assert any(not torch.equal(writer[k], after[k]) for k in writer)   # the saved writer is a copy, not a live view
