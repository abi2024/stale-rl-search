"""The refresh cycle: free the card, let something else write new attempts, take the card back."""
import hashlib
import json

import torch
from peft import get_peft_model_state_dict

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.refresh import make_refresh_fn, reclaim_card, release_card
from sars.trainer import Trainer, build_groups
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer


def _setup(tmp_path):
    tiny_data(tmp_path)
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    rs = run_rollouts(tiny_model(tok), tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    return tok, rs


def _state(model):
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def _two_updates(tok, groups, cycle):
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    tr = Trainer(model, tok, "oapl", lr=1e-2, micro=2, loss_kwargs={"length_norm": True})
    first = tr.update(groups[:1])
    if cycle:
        reclaim_card(model, release_card(model))
    return first, tr.update(groups[:1]), _state(model)


def test_release_and_reclaim_do_not_change_the_next_update(tmp_path):
    tok, rs = _setup(tmp_path)
    groups = build_groups(rs, m=4, seed=0)
    a1, a2, a = _two_updates(tok, groups, cycle=False)
    b1, b2, b = _two_updates(tok, groups, cycle=True)
    assert (a1, a2) == (b1, b2)
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_refresh_fn_saves_the_writer_frees_the_card_and_returns_groups_built_from_new_attempts(tmp_path):
    tok, rs = _setup(tmp_path)
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    events = []

    def generate(adapter_dir, name, update=None):
        events.append(("generate", name, update, (adapter_dir / "adapter_model.safetensors").exists()))
        return [dict(r, tag="new") for r in rs]

    fn = make_refresh_fn(tmp_path / "run", generate, m=4, seed=0, mode="stratified",
                         release=lambda m: events.append(("release",)) or "dev",
                         reclaim=lambda m, d: events.append(("reclaim", d)))
    groups = fn(120, model)
    assert events == [("release",), ("generate", "refresh_u120", 120, True), ("reclaim", "dev")]
    assert groups and all(r["tag"] == "new" for g in groups for r in g)
    assert groups == build_groups([dict(r, tag="new") for r in rs], m=4, seed=0, mode="stratified")
    rec = json.loads((tmp_path / "run" / "refresh_u120" / "refresh.json").read_text())
    weights = (tmp_path / "run" / "refresh_u120" / "adapter_model.safetensors").read_bytes()
    assert rec["update"] == 120 and rec["adapter_name"] == "refresh_u120" and rec["n_attempts"] == len(rs)
    assert rec["adapter_sha256"] == hashlib.sha256(weights).hexdigest() and rec["n_groups"] == len(groups)


def test_refresh_fn_takes_the_card_back_even_when_generation_fails(tmp_path):
    tok, rs = _setup(tmp_path)
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    events = []

    def generate(adapter_dir, name, update=None):
        raise RuntimeError("server died")

    fn = make_refresh_fn(tmp_path / "run", generate, m=4, seed=0,
                         release=lambda m: events.append("release") or "dev",
                         reclaim=lambda m, d: events.append("reclaim"))
    try:
        fn(120, model)
        raise AssertionError("expected the failure to surface")
    except RuntimeError as e:
        assert "server died" in str(e)
    assert events == ["release", "reclaim"]
