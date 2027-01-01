"""Saving the adapter at every evaluation step must not change the run."""
import json
import os

import torch
from peft import get_peft_model_state_dict
from safetensors.torch import load_file

from sars.agent import run_rollouts
from sars.env import SearchEnv, load_questions
from sars.modeling import add_lora
from sars.trainer import build_groups, train_run
from tests.tiny import tiny_data, tiny_model, tiny_tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(tmp_path, name, ckpt_dir):
    tok = tiny_tokenizer()
    env, qs = SearchEnv(tmp_path / "corpus.jsonl"), load_questions(tmp_path / "train.jsonl")
    rs = run_rollouts(tiny_model(tok), tok, env, qs, n_per_q=4, max_new_tokens=8, batch_size=8, seed=1)
    for i, r in enumerate(rs):
        r["reward"] = float(i % 2)
    groups = build_groups(rs, m=4, seed=0)
    torch.manual_seed(0)
    model = add_lora(tiny_model(tok), r=4, targets=["c_attn"])
    states = {}

    def spy(u, mdl):   # the weights right after update u, taken through the refresh hook's view of the model
        states[u] = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(mdl).items()}
        return groups

    path = tmp_path / f"{name}.jsonl"
    curve, best = train_run(model, tok, env, groups, qs, arm="oapl", lr=5e-2, updates=6, groups_per_update=1,
                            ckpt_every=2, seed=0, micro=2, eval_batch=4, loss_kwargs={"length_norm": True},
                            metrics_path=path, max_new_tokens=8, log=lambda *_: None, ckpt_dir=ckpt_dir,
                            refresh_at=(2, 4), refresh_fn=spy)
    final = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
    return [json.loads(x) for x in open(path)], curve, best, final, states


def test_every_evaluation_step_is_saved_and_the_run_is_unchanged(tmp_path):
    tiny_data(tmp_path)
    ckpts = tmp_path / "run" / "checkpoints"
    rows_on, curve_on, best_on, final_on, states = _run(tmp_path, "on", str(ckpts))
    rows_off, curve_off, best_off, final_off, _ = _run(tmp_path, "off", None)
    assert sorted(os.listdir(ckpts)) == ["ckpt_u2", "ckpt_u4", "ckpt_u6"]            # every step but the untrained start
    for name in os.listdir(ckpts):
        assert {"adapter_config.json", "adapter_model.safetensors"} <= set(os.listdir(ckpts / name))
    assert rows_on == rows_off                                                       # every loss and metric, every update
    strip = lambda c: [{k: v for k, v in s.items() if k != "minutes"} for s in c]
    assert strip(curve_on) == strip(curve_off) and strip([best_on]) == strip([best_off])
    assert final_on.keys() == final_off.keys() and all(torch.equal(final_on[k], final_off[k]) for k in final_on)
    for u in (2, 4):                                                                 # each file holds that update's weights
        saved = load_file(str(ckpts / f"ckpt_u{u}" / "adapter_model.safetensors"))
        assert saved.keys() == states[u].keys() and all(torch.equal(saved[k], states[u][k]) for k in saved)
    a, b = (load_file(str(ckpts / f"ckpt_u{u}" / "adapter_model.safetensors")) for u in (2, 6))
    assert any(not torch.equal(a[k], b[k]) for k in a)                               # and they are not copies of one another
    if best_on["update"] > 0:                                                        # selection still returns the best one
        chosen = load_file(str(ckpts / f"ckpt_u{best_on['update']}" / "adapter_model.safetensors"))
        assert all(torch.equal(chosen[k], final_on[k]) for k in chosen)


def test_nothing_is_saved_unless_asked(tmp_path):
    tiny_data(tmp_path)
    _run(tmp_path, "off", None)
    assert not os.path.exists(tmp_path / "run") and not any("ckpt" in n for n in os.listdir(tmp_path))


def test_the_training_script_offers_the_option_and_keeps_it_off_by_default():
    text = open(os.path.join(ROOT, "scripts", "train.py")).read()
    assert '"--save_all_ckpts", action="store_true"' in text
    assert 'ckpt_dir=os.path.join(a.out, "checkpoints") if a.save_all_ckpts else None' in text
