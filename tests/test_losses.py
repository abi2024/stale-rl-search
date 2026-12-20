"""Each loss must reproduce the hand-computed numbers of the four-answer toy case.

Toy case: answers A, B right (reward 1); C, D wrong (reward 0). The current model
is 1.5x, 1.3x, 0.9x and 1.1x as likely to write them as the model that wrote them.
"push" = how strongly the update raises (+) or lowers (-) an answer's log-probability.
"""
import math

import torch

from sars.losses import ggpo_loss, grpo_loss, imitation_loss, oapl_loss

R = torch.tensor([1.0, 1.0, 0.0, 0.0])
FACTORS = torch.tensor([1.5, 1.3, 0.9, 1.1])


def _grad(loss_fn, factors, **kw):
    logp = torch.log(factors).reshape(4, 1).clone().requires_grad_()
    ref = torch.zeros(4, 1)
    mask = torch.ones(4, 1)
    loss = loss_fn(logp, ref, mask, R, **kw)
    (g,) = torch.autograd.grad(loss, logp)
    return g.squeeze(1)


def test_grpo_silences_right_answers_outside_clip_range():
    push = -4 * _grad(grpo_loss, FACTORS)
    assert torch.allclose(push, torch.tensor([0.0, 0.0, -0.9, -1.1]), atol=1e-4)


def test_oapl_baseline_and_targets():
    v = math.log((2 * math.e + 2) / 4)
    assert abs(v - 0.62) < 0.005
    beta2 = 1e-3
    push = -_grad(oapl_loss, FACTORS) * 4 / (2 * beta2)
    assert torch.allclose(push, torch.tensor([0.38, 0.38, -0.62, -0.62]), atol=5e-3)


def test_oapl_ignores_the_factors():
    a = _grad(oapl_loss, FACTORS)
    b = _grad(oapl_loss, torch.ones(4))
    assert torch.allclose(a, b, rtol=5e-3)


def test_ggpo_share_minus_equal_share():
    push = -_grad(ggpo_loss, torch.ones(4)) * math.sqrt(3)
    assert torch.allclose(push, torch.tensor([0.25, 0.25, -0.25, -0.25]), atol=1e-4)


def test_ggpo_is_zero_when_adjusted_rewards_are_equal():
    logp = torch.zeros(4, 1)
    loss = ggpo_loss(logp, torch.zeros(4, 1), torch.ones(4, 1), torch.ones(4))
    assert abs(float(loss)) < 1e-6


def test_imitation_only_uses_rewarded_rollouts():
    g = _grad(imitation_loss, FACTORS)
    assert torch.allclose(g, torch.tensor([-0.5, -0.5, 0.0, 0.0]), atol=1e-6)
