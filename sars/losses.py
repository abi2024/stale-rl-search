"""The four training losses. Each takes one group: m rollouts of one question.

Arguments shared by all:
  logp : (m, T) log-probability of each token under the model being trained
  ref  : (m, T) log-probability of the same tokens under the model that wrote them
  mask : (m, T) 1 for tokens the model wrote (search queries and answers), else 0
  r    : (m,)   reward of each rollout (1 right, 0 wrong)
"""
import math

import torch


def _seq_log_ratio(logp, ref, mask):
    return ((logp - ref) * mask).sum(-1)


def imitation_loss(logp, ref, mask, r, **_):
    """Fine-tune on rewarded rollouts only (reward-filtered behaviour cloning)."""
    keep = (r > 0).float()
    per_seq = -(logp * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return (per_seq * keep).sum() / keep.sum().clamp(min=1)


def grpo_loss(logp, ref, mask, r, clip=0.2, **_):
    """GRPO with a clipped per-token importance ratio against the writing model."""
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    ratio = torch.exp(logp - ref)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    per_seq = (surr * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return -per_seq.mean()


def oapl_loss(logp, ref, mask, r, beta1=1.0, beta2=1e-3, **_):
    """OAPL: regress beta2 * log-ratio onto (reward - soft baseline)."""
    m = r.shape[0]
    v = beta1 * (torch.logsumexp(r / beta1, 0) - math.log(m))
    resid = beta2 * _seq_log_ratio(logp, ref, mask) - (r - v)
    return (resid ** 2).mean()


def ggpo_loss(logp, ref, mask, r, beta=0.01, **_):
    """GGPO: log-mean-exp minus mean of KL-adjusted rewards within the group."""
    m = r.shape[0]
    adj = r - beta * _seq_log_ratio(logp, ref, mask)
    gap = beta * (torch.logsumexp(adj / beta, 0) - math.log(m)) - adj.mean()
    mean_len = mask.sum(-1).mean().clamp(min=1)
    return gap / (beta * mean_len * math.sqrt(max(m - 1, 1)))


LOSSES = {"imit": imitation_loss, "grpo": grpo_loss, "oapl": oapl_loss, "ggpo": ggpo_loss}
