"""The four training losses. Each takes one group: m rollouts of one question.

Arguments shared by all:
  logp : (m, T) log-probability of each token under the model being trained
  ref  : (m, T) log-probability of the same tokens under the model that wrote them
  mask : (m, T) 1 for tokens the model wrote (search queries and answers), else 0
  r    : (m,)   reward of each rollout (1 right, 0 wrong)
"""
import math

import torch


def _seq_log_ratio(logp, ref, mask, length_norm=False):
    s = ((logp - ref) * mask).sum(-1)
    if length_norm:
        s = s / mask.sum(-1).clamp(min=1)
    return s


def _k2_kl_per_seq(logp, ref, mask):
    """Half the squared log-ratio per rollout, averaged over model-written tokens.

    Used as the KL penalty on frozen data. The k3 form contains exp(ref - logp), which explodes on
    rollouts the current policy did not write; here the gradient is below 20 per token, and exactly zero
    once a token's log-ratio is at or beyond +-20 (the clamp)."""
    d = (logp - ref).clamp(min=-20.0, max=20.0)
    return (0.5 * (d ** 2) * mask).sum(-1) / mask.sum(-1).clamp(min=1)


def _k3_kl_per_seq(logp, ref, mask):
    """Schulman's k3 estimate of KL(old || new) per rollout, averaged over model-written tokens."""
    lr_k3 = (ref - logp).clamp(min=-20.0, max=20.0)
    return ((torch.exp(lr_k3) - lr_k3 - 1.0) * mask).sum(-1) / mask.sum(-1).clamp(min=1)


def imitation_loss(logp, ref, mask, r, **_):
    """Fine-tune on rewarded rollouts only (reward-filtered behaviour cloning)."""
    keep = (r > 0).float()
    per_seq = -(logp * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    return (per_seq * keep).sum() / keep.sum().clamp(min=1)


def grpo_loss(logp, ref, mask, r, clip=0.2, clip_high=None, kl_coef=0.0, **_):
    """GRPO with a clipped per-token importance ratio against the writing model.

    clip_high=None keeps the v1 range [1 - clip, 1 + clip]. The log-ratio is clamped to [-20, 20]
    before exp so the ratio can never overflow.
    """
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    hi = (1 + clip) if clip_high is None else clip_high
    log_ratio = (logp - ref).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    a = adv[:, None]
    surr = torch.minimum(ratio * a, ratio.clamp(1 - clip, hi) * a)
    per_seq = (surr * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    loss = -per_seq.mean()
    if kl_coef > 0:
        loss = loss + kl_coef * _k2_kl_per_seq(logp, ref, mask).mean()
    return loss


def tis_grpo_loss(logp, ref, mask, r, tis_cap=2.0, kl_coef=0.0, **_):
    """GRPO with truncated importance sampling: a detached weight min(ratio, tis_cap) on the
    policy-gradient term. Unlike the clipped form, the gradient never switches off."""
    adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    w = torch.exp((logp - ref).detach().clamp(max=math.log(tis_cap)))
    per_seq = (w * logp * adv[:, None] * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    loss = -per_seq.mean()
    if kl_coef > 0:
        loss = loss + kl_coef * _k2_kl_per_seq(logp, ref, mask).mean()
    return loss


def oapl_loss(logp, ref, mask, r, beta1=1.0, beta2=1e-3, length_norm=False, **_):
    """OAPL: regress beta2 * log-ratio onto (reward - soft baseline).

    length_norm=True uses the mean per-token log-ratio instead of the sequence sum (a v2 variant,
    not the published form)."""
    m = r.shape[0]
    v = beta1 * (torch.logsumexp(r / beta1, 0) - math.log(m))
    resid = beta2 * _seq_log_ratio(logp, ref, mask, length_norm=length_norm) - (r - v)
    return (resid ** 2).mean()


def ggpo_loss(logp, ref, mask, r, beta=0.01, length_norm=False, **_):
    """GGPO: log-mean-exp minus mean of KL-adjusted rewards within the group.

    length_norm=False (v1): sequence-sum log-ratio, loss divided by beta * mean_len * sqrt(m - 1).
    length_norm=True: per-token-mean log-ratio, loss divided by beta * sqrt(m - 1) only, because
    the 1 / n_i is already inside the log-ratio."""
    m = r.shape[0]
    adj = r - beta * _seq_log_ratio(logp, ref, mask, length_norm=length_norm)
    gap = beta * (torch.logsumexp(adj / beta, 0) - math.log(m)) - adj.mean()
    if length_norm:
        return gap / (beta * math.sqrt(max(m - 1, 1)))
    mean_len = mask.sum(-1).mean().clamp(min=1)
    return gap / (beta * mean_len * math.sqrt(max(m - 1, 1)))


LOSSES = {"imit": imitation_loss, "grpo": grpo_loss, "tis_grpo": tis_grpo_loss, "oapl": oapl_loss, "ggpo": ggpo_loss}
