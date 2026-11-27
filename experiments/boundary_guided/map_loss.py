"""Signed finite-difference supervision for a single requested band per output map."""

import torch
from torch.nn import functional as F


JUMP_DB = 5.0
HUBER_DELTA_DB = 5.0
GRADIENT_WEIGHT = 0.05


def balanced_gradient_huber(pred, target, mask):
    """Return band-balanced Huber and separate jump/non-jump diagnostics, in dB².

    B x band x H x W. Pool both axes before normalizing each band and stratum.
    Ignore a missing stratum within a band; if neither band has edges return zero.
    """
    target = torch.where(mask, target.float(), 0.0)
    error = torch.where(mask, pred.float(), 0.0) - target
    sums = error.new_zeros((2, error.shape[1]))
    counts = torch.zeros_like(sums, dtype=torch.long)
    for axis in (-1, -2):
        length = mask.size(axis) - 1
        valid = mask.narrow(axis, 0, length) & mask.narrow(axis, 1, length)
        jump = target.diff(dim=axis).abs() >= JUMP_DB
        diff = error.diff(dim=axis)
        cost = F.huber_loss(diff, torch.zeros_like(diff), reduction="none", delta=HUBER_DELTA_DB)
        jump, ordinary = valid & jump, valid & ~jump
        sums = sums + torch.stack([torch.where(v, cost, 0.0).sum((0, 2, 3)) for v in (jump, ordinary)])
        counts += torch.stack([v.sum((0, 2, 3)) for v in (jump, ordinary)])
    present = counts > 0
    means = sums / counts.clamp_min(1)
    band_loss = means.sum(0) / present.sum(0).clamp_min(1)
    by_stratum = means.detach().sum(1) / present.sum(1).clamp_min(1)
    return band_loss.sum() / present.any(0).sum().clamp_min(1), by_stratum
