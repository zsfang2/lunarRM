"""Masked dB objectives: average pixels within a band, then average bands."""

import math
import torch
from torch.nn import functional as F


def validate_batch(pred, target, mask, bands):
    if pred.shape != target.shape or pred.shape != mask.shape or pred.ndim != 4 or pred.shape[1] != 1:
        raise ValueError("pred, target and mask must have matching B1HW shapes")
    if mask.dtype != torch.bool or pred.device != target.device or pred.device != mask.device:
        raise ValueError("mask must be boolean and all tensors must share a device")
    if len(bands) != len(pred) or any(b not in ("415", "58") for b in bands):
        raise ValueError("one supported band string is required per item")


def masked_band_loss(pred, target, mask, bands, *, kind="mae", geometric_los=None, nlos_alpha=0.0):
    validate_batch(pred, target, mask, bands)
    if kind not in ("mae", "mse") or not math.isfinite(nlos_alpha) or nlos_alpha < 0:
        raise ValueError("invalid loss kind or NLoS weight")
    if nlos_alpha > 0 and geometric_los is None:
        raise ValueError("geometric LoS is required for NLoS weighting")
    if geometric_los is not None and (geometric_los.shape != mask.shape or
                                     geometric_los.dtype != torch.bool or geometric_los.device != mask.device):
        raise ValueError("geometric LoS must match the boolean mask shape/device")
    counts = mask.flatten(1).sum(1)
    result = {"skipped_items": int((counts == 0).sum()), "valid_pixels": int(counts.sum()),
              "error": None, "loss": None}
    terms, nlos_terms = [], []
    for band in ("415", "58"):
        rows = torch.tensor([b == band for b in bands], device=mask.device, dtype=torch.bool)
        selected = mask & rows[:, None, None, None]
        if not selected.any():
            continue
        # Select before arithmetic: invalid NaN/Inf must not poison gradients.
        error = pred[selected].float() - target[selected].float()
        if not torch.isfinite(error).all():
            raise FloatingPointError("non-finite valid prediction/target")
        values = error.abs() if kind == "mae" else error.square()
        terms.append(values.mean())
        if nlos_alpha > 0:
            nlos = ~geometric_los[selected]
            if nlos.any():
                nlos_terms.append(values[nlos].mean())
    if terms:
        error = torch.stack(terms).mean()
        if nlos_terms:
            error = error + nlos_alpha * torch.stack(nlos_terms).mean()
        if not torch.isfinite(error):
            raise FloatingPointError("non-finite loss reduction")
        result.update(error=error, loss=error / (208 if kind == "mae" else 208**2))
    return result


def gap_neighbors(mask):
    """Valid pixels within Chebyshev distance two of an in-map invalid pixel."""
    return mask & (F.max_pool2d((~mask).float(), 5, stride=1, padding=2) > 0)


def strict_band_mse(pred, target, mask, bands, *, gap_neighbor_weight=1.):
    """Unscaled dB² loss with exactly half weight per valid band population.

    An empty individual item is allowed; an empty entire band skips the update.
    A caller must count consecutive skips and stop sustained lack of progress.
    """
    validate_batch(pred, target, mask, bands)
    if not pred.is_floating_point() or not target.is_floating_point():
        raise ValueError("prediction and target must be floating dB")
    counts = mask.flatten(1).sum(1)
    gap = gap_neighbors(mask) if gap_neighbor_weight != 1 else None
    terms, pixels, missing = [], {}, []
    for band in ("415", "58"):
        rows = torch.tensor([b == band for b in bands], device=mask.device, dtype=torch.bool)
        selected = mask & rows[:, None, None, None]
        pixels[band] = int(selected.sum())
        if pixels[band] == 0:
            missing.append(band)
            continue
        # Index first; invalid values never participate in subtraction/squaring.
        dtype = torch.float64 if pred.dtype == torch.float64 or target.dtype == torch.float64 else torch.float32
        p, t = pred[selected].to(dtype), target[selected].to(dtype)
        if not torch.isfinite(p).all() or not torch.isfinite(t).all():
            raise FloatingPointError("non-finite valid prediction/target")
        squared = (p-t).square()
        if gap is None:
            mean = squared.mean()
        else:
            weights = 1 + (gap_neighbor_weight - 1) * gap[selected].to(dtype)
            mean = (weights * squared).sum() / weights.sum()
        if not torch.isfinite(mean):
            raise FloatingPointError("non-finite raw dB loss reduction")
        terms.append(mean)
    loss = None if missing else .5*terms[0] + .5*terms[1]
    return {"loss": loss, "error": loss, "valid_pixels": int(counts.sum()),
            "skipped_items": int((counts == 0).sum()), "band_valid_pixels": pixels,
            "missing_bands": missing, "skip_reason": "missing_valid_band:" + ",".join(missing) if missing else None}


def check_frequency_pairs(bands, sample_ids, augmentation):
    if (len(bands) % 2 or len(bands) != len(sample_ids) or len(bands) != len(augmentation)
            or any(b != "415" for b in bands[::2]) or any(b != "58" for b in bands[1::2])
            or sample_ids[::2] != sample_ids[1::2]
            or not torch.equal(augmentation[::2], augmentation[1::2])):
        raise ValueError("expected aligned low/high frequency pairs with matching IDs and augmentation")


def signed_edge_mse(error, target, mask, bands):
    """Pool valid horizontal and vertical jump pairs, then average eligible bands."""
    sums = error.new_zeros(len(error))
    counts = torch.zeros(len(error), device=mask.device, dtype=torch.long)
    for axis in (-2, -1):
        n = mask.size(axis) - 1
        adjacent = mask.narrow(axis, 0, n) & mask.narrow(axis, 1, n)
        selected = adjacent & (target.diff(dim=axis).abs() >= 5.)
        sums = sums + torch.where(selected, error.diff(dim=axis), 0.).square().flatten(1).sum(1)
        counts += selected.flatten(1).sum(1)
    terms, eligible = [], []
    for band in ("415", "58"):
        rows = torch.tensor([b == band for b in bands], device=mask.device)
        count = counts[rows].sum()
        terms.append(sums[rows].sum() / count.clamp_min(1))
        eligible.append(count > 0)
    return torch.stack(terms).sum() / torch.stack(eligible).sum().clamp_min(1)


def frequency_training_loss(pred, batch, cfg):
    bands = batch["band"]
    mask = batch["valid_mask"].to(pred.device, non_blocking=True)
    target = batch["training_target_db"].to(pred.device, non_blocking=True)
    if cfg.paired_sampling:
        check_frequency_pairs(bands, batch["sample_id"], batch["augmentation_code"])
    details = strict_band_mse(pred, target, mask, bands, gap_neighbor_weight=cfg.gap_neighbor_weight)
    if details["loss"] is None or not (cfg.edge_loss_weight or cfg.delta_loss_weight):
        return details

    # Mask before differencing, including NaN placeholders and their gradients.
    target = torch.where(mask, target.float(), 0.)
    error = torch.where(mask, pred.float(), 0.) - target
    loss = details["loss"]
    components = {"map_db2": loss.detach()}
    if cfg.edge_loss_weight:
        edge = signed_edge_mse(error, target, mask, bands)
        components["edge_db2"] = edge.detach()
        loss = loss + cfg.edge_loss_weight * edge
    if cfg.delta_loss_weight:
        joint = mask[::2] & mask[1::2]
        delta = (error[1::2] - error[::2])[joint].square().sum() / joint.sum().clamp_min(1)
        components["delta_db2"] = delta.detach()
        loss = loss + cfg.delta_loss_weight * delta
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite weighted frequency objective")
    details.update(loss=loss, components=components)
    return details
