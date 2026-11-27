"""Train a boundary locator or its single-frequency map regressor."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data.features import BAND_FREQUENCIES_HZ
from data.normalization import FrozenNormalization
from training.checkpoint import atomic_save
from training.config import resolve_config
from training.provenance import code_identity
from .map_loss import GRADIENT_WEIGHT, HUBER_DELTA_DB, JUMP_DB, balanced_gradient_huber
from .network import Locator, MapRegressor, edge_labels, geometry
from .scenes import Scenes


CONFIG = Path(__file__).resolve().parents[1] / "single_frequency" / "config.json"
ROOT = "runs/boundary_guided/seed42"
FREQUENCIES = (BAND_FREQUENCIES_HZ["415"], BAND_FREQUENCIES_HZ["58"])


def frozen_models(root, variant, device):
    models, dependencies = {}, {}
    for phase in ("full", "fold0", "fold1"):
        state = torch.load(root / variant / phase / "best.pt", weights_only=True, map_location="cpu")
        if state["phase"] != phase or state["variant"] != variant:
            raise ValueError("wrong locator checkpoint")
        model = Locator(variant)
        model.load_state_dict(state["model"])
        models[phase] = model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        dependencies[phase] = (state["epoch"], state["metrics"], state["identity"])
    return models, dependencies


@torch.no_grad()
def boundary_condition(models, common, angle, fold, training):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not training:
            return models["full"].probabilities(common, angle)
        condition = common.new_empty(len(common), 2, *common.shape[-2:])
        for i in (0, 1):
            selected = fold == i
            if selected.any():
                condition[selected] = models[f"fold{i}"].probabilities(common[selected], angle[selected])
        return condition


class EdgeAP:
    """Exact ranked AP for the bfloat16 inference logits, pooling both axes."""
    def __init__(self):
        self.hist = np.zeros((3, 65536), dtype=np.int64)

    def add(self, logits, labels, valid):
        if logits.dtype != torch.bfloat16 or not torch.isfinite(logits).all():
            raise ValueError("expected finite bfloat16 validation logits")
        raw = logits.masked_fill(logits == 0, 0).contiguous().view(torch.int16).int()
        # Ascending numeric order, including negative logits.
        order = torch.where(raw < 0, -raw - 1, raw + 32768)
        keys = order[valid].cpu().numpy()
        self.hist[0] += np.bincount(keys, minlength=65536)
        for band in range(2):
            positive = labels[:, band][valid].cpu().numpy()
            self.hist[band + 1] += np.bincount(keys[positive], minlength=65536)

    def metrics(self):
        counts, low, high = self.hist[:, ::-1]
        result = {}
        for name, pos in zip(("ap415", "ap5775"), (low, high)):
            if not pos.sum():
                raise ValueError("no positive validation edges")
            precision = pos.cumsum() / np.maximum(1, counts.cumsum())
            result[name] = float((pos * precision).sum() / pos.sum())
        return {**result, "mean_ap": sum(result.values()) / 2}


def epoch_pass(model, loader, norm, device, *, optimizer=None, locators=None, epoch=1, signed_gradient=False):
    training = optimizer is not None
    model.train(training)
    ap = EdgeAP() if not training and locators is None else None
    sums = torch.zeros(2, 2, device=device, dtype=torch.float64)
    total_loss, updates = 0., 0
    components = torch.zeros(4, device=device, dtype=torch.float64) if signed_gradient and training else None
    start = time.monotonic()
    for step, batch in enumerate(loader, 1):
        dem, tx, clearance, target, mask, fold = (v.to(device, non_blocking=True) for v in batch)
        common, angle, distance = geometry(dem, tx, clearance, norm)
        target = target.float()
        with torch.set_grad_enabled(training):
            if locators is None:
                labels, valid = edge_labels(target, mask)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(common, angle)
                if training:
                    if not valid.any():
                        continue
                    loss = F.binary_cross_entropy_with_logits(logits[valid].float(), labels.float().mean(1)[valid])
                else:
                    ap.add(logits, labels, valid)
            else:
                prior = boundary_condition(locators, common, angle, fold, training)
                # Batch two independently conditioned single-band requests per scene.
                freq = common.new_tensor(FREQUENCIES).repeat(len(common))
                inputs = [a.repeat_interleave(2, dim=0) for a in (common, distance, prior)]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=training):
                    pred = model(*inputs, freq).reshape_as(target)
                err = (pred - torch.where(mask, target, pred.detach())).square()
                count = mask.sum((0, 2, 3))
                if training:
                    if (count == 0).any():
                        continue
                    loss = (err.sum((0, 2, 3)) / count).mean()
                    if signed_gradient:
                        gradient, by_stratum = balanced_gradient_huber(pred, target, mask)
                        components += torch.stack((loss.detach(), gradient.detach(), *by_stratum))
                        loss = loss + GRADIENT_WEIGHT * gradient
                else:
                    sums[0] += err.sum((0, 2, 3), dtype=torch.float64)
                    sums[1] += count
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                updates += 1
                if step == 1 or step % 50 == 0:
                    detail = (f" map_mse={components[0].item() / updates:.5f}"
                              f" gradient_huber={components[1].item() / updates:.5f}"
                              if components is not None else "")
                    print(f"epoch={epoch} step={step}/{len(loader)} loss={loss.item():.5f} "
                          f"elapsed_s={time.monotonic()-start:.1f}{detail}", flush=True)
    if training:
        if not updates:
            raise ValueError("no supervised training updates")
        row = {"train_loss": total_loss / updates, "updates": updates}
        if components is not None:
            keys = ("train_map_mse", "train_gradient_huber", "train_jump_huber", "train_ordinary_huber")
            row.update(zip(keys, (components / updates).tolist()))
        return row
    if ap is not None:
        return ap.metrics()
    rmse = (sums[0] / sums[1]).sqrt().tolist()
    return {"rmse415": rmse[0], "rmse5775": rmse[1], "mean_rmse": sum(rmse) / 2}


def write_history(directory, history):
    tmp = directory / "metrics.csv.tmp"
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, directory / "metrics.csv")


def train(args):
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG, overrides={"device": args.device})
    torch.manual_seed(cfg.seed)
    directory = args.root / args.variant / args.phase
    directory.mkdir(parents=True, exist_ok=True)
    fold = {"fold0": 0, "fold1": 1}.get(args.phase)
    trainset = Scenes(cfg, "train", exclude_fold=fold)
    valset = Scenes(cfg, "val")
    normalization = FrozenNormalization.from_file(cfg.normalization_file)
    for ds in (trainset, valset):
        normalization.validate_dataset(ds.source)
    artifact = normalization.to_dict()
    norm = {k: artifact[k] for k in ("statistics", "path_statistics", "geometry_config")}
    locators, dependencies = None, {}
    signed_gradient = args.phase == "map_signed_grad"
    if args.phase == "map" or signed_gradient:
        model = MapRegressor(cfg)
        locators, dependencies = frozen_models(args.root, args.variant, args.device)
        metric = "mean_rmse"
    else:
        model = Locator(args.variant)
        metric = "mean_ap"
    model.to(args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)
    code = code_identity()
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (Path(__file__), Path(__file__).with_name("network.py"), Path(__file__).with_name("scenes.py"))}
    signature = {"variant": args.variant, "phase": args.phase, "configuration": cfg.to_dict(),
                 "normalization": normalization.identity, "train_rows": trainset.indices,
                 "train_folds": trainset.folds, "train_identity": trainset.source.supervision_identity,
                 "val_identity": valset.source.supervision_identity, "val_inputs": valset.source.input_identity,
                 "source": source, "model_source": code["source_sha256"], "dependencies": dependencies}
    if signed_gradient:
        source["map_loss.py"] = hashlib.sha256(Path(__file__).with_name("map_loss.py").read_bytes()).hexdigest()
        signature["objective"] = dict(name="balanced_signed_gradient_huber", jump_db=JUMP_DB,
                                      huber_delta_db=HUBER_DELTA_DB, gradient_weight=GRADIENT_WEIGHT)
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    best_epoch, history = 0, []
    best = math.inf if locators else -math.inf
    def save_best(metrics):
        atomic_save({"phase": args.phase, "variant": args.variant, "epoch": best_epoch, "metrics": metrics,
                     "model": model.state_dict(), "identity": identity, "normalization": norm,
                     "locator": dependencies.get("full")}, directory / "best.pt")

    if (directory / "last.pt").exists():
        state = torch.load(directory / "last.pt", weights_only=True, map_location="cpu")
        if state["identity"] != identity:
            raise ValueError("resume settings, source, data or upstream checkpoints changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, best_epoch, history = state["best"], state["best_epoch"], state["history"]
        del state
        write_history(directory, history)
        if best_epoch == len(history):
            save_best(history[-1])
    else:
        (directory / "config.json").write_text(json.dumps(
            {**signature, "identity": identity, "commit": code["commit"], "git_status": code["status"],
             "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", args.device), "selector": metric},
            indent=2) + "\n")
    batch = cfg.batch_size // 2
    loader_kwargs = dict(batch_size=batch, num_workers=cfg.num_workers, pin_memory=True)
    generator = torch.Generator()
    train_loader = DataLoader(trainset, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(valset, shuffle=False, **loader_kwargs)
    print(f"variant={args.variant} phase={args.phase} train_scenes={len(trainset)} val_scenes={len(valset)} "
          f"pairs_per_batch={batch} max_epochs={cfg.epochs} patience={cfg.early_stopping_patience} "
          f"selector={metric} resume_epoch={len(history)}", flush=True)
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        if len(history) - best_epoch >= cfg.early_stopping_patience:
            break
        generator.manual_seed(cfg.seed + epoch)
        trainset.epoch = epoch
        start = time.monotonic()
        result = epoch_pass(model, train_loader, norm, args.device, optimizer=optimizer, locators=locators,
                            epoch=epoch, signed_gradient=signed_gradient)
        result.update(epoch_pass(model, val_loader, norm, args.device, locators=locators, epoch=epoch))
        value = result[metric]
        if not math.isfinite(value):
            raise FloatingPointError("non-finite validation metric")
        improved = value < best if locators else value > best
        if improved:
            best, best_epoch = value, epoch
        row = {"epoch": epoch, **result, "best_epoch": best_epoch, "lr": optimizer.param_groups[0]["lr"],
               "seconds": time.monotonic() - start}
        history.append(row)
        scheduler.step()
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "history": history, "best": best, "best_epoch": best_epoch},
                    directory / "last.pt")
        if improved:
            save_best(row)
        write_history(directory, history)
        print(json.dumps(row), flush=True)
    print(f"completed phase={args.phase} best_epoch={best_epoch} {metric}={best:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(ROOT))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--variant", required=True, choices=("base", "angle"))
    parser.add_argument("--phase", required=True, choices=("full", "fold0", "fold1", "map", "map_signed_grad"))
    train(parser.parse_args())
