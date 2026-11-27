"""Train the two-stage single-frequency model and the matched hard-floor control."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from experiments.boundary_guided.train import CONFIG, write_history
from training.checkpoint import atomic_save
from training.config import resolve_config
from training.provenance import code_identity
from .model import AttenuationMap, DEEP_DB, DeepLocator, FREQUENCIES, SingleFrequencyMap, make_requests
from .scenes import AttenuationScenes, partition, source_for


MAP_PHASES = ("corrected", "fixed")
PHASES = ("full", "fold0", "fold1", *MAP_PHASES)
ROOT = Path("runs/deep_attenuation/seed42")
BANDS = ("415", "5775")


def locator_logits(model, features):
    with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=features.is_cuda):
        return model(features.contiguous(memory_format=torch.channels_last))


@torch.no_grad()
def condition(models, features, fold, fitting):
    if not fitting:
        return locator_logits(models["full"], features).float().sigmoid()
    fold = fold.repeat_interleave(2)
    if ((fold < 0) | (fold > 1)).any():
        raise ValueError("OOF map training received a non-fitting terrain")
    probability = features.new_empty(len(fold), 1, *features.shape[-2:])
    for i in (0, 1):
        take = fold == i
        if take.any():
            probability[take] = locator_logits(models[f"fold{i}"], features[take]).float().sigmoid()
    return probability


def bin_scores(hist, band, logits, label, mask):
    # One ranking bin per distinct bfloat16 number, ties share a threshold.
    raw = logits.to(torch.bfloat16).masked_fill(logits == 0, 0).contiguous().view(torch.int16).int()
    keys = torch.where(raw < 0, -raw - 1, raw + 32768)[mask].cpu().numpy()
    pos = label[mask].cpu().numpy()
    hist[band, 0] += np.bincount(keys, minlength=65536)
    hist[band, 1] += np.bincount(keys[pos], minlength=65536)


def ratio(a, b):
    return float(a / b) if b else None


def epoch_pass(model, loader, dev, physical, *, optimizer=None, locators=None, epoch=1):
    fitting = optimizer is not None
    model.train(fitting)
    hist = np.zeros((2, 2, 65536), np.int64) if locators is None and not fitting else None
    sums = torch.zeros((2, 7), device=dev, dtype=torch.float64)
    overall, updates, start = 0., 0, monotonic()
    for step, batch in enumerate(loader, 1):
        dem, tx, profiles, target, mask, folds = (v.to(dev, non_blocking=True) for v in batch)
        freq = dem.new_tensor(FREQUENCIES).expand(len(dem), 2)
        req = make_requests(dem, tx, profiles, freq, physical)
        target, valid = target.flatten(0, 1)[:, None].float(), mask.flatten(0, 1)[:, None]
        label = target - req.reference_pl >= DEEP_DB
        ordinary = (target - req.fspl < 3.) & valid
        with torch.set_grad_enabled(fitting):
            if locators is None:
                logits = locator_logits(model, req.features)
                element = F.binary_cross_entropy_with_logits(logits.float(), label.float(), reduction="none")
            else:
                p = condition(locators, req.features, folds, fitting)
                with torch.autocast(dem.device.type, dtype=torch.bfloat16, enabled=dem.is_cuda and fitting):
                    pred = model(req, p)
                err = pred - torch.where(valid, target, pred.detach())
                element = err.square()
            if fitting:
                count = valid.reshape(len(dem), 2, -1).sum((0, 2))
                if not count.any():
                    continue
                losses = element.masked_fill(~valid, 0.).reshape(len(dem), 2, -1).sum((0, 2))
                loss = (losses[count > 0] / count[count > 0]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at {epoch}/{step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                updates += 1
                overall += loss.item()
                if step == 1 or step % 50 == 0:
                    print(f"epoch={epoch} step={step}/{len(loader)} loss={loss.item():.5f} elapsed_s={monotonic()-start:.1f}", flush=True)
            else:
                for i in range(2):
                    sl = slice(i, None, 2)
                    vi, oi = valid[sl], ordinary[sl]
                    sums[i, 0] += vi.sum()
                    sums[i, 1] += oi.sum()
                    if locators is None:
                        bin_scores(hist, i, logits[sl], label[sl], vi)
                        probability = logits[sl].float().sigmoid()
                        sums[i, 2] += ((probability >= .5) & oi).sum()
                        sums[i, 3] += ((probability - label[sl].float()).square() * vi).sum(dtype=torch.float64)
                    else:
                        sums[i, 2] += ((pred[sl] - req.fspl[sl] >= DEEP_DB) & oi).sum()
                        sums[i, 3] += element[sl].sum(dtype=torch.float64)
                        deep = (target[sl] - req.fspl[sl] >= DEEP_DB) & req.narrow[sl] & vi
                        sums[i, 4] += deep.sum()
                        sums[i, 5] += err[sl].masked_fill(~deep, 0).sum(dtype=torch.float64)
                        sums[i, 6] += element[sl].masked_fill(~deep, 0).sum(dtype=torch.float64)
    if fitting:
        if not updates:
            raise ValueError("no valid training pixels")
        return dict(train_loss=overall / updates, updates=updates)
    result = {}
    for i, (band, row) in enumerate(zip(BANDS, sums.tolist())):
        total, ordinary, fp, value, deep, bias, deep_sse = row
        if not total:
            raise ValueError(f"no valid {band} MHz evaluation pixels")
        result.update({f"pixels{band}": int(total), f"ordinary_n{band}": int(ordinary),
                       f"ordinary_fpr{band}": ratio(fp, ordinary)})
        if hist is not None:
            counts, pos = hist[i, :, ::-1]
            precision = pos.cumsum() / counts.cumsum().clip(min=1)
            if not pos.sum():
                raise ValueError(f"no deep positives for AP at {band} MHz")
            result.update({f"ap{band}": float((pos * precision).sum() / pos.sum()),
                           f"prevalence{band}": float(pos.sum()/total), f"brier{band}": value/total})
        else:
            result.update({f"rmse{band}": math.sqrt(value/total), f"narrow_deep_n{band}": int(deep),
                           f"narrow_deep_bias{band}": ratio(bias, deep),
                           f"narrow_deep_rmse{band}": math.sqrt(deep_sse/deep) if deep else None})
    metric = "ap" if hist is not None else "rmse"
    result["mean_"+metric] = sum(result[metric+b] for b in BANDS)/2
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_locators(root, device, split_id):
    models, dependencies = {}, {}
    for phase in PHASES[:3]:
        path = root / phase / "best.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["phase"] != phase or state["split_identity"] != split_id:
            raise ValueError(f"unmatched locator checkpoint {path}")
        model = DeepLocator()
        model.load_state_dict(state["model"])
        models[phase] = model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        fingerprint = hashlib.sha256()
        for name, tensor in model.state_dict().items():
            fingerprint.update(name.encode())
            fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        dependencies[phase] = dict(identity=state["identity"], epoch=state["epoch"],
                                   weights_sha256=fingerprint.hexdigest())
    return models, dependencies


def train(args):
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG)
    torch.manual_seed(cfg.seed)
    src = source_for(cfg, "train")
    folds = partition(src.rows, cfg.seed)
    split_id = hashlib.sha256(json.dumps(folds, sort_keys=True).encode()).hexdigest()
    keep = {"fold0": (1,), "fold1": (0,)}.get(args.phase, (0, 1))
    fit = AttenuationScenes(src, folds, keep, cfg.seed, augment=True)
    development = AttenuationScenes(src, folds, (-1,), cfg.seed)
    physical = src.geometry_config
    directory = args.root / args.phase
    directory.mkdir(parents=True, exist_ok=True)
    mapping = args.phase in MAP_PHASES
    generators = torch.Generator()
    locators, dependencies = None, {}
    if mapping:
        model = AttenuationMap(args.phase == "corrected")
        locators, dependencies = load_locators(args.root, args.device, split_id)
    else:
        model = DeepLocator()
    model.to(args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    selector = "mean_rmse" if mapping else "mean_ap"
    code = code_identity()
    here = Path(__file__).parent
    source = {f.name: digest(f) for f in here.glob("*.py")}
    source["boundary_geometry"] = digest(here.parent / "boundary_guided/network.py")
    source["boundary_training_helpers"] = digest(here.parent / "boundary_guided/train.py")
    signature = dict(phase=args.phase, epochs=cfg.epochs, patience=cfg.early_stopping_patience,
                     lr=cfg.lr, weight_decay=cfg.weight_decay, seed=cfg.seed, pairs=args.pairs,
                     split_identity=split_id, physical=physical, dataset=src.supervision_identity,
                     inputs=src.input_identity, deep_threshold_db=DEEP_DB, dependencies=dependencies,
                     source=source, shared_source=code["source_sha256"])
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    manifest = dict(**signature, identity=identity, commit=code["commit"], git_status=code["status"],
                    selector=selector, parameters=sum(p.numel() for p in model.parameters()),
                    physical_gpu=os.getenv("CUDA_VISIBLE_DEVICES", args.device),
                    fit_scenes=len(fit), dev_scenes=len(development), terrain_folds=folds)
    best = math.inf if mapping else -math.inf
    best_epoch, history = 0, []

    def save_best(row):
        state = dict(model=model.state_dict(), phase=args.phase, metrics=row, epoch=best_epoch,
                     identity=identity, split_identity=split_id, physical=physical)
        if mapping:
            state["full_locator"] = locators["full"].state_dict()
        atomic_save(state, directory / "best.pt")

    if (directory / "last.pt").is_file():
        state = torch.load(directory / "last.pt", weights_only=True, map_location="cpu")
        if state["identity"] != identity:
            raise ValueError("checkpoint, split, configuration or source changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best, best_epoch, history = state["best"], state["best_epoch"], state["history"]
        del state
        if best_epoch == len(history):
            save_best(history[-1])
        write_history(directory, history)
    else:
        (directory / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")

    kwargs = dict(batch_size=args.pairs, num_workers=cfg.num_workers, pin_memory=True)
    train_loader = DataLoader(fit, shuffle=True, generator=generators, **kwargs)
    val_loader = DataLoader(development, shuffle=False, **kwargs)
    print(f"phase={args.phase} params={manifest['parameters']} fit_scenes={len(fit)} dev_scenes={len(development)} "
          f"max_epochs={cfg.epochs} patience={cfg.early_stopping_patience} selector={selector} "
          f"resume_epoch={len(history)}", flush=True)
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        if len(history) - best_epoch >= cfg.early_stopping_patience:
            break
        generators.manual_seed(cfg.seed + epoch)
        fit.epoch = epoch
        start = monotonic()
        result = epoch_pass(model, train_loader, args.device, physical, optimizer=optimizer, locators=locators, epoch=epoch)
        result.update(epoch_pass(model, val_loader, args.device, physical, locators=locators))
        score = result[selector]
        if not math.isfinite(score):
            raise FloatingPointError("nonfinite development score")
        improved = score < best if mapping else score > best
        if improved:
            best, best_epoch = score, epoch
        row = dict(epoch=epoch, **result, best_epoch=best_epoch, lr=optimizer.param_groups[0]["lr"], seconds=monotonic()-start)
        history.append(row)
        scheduler.step()
        atomic_save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), history=history, best=best, best_epoch=best_epoch),
                    directory / "last.pt")
        if improved:
            save_best(row)
        write_history(directory, history)
        print(json.dumps(row), flush=True)
    print(f"completed phase={args.phase} epoch={len(history)} best_epoch={best_epoch} {selector}={best:.6f}", flush=True)
    if mapping:
        evaluate_best(directory, cfg, args, folds, kwargs)


@torch.inference_mode()
def evaluate_best(directory, cfg, args, training_terrains, kwargs):
    path = directory / "best.pt"
    system = SingleFrequencyMap.from_checkpoint(path, args.device)
    official = source_for(cfg, "val")
    terrain_ids = {r["terrain_id"] for r in official.rows}
    if terrain_ids.intersection(training_terrains):
        raise ValueError("terrain overlap with official validation")
    test = AttenuationScenes(official, dict.fromkeys(terrain_ids, -1), (-1,), cfg.seed)
    loader = DataLoader(test, shuffle=False, **kwargs)
    result = epoch_pass(system.decoder, loader, args.device, system.physical, locators={"full": system.locator})
    times = []
    for i in range(34):
        dem, tx, *_ = test[(i * 73) % len(test)]
        torch.cuda.synchronize()
        start = monotonic()
        system(dem, tuple(map(int, tx)), FREQUENCIES[i % 2]).cpu()
        if i >= 2:
            times.append((monotonic()-start)*1000)
    result.update(best_sha256=digest(path), scenes=len(test), terrains=len(terrain_ids),
                  requests=len(times), latency_p50_ms=float(np.median(times)),
                  latency_p95_ms=float(np.percentile(times, 95)), latency_max_ms=max(times),
                  over_500ms=sum(t >= 500 for t in times))
    (directory / "official_best.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pairs", type=int, default=8)
    train(parser.parse_args())
