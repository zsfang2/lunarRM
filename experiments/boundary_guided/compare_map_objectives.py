"""Compare validation-selected map checkpoints under the identical frozen angle locator."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.single_frequency.evaluate import edge_counts, edge_report
from training.config import resolve_config
from .diagnose import AuditScenes, BANDS, load_pair, observed_edges, sheet
from .network import geometry
from .train import CONFIG, FREQUENCIES, ROOT


PHASES = ("map", "map_signed_grad")
REGIONS = ("all", "narrow", "open")


def paired_scores(counts, sse):
    """Terrain bootstrap, with identical terrain multiplicities for both objectives."""
    pooled = np.sqrt(sse.sum(0) / counts.sum(0))
    rng = np.random.default_rng(4155775)
    draws = []
    for _ in range(2000):
        pick = rng.integers(len(counts), size=len(counts))
        scores = np.sqrt(sse[pick].sum(0) / counts[pick].sum(0))
        draws.append((scores[1, :, 0] - scores[0, :, 0]).mean())
    return pooled, np.percentile(draws, [2.5, 97.5]).tolist()


def check_pair(root):
    configs = [json.loads((root / "angle" / p / "config.json").read_text()) for p in PHASES]
    for key in (
        "configuration",
        "normalization",
        "train_rows",
        "train_folds",
        "train_identity",
        "val_identity",
        "val_inputs",
        "model_source",
        "dependencies",
    ):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"A/B training inputs differ: {key}")
    for filename in ("network.py", "scenes.py"):
        if configs[0]["source"][filename] != configs[1]["source"][filename]:
            raise ValueError(f"A/B architecture or loader differs: {filename}")


def record_completed_ablation(root, ledger, cfg, state):
    """Publish the scored B checkpoint once training reached early stopping or the epoch limit."""
    out = root / "angle" / PHASES[1]
    with (out / "metrics.csv").open(newline="") as handle:
        last = list(csv.DictReader(handle))[-1]
    epoch, best_epoch = int(last["epoch"]), state["epoch"]
    if int(last["best_epoch"]) != best_epoch:
        raise ValueError("scored checkpoint disagrees with run history")
    if epoch < cfg.epochs and epoch - best_epoch < cfg.early_stopping_patience:
        return
    loc_epoch, loc_metrics, _ = state["locator"]
    metrics = state["metrics"]
    row = dict(model="angle_signed_grad", seed=cfg.seed, locator_best_epoch=loc_epoch,
               locator_mean_ap=loc_metrics["mean_ap"], map_best_epoch=best_epoch, map_last_epoch=epoch,
               rmse415=metrics["rmse415"], rmse5775=metrics["rmse5775"], mean_rmse=metrics["mean_rmse"],
               locator_checkpoint=str(root / "angle/full/best.pt"), map_checkpoint=str(out / "best.pt"))
    previous = []
    if ledger.is_file():
        with ledger.open(newline="") as handle:
            previous = [r for r in csv.DictReader(handle)
                        if (r["model"], r["seed"]) != (row["model"], str(cfg.seed))]
    ledger.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([*previous, row])
    tmp.replace(ledger)


@torch.inference_mode()
def evaluate(root, device):
    check_pair(root)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG, overrides={"device": device})
    models, checkpoints = [], []
    for phase in PHASES:
        locator, model, states = load_pair(root, "angle", cfg, device, map_phase=phase)
        models.append(model)
        checkpoints.append(states[1])
    norm = states[0]["normalization"]
    ds = AuditScenes(cfg, "val")
    terrains, ids = np.unique([row["terrain_id"] for row in ds.source.rows], return_inverse=True)
    counts = np.zeros((len(terrains), 2, len(REGIONS)), dtype=np.int64)
    sse = np.zeros((len(terrains), 2, 2, len(REGIONS)))
    edges = [[Counter(), Counter()] for _ in models]
    cursor = 0
    for dem, tx, clearance, target, mask, ref in DataLoader(ds, batch_size=16, num_workers=2):
        dem, tx, clearance, target, mask, ref = (
            v.to(device) for v in (dem, tx, clearance, target, mask, ref)
        )
        common, angle, dist = geometry(dem, tx, clearance, norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            risk = sheet(locator(common, angle))
        inputs = [v.repeat_interleave(2, 0) for v in (common, dist, risk)]
        f = common.new_tensor(FREQUENCIES).repeat(len(dem))
        y = target.float()
        ids_batch = ids[cursor : cursor + len(y)]
        profile = norm["path_statistics"]
        q = (
            ref[:, None]
            * (common.new_tensor(FREQUENCIES) / profile["reference_frequency_hz"]).sqrt()[None, :, None, None]
        )
        rr, cc = torch.meshgrid(
            torch.arange(dem.size(1), device=device), torch.arange(dem.size(2), device=device), indexing="ij"
        )
        interior = (
            (rr - tx[:, 0, None, None]).square() + (cc - tx[:, 1, None, None]).square()
            > (profile["step_m"] / norm["geometry_config"]["spacing_m"]) ** 2
        )[:, None]
        narrow = interior & (q >= 0) & (q < 0.6)
        regions = (mask, mask & narrow, mask & interior & (q >= 0.6))
        for k, valid in enumerate(regions):
            np.add.at(counts[:, :, k], ids_batch, valid.sum((-2, -1)).cpu().numpy())
        near = observed_edges(y, mask)[2].cpu().numpy()
        yn, ok, narrow_n = (v.cpu().numpy() for v in (y, mask, narrow))
        for i, model in enumerate(models):
            pred = model(*inputs, f).reshape_as(y)
            sq = (pred - y).double().square()
            for k, valid in enumerate(regions):
                per_scene = torch.where(valid, sq, 0.0).sum((-2, -1)).cpu().numpy()
                np.add.at(sse[:, i, :, k], ids_batch, per_scene)
            pn = pred.cpu().numpy()
            for j in range(len(y)):
                for b in range(2):
                    edges[i][b].update(edge_counts(yn[j, b], pn[j, b], ok[j, b], narrow_n[j, b], near[j, b]))
        cursor += len(y)
    assert cursor == 2330 and len(terrains) == 680
    scores, ci = paired_scores(counts, sse)
    rows = []
    for i, phase in enumerate(PHASES):
        for b, freq in enumerate(BANDS):
            np.testing.assert_allclose(
                scores[i, b, 0], checkpoints[i]["metrics"][f"rmse{freq}"], atol=0.0002, rtol=0
            )
            rows.append(
                dict(
                    phase=phase,
                    best_epoch=checkpoints[i]["epoch"],
                    frequency_mhz=freq,
                    **{f"rmse_{r}_db": scores[i, b, k] for k, r in enumerate(REGIONS)},
                    **edge_report(edges[i][b]),
                )
            )
    out = root / "angle" / PHASES[1]
    summary = dict(
        validation_pairs=cursor,
        validation_terrains=len(terrains),
        mean_rmse_db={phase: scores[i, :, 0].mean() for i, phase in enumerate(PHASES)},
        paired_B_minus_A_db=(scores[1, :, 0] - scores[0, :, 0]).mean(),
        terrain_bootstrap_ci95_db=ci,
    )
    tmp = out / "best_comparison.csv.tmp"
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "best_comparison.csv")
    tmp = out / "best_comparison.json.tmp"
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "best_comparison.json")
    if root.resolve() == Path(ROOT).resolve():
        record_completed_ablation(root, Path("reports/boundary_guided/best_results.csv"), cfg, checkpoints[1])
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(ROOT))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    evaluate(args.root, args.device)
