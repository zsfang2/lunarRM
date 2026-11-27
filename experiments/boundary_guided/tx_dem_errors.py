"""Measure how the saved single-frequency model's errors change when moving Tx on a fixed DEM."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .diagnose import BANDS, load_pair, sheet, write_rows
from .network import geometry
from .scenes import Scenes
from .train import CONFIG, FREQUENCIES, ROOT
from training.config import resolve_config


def hotspot(values):
    """Exactly the upper decile on a shared footprint. Break ties in row-major order."""
    k = (values.size + 9) // 10
    cutoff = np.partition(values, values.size - k)[-k]
    yes = values > cutoff
    yes[np.flatnonzero(values == cutoff)[: k - yes.sum()]] = True
    return yes


def iou(a, b):
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def plot_pair(out, dem, samples, rows, ia, ib, store):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    picks = (ia, ib)
    targets = [store.array("pl58")[int(rows[j]["index"])] for j in picks]
    errors = [samples[j] for j in picks]
    lo, hi = np.percentile(np.concatenate([t[np.isfinite(e[1])] for t, e in zip(targets, errors)]), [1, 99])
    cap = np.nanpercentile(errors, 98)
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 6.7), layout="constrained")
    for axrow, j, target in zip(axes, picks, targets):
        row, err = rows[j], samples[j]
        panels = (
            (dem, "DEM (m)", "terrain", {}),
            (
                np.where(np.isfinite(err[1]), target, np.nan),
                "5775 MHz truth (dB)",
                "viridis",
                dict(vmin=lo, vmax=hi),
            ),
            (err[0], "415 MHz |error| (dB)", "magma", dict(vmin=0, vmax=cap)),
            (err[1], "5775 MHz |error| (dB)", "magma", dict(vmin=0, vmax=cap)),
        )
        for ax, (v, label, cmap, limits) in zip(axrow, panels):
            im = ax.imshow(
                v, cmap=plt.get_cmap(cmap).with_extremes(bad="#94b5b9"), interpolation="nearest", **limits
            )
            ax.plot(
                int(row["tx_col"]),
                int(row["tx_row"]),
                "*",
                color="cyan",
                markeredgecolor="black",
                markersize=11,
            )
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, shrink=0.7)
        axrow[0].set_ylabel(row["sample_id"])
    fig.suptitle("Fixed terrain, moved transmitter   |   star = Tx, grey-blue = missing target")
    fig.savefig(out / "fixed_dem.png", dpi=145)
    plt.close(fig)


def compare_terrain(out, rows, samples, dem, store, example):
    terrain = rows[0]["terrain_id"]
    errors = np.stack(samples)
    common_counts = []
    for band, freq in enumerate(BANDS):
        common = np.isfinite(errors[:, band]).all(0)
        common_counts.append(int(common.sum()))
        for row, err in zip(rows, errors):
            row[f"common_rmse{freq}"] = (
                np.sqrt(np.mean(err[band, common].astype("d") ** 2)) if common.any() else None
            )
    xy = np.array([(int(r["tx_row"]), int(r["tx_col"])) for r in rows])
    a, b = np.triu_indices(len(rows), k=1)
    distance = np.linalg.norm(xy[a] - xy[b], axis=1)
    ordered = np.argsort(distance, kind="stable")
    rng = np.random.default_rng(4155775 + int(terrain))
    n = len(ordered) // 4
    pairs = []
    for group, pool in (("near", ordered[:n]), ("far", ordered[-n:])):
        for q in rng.choice(pool, size=12, replace=False):
            ia, ib = a[q], b[q]
            shared = np.isfinite(errors[[ia, ib]]).all(axis=(0, 1))
            masks = [hotspot(errors[j, band, shared]) for j in (ia, ib) for band in (0, 1)]
            al, ah, bl, bh = masks
            pairs.append(
                dict(
                    terrain_id=terrain,
                    a=rows[ia]["sample_id"],
                    b=rows[ib]["sample_id"],
                    group=group,
                    distance_m=distance[q],
                    common_pixels=int(shared.sum()),
                    iou415=iou(al, bl),
                    iou5775=iou(ah, bh),
                    same_tx_cross_band=(iou(al, ah) + iou(bl, bh)) / 2,
                )
            )
    if example:
        k = ordered[len(ordered) // 2]
        plot_pair(out, dem, errors, rows, a[k], b[k], store)
    return pairs, common_counts


def variance_parts(values):
    means = values.mean(-1)
    within = values.var(-1).mean(-1)
    between = means.var(-1)
    return within, between, within / (within + between)


def summarize(rows, pairs, multis, common_counts):
    summary = {}
    rng = np.random.default_rng(4155775)
    terrain_order = sorted(multis)
    picks = rng.integers(len(multis), size=(2000, len(multis)))
    for freq in BANDS:
        n = sum(r[f"n{freq}"] for r in rows)
        score = np.sqrt(sum(r[f"sse{freq}"] for r in rows) / n)
        summary[f"validation_{freq}"] = dict(valid=n, rmse_db=score)
        for key in ("rmse", "common_rmse"):
            values = np.array([[r[f"{key}{freq}"] for r in multis[t]] for t in terrain_order], float)
            usable = np.isfinite(values).all(1)
            values = values[usable]
            draw = picks if usable.all() else rng.integers(len(values), size=(2000, len(values)))
            w, b, fraction = variance_parts(values)
            ci = np.percentile(variance_parts(values[draw])[2], [2.5, 97.5])
            spread = np.diff(np.percentile(values, [10, 90], axis=1), axis=0)
            summary[f"{key}_{freq}"] = dict(
                terrains=len(values),
                within_sd_db=np.sqrt(w),
                between_sd_db=np.sqrt(b),
                within_fraction=fraction,
                within_ci95=ci.tolist(),
                median_terrain_p90_minus_p10_db=float(np.median(spread)),
            )
    summary["all_tx_common_pixels_min_median_by_band"] = np.percentile(
        common_counts, [0, 50], axis=0
    ).tolist()
    for group in ("near", "far"):
        subset = [p for p in pairs if p["group"] == group]
        info = dict(
            tx_pairs=len(subset), median_distance_m=float(np.median([p["distance_m"] for p in subset]))
        )
        for key in ("iou415", "iou5775", "same_tx_cross_band"):
            vals = np.array(
                [np.mean([p[key] for p in subset if p["terrain_id"] == t]) for t in terrain_order]
            )
            info[key] = dict(mean=vals.mean(), ci95=np.percentile(vals[picks].mean(1), [2.5, 97.5]).tolist())
        summary[group] = info
    return summary


@torch.inference_mode()
def audit(args):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG, overrides={"device": args.device})
    locator, decoder, states = load_pair(args.run, "angle", cfg, args.device)
    ds = Scenes(cfg, "val")
    source = ds.source.rows
    multi_ids = sorted({r["terrain_id"] for r in source if r["group"] == "multi"})
    output, multis, pairs, common_counts = [], {}, [], []
    pending = {}
    for dem, tx, clearance, target, mask, _ in DataLoader(ds, batch_size=8, num_workers=2):
        dem, tx, clearance = (v.to(args.device) for v in (dem, tx, clearance))
        common, angle, dist = geometry(dem, tx, clearance, states[0]["normalization"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = locator(common, angle)
        edge = sheet(logits)
        geom, distance, guidance = (v.repeat_interleave(2, dim=0) for v in (common, dist, edge))
        freq = common.new_tensor(FREQUENCIES).repeat(len(dem))
        pred = decoder(geom, distance, guidance, freq).reshape_as(target).cpu().numpy()
        err = np.where(mask.numpy(), np.abs(pred - target.numpy()), np.nan)
        for field in err:
            idx = len(output)
            row = source[idx]
            t = row["terrain_id"]
            rec = dict(
                index=idx, **{k: row[k] for k in ("sample_id", "terrain_id", "group", "tx_row", "tx_col")}
            )
            for band, f in enumerate(BANDS):
                e = field[band]
                n = int(np.isfinite(e).sum())
                sq = np.nansum(np.square(e, dtype=np.float64))
                rec.update({f"n{f}": n, f"sse{f}": sq, f"rmse{f}": np.sqrt(sq / n), f"common_rmse{f}": None})
            output.append(rec)
            if row["group"] == "multi":
                multis.setdefault(t, []).append(rec)
                pending.setdefault(t, []).append(field.copy())
                if len(multis[t]) == 51:
                    terrain = ds.source.store.array("hm")[int(row["hm_row"])]
                    result, counts = compare_terrain(
                        out,
                        multis[t],
                        pending.pop(t),
                        terrain,
                        ds.source.store,
                        t == multi_ids[len(multi_ids) // 2],
                    )
                    pairs.extend(result)
                    common_counts.append(counts)
        if len(output) % 400 == 0:
            print(f"{len(output)}/{len(ds)}", flush=True)
    assert not pending and len(multis) == 33 and len(output) == 2330 and len(pairs) == 792
    summary = summarize(output, pairs, multis, common_counts)
    for f in BANDS:
        np.testing.assert_allclose(
            summary[f"validation_{f}"]["rmse_db"], states[1]["metrics"][f"rmse{f}"], rtol=0, atol=0.0002
        )
    write_rows(out, "by_scene.csv", output)
    write_rows(out, "by_tx_pair.csv", pairs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--run", type=Path, default=Path(ROOT))
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/tx_dem"))
    audit(parser.parse_args())
