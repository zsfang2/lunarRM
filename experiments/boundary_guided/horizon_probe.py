"""Compare local, path and horizon features on identical sampled valid one-metre edges."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from data.loader import LunarGeometryDataset
from data.paths import DEFAULT_DATA_ROOT
from data.storage import BANDS
from .probe import terrain_rows


EDGES = 768
VARIANTS = (("local_dem", 2), ("path_and_local_angle", 7), ("add_horizon_margin", 9))


def profile(dem, tx, row, col):
    dr, dc = row - tx[0], col - tx[1]
    dist = np.hypot(dr, dc)
    tx_height = dem[tx] + 3.0
    dz = dem[row, col] + 1.0 - tx_height
    elevation = np.arctan2(dz, dist)
    steps = np.maximum(1, np.ceil(dist)).astype(int)
    j = np.arange(1, max(2, steps.max()))[None]
    frac = np.minimum(1.0, j / steps[:, None])
    interior = j < steps[:, None]
    terrain = map_coordinates(
        dem,
        [tx[0] + dr[:, None] * frac, tx[1] + dc[:, None] * frac],
        order=1,
        mode="nearest",
        prefilter=False,
    )
    gap = tx_height + dz[:, None] * frac - terrain
    clearance = np.where(interior, gap, np.inf).min(1)
    angles = np.arctan2(terrain - tx_height, dist[:, None] * frac)
    horizon = np.where(interior, angles, -np.inf).max(1)
    return dist, np.where(steps > 1, clearance, 0.0), np.where(steps > 1, elevation - horizon, 0.0)


def scene(ds, index, seed):
    entry = ds.rows[index]
    dem = ds.store.array("hm")[int(entry["hm_row"])]
    tx = int(entry["tx_row"]), int(entry["tx_col"])
    masks = [np.unpackbits(ds.store.array("mask" + b)[index]).reshape(dem.shape).astype(bool) for b in BANDS]
    valid = masks[0] & masks[1]
    horizontal = np.flatnonzero(valid[:, :-1] & valid[:, 1:])
    vertical = np.flatnonzero(valid[:-1] & valid[1:])
    ids = np.random.default_rng(seed + index).choice(len(horizontal) + len(vertical), EDGES, replace=False)
    h = ids[ids < len(horizontal)]
    v = ids[ids >= len(horizontal)] - len(horizontal)
    hr, hc = np.unravel_index(horizontal[h], valid[:, :-1].shape)
    vr, vc = np.unravel_index(vertical[v], valid[:-1].shape)
    ra, ca = np.r_[hr, vr], np.r_[hc, vc]
    rb, cb = np.r_[hr, vr + 1], np.r_[hc + 1, vc]
    row, col = np.r_[ra, rb], np.r_[ca, cb]
    dy, dx = row - tx[0], col - tx[1]
    d, clearance, margin = profile(dem, tx, row, col)
    gy, gx = np.gradient(dem)
    sy, sx = gy[row, col], gx[row, col]
    toward_tx = -(sx * dx + sy * dy) / np.maximum(1.0, d)
    angle = np.arctan2(dem[tx] + 3.0 - (dem[row, col] + 1.0), d) - np.arctan(toward_tx)
    angle[d == 0] = 0.0

    def ends(a):
        return a[:EDGES], a[EDGES:]

    def diff(a):
        a, b = ends(a)
        return np.abs(a - b)

    def avg(a):
        a, b = ends(a)
        return (a + b) / 2

    features = np.column_stack(
        (
            diff(dem[row, col]),
            avg(np.hypot(sx, sy)),
            np.minimum(*ends(clearance)),
            diff(clearance),
            avg(d),
            avg(angle),
            diff(angle),
            avg(margin),
            diff(margin),
        )
    ).astype("f")
    labels = []
    for b in BANDS:
        pl = ds.store.array("pl" + b)[index]
        labels.append(np.abs(pl[ra, ca].astype("f") - pl[rb, cb].astype("f")) >= 5.0)
    return features, np.column_stack(labels)


def sample(root, split, limit, seed):
    ds = LunarGeometryDataset(root, split)
    selected = terrain_rows(ds.rows, limit, np.random.default_rng(seed))
    xy = [scene(ds, idx, seed) for idx in selected]
    print(split, len(xy), flush=True)
    return tuple(np.concatenate(a) for a in zip(*xy))


def run(args):
    x, y = sample(args.data_root, "train", 512, 415)
    u, v = sample(args.data_root, "val", 680, 5775)
    results, per_terrain = [], {}
    for name, width in VARIANTS:
        for j, freq in enumerate((415, 5775)):
            clf = HistGradientBoostingClassifier(
                max_iter=64, max_leaf_nodes=15, learning_rate=0.1, early_stopping=False, random_state=42
            )
            clf.fit(x[:, :width], y[:, j])
            score = clf.predict_proba(u[:, :width])[:, 1]
            macro = np.array(
                [
                    average_precision_score(vv, ss) if vv.any() else np.nan
                    for vv, ss in zip(v[:, j].reshape(-1, EDGES), score.reshape(-1, EDGES))
                ]
            )
            per_terrain[name, freq] = macro
            results.append(
                dict(
                    features=name,
                    frequency_mhz=freq,
                    train_edges=len(x),
                    val_edges=len(u),
                    prevalence=v[:, j].mean(),
                    pooled_ap=average_precision_score(v[:, j], score),
                    macro_ap=np.nanmean(macro),
                )
            )
    for rec in results:
        f = rec["frequency_mhz"]
        delta = per_terrain[rec["features"], f] - per_terrain["path_and_local_angle", f]
        delta = delta[np.isfinite(delta)]
        draw = np.random.default_rng(4155775).integers(len(delta), size=(2000, len(delta)))
        lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
        rec.update(
            terrains_with_positives=len(delta),
            macro_delta_vs_path=delta.mean(),
            macro_delta_ci95_low=lo,
            macro_delta_ci95_high=hi,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for rec in results:
        print(rec, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output", type=Path, default=Path("reports/boundary_guided/tx_dem/horizon_probe.csv")
    )
    with threadpool_limits(limits=4):
        run(parser.parse_args())
