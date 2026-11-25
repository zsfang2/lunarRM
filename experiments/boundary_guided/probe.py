"""Fit and score frequency-independent estimates of exact adjacent-pixel jumps.

Run from the repository root with python -m experiments.boundary_guided.probe.
"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
import numpy as np

from data.loader import LunarGeometryDataset
from data.paths import DEFAULT_DATA_ROOT
from data.storage import BANDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Fixed bin edges in metres for the published one-metre grid. Each feature is
# symmetric in the two endpoints so reflections preserve its meaning.
DEM_BINS = ([.1, .25, .5, 1, 2], [.15, .35, .7, 1.4])
PATH_BINS = ([-2, -.5, 0, .25, .5, 1, 2], [.05, .15, .4, 1], [40, 90, 160])
FEATURES = ("local_dem", "local_dem_and_tx_path")
BIN_COUNTS = tuple(int(np.prod([len(b) + 1 for b in bins]))
                   for bins in (DEM_BINS, DEM_BINS + PATH_BINS))


def pair(values, axis):
    return (values[:, :-1], values[:, 1:]) if axis == 1 else (values[:-1], values[1:])


def encode(features, bins):
    code = np.zeros(features[0].shape, dtype=np.int32)
    for values, cuts in zip(features, bins, strict=True):
        code = code * (len(cuts) + 1) + np.searchsorted(cuts, values, side="right")
    return code


def geometry_codes(dem, tx, clearance):
    slope = np.hypot(*np.gradient(dem))
    y, x = np.indices(dem.shape, dtype=np.float32)
    distance = np.hypot(y - tx[0], x - tx[1])
    for axis in (1, 0):
        h0, h1 = pair(dem, axis)
        s0, s1 = pair(slope, axis)
        c0, c1 = pair(clearance, axis)
        r0, r1 = pair(distance, axis)
        local = encode((np.abs(h1 - h0), (s0 + s1) / 2), DEM_BINS)
        path = encode((np.minimum(c0, c1), np.abs(c1 - c0), (r0 + r1) / 2), PATH_BINS)
        yield local, local * (BIN_COUNTS[1] // BIN_COUNTS[0]) + path


def terrain_rows(rows, limit, rng):
    by_terrain = defaultdict(list)
    for index, row in enumerate(rows):
        by_terrain[row["terrain_id"]].append(index)
    names = sorted(by_terrain)
    chosen = rng.choice(names, size=min(limit, len(names)), replace=False)
    return sorted(int(rng.choice(by_terrain[name])) for name in chosen)


def scene(dataset, index, *, code_builder=geometry_codes):
    row = dataset.rows[index]
    dem = dataset.store.array("hm")[int(row["hm_row"])]
    tx = int(row["tx_row"]), int(row["tx_col"])
    clearance = dataset.profile_store.get(dem, tx)[0]
    labels = [dataset._supervision(band, index) for band in BANDS]
    common = labels[0]["valid_mask"] & labels[1]["valid_mask"]
    axes = []
    for axis, codes in zip((1, 0), code_builder(dem, tx, clearance), strict=True):
        valid0, valid1 = pair(common, axis)
        jumps = [np.abs(np.diff(label["target_db"], axis=axis)) >= 5 for label in labels]
        axes.append((valid0 & valid1, codes, jumps))
    return dem, tx, axes


def counts_for(axes, bin_counts=BIN_COUNTS):
    # USABLE pairs, then independently the number of positives in each band.
    result = [np.zeros((size, 3), dtype=np.int64) for size in bin_counts]
    for valid, codes, jumps in axes:
        for table, code in zip(result, codes, strict=True):
            table[:, 0] += np.bincount(code[valid], minlength=len(table))
            for j, jump in enumerate(jumps, 1):
                table[:, j] += np.bincount(code[valid & jump], minlength=len(table))
    return result


def average_precision(scores, counts, positives):
    if positives.sum() == 0:
        return np.nan
    # Bins with equal probabilities must enter the precision-recall curve together.
    _, rank = np.unique(-scores, return_inverse=True)
    n = np.bincount(rank, weights=counts, minlength=rank.max() + 1)
    hits = np.bincount(rank, weights=positives, minlength=len(n))
    precision = hits.cumsum() / np.maximum(1, n.cumsum())
    return float(hits @ precision / hits.sum())


def fit_scores(tables):
    # Target is the fraction of the two bands that jump, independent of f.
    n = tables[0][:, 0]
    hits = tables[0][:, 1:].mean(axis=1)
    local = (hits + 64 * hits.sum() / n.sum()) / (n + 64)
    n = tables[1][:, 0]
    hits = tables[1][:, 1:].mean(axis=1)
    parent = np.repeat(local, BIN_COUNTS[1] // BIN_COUNTS[0])
    return local, (hits + 64 * parent) / (n + 64)


def plot_scene(dataset, index, scores, output):
    dem, tx, axes = scene(dataset, index)
    # For display, anchor a pair at its top/left endpoint and take the maximum
    # of the right/down pairs. Metrics always keep the directions separate.
    layers = np.full((3, *dem.shape), np.nan)
    for axis, (valid, codes, jumps) in zip((1, 0), axes, strict=True):
        panel = layers[:, :, :-1] if axis == 1 else layers[:, :-1]
        data = np.stack((scores[codes[1]], *jumps))
        np.fmax(panel, np.where(valid, data, np.nan), out=panel)
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 8), layout="constrained")
    for ax, array, title, cmap, label, limits in zip(
        axs.flat, (dem, *layers),
        ("Terrain and transmitter", "Predicted jump risk",
         "Observed jumps at 415 MHz", "Observed jumps at 5775 MHz"),
        ("terrain", "magma", "Greys", "Greys"), ("Elevation (m)", "Probability", None, None),
        ({}, {"vmin": 0, "vmax": 1}, {"vmin": 0, "vmax": 1}, {"vmin": 0, "vmax": 1}), strict=True
    ):
        im = ax.imshow(array, cmap=plt.get_cmap(cmap).with_extremes(bad="#83a8b7"),
                       interpolation="nearest", **limits)
        ax.plot(tx[1], tx[0], "*", ms=11, color="#19d9b2", mec="black", mew=.8)
        ax.set_title(title)
        ax.set_axis_off()
        if label:
            fig.colorbar(im, ax=ax, shrink=.82, label=label)
    fig.suptitle(f"{dataset.rows[index]['sample_id']}   |   star = Tx, blue-grey = no common label\n"
                 "Observed panels: black = valid adjacent jump of at least 5 dB", fontsize=12)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", default="cache/path_profiles")
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, val = (LunarGeometryDataset(args.data_root, split, include_profiles=True,
                                      cache_dir=args.cache_dir) for split in ("train", "val"))
    totals = [np.zeros((size, 3), dtype=np.int64) for size in BIN_COUNTS]
    train_ids = terrain_rows(train.rows, 512, np.random.default_rng(415))
    for index in train_ids:
        for dst, src in zip(totals, counts_for(scene(train, index)[2]), strict=True):
            dst += src
    scores = fit_scores(totals)
    np.savez(args.output / "stage1_tables.npz", **dict(zip(FEATURES, scores, strict=True)))

    totals = [np.zeros_like(t) for t in totals]
    per_scene = []
    val_ids = terrain_rows(val.rows, len(val.rows), np.random.default_rng(5775))
    for index in val_ids:
        tables = counts_for(scene(val, index)[2])
        for dst, src in zip(totals, tables, strict=True):
            dst += src
        table = tables[1]
        ap = [average_precision(scores[1], table[:, 0], hits) for hits in table[:, 1:].T]
        if np.all(np.isfinite(ap)):
            per_scene.append((float(np.mean(ap)), index))
    with (args.output / "exact_boundary_ap.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("features", "frequency_mhz", "train_terrains", "val_terrains",
                         "valid_pairs", "positive_pairs", "prevalence", "average_precision"))
        for name, score, table in zip(FEATURES, scores, totals, strict=True):
            n = table[:, 0]
            for freq, hits in zip((415, 5775), table[:, 1:].T, strict=True):
                writer.writerow((name, freq, len(train_ids), len(val_ids), n.sum(), hits.sum(),
                                 hits.sum() / n.sum(), average_precision(score, n, hits)))
    per_scene.sort()
    ap, idx = per_scene[len(per_scene) // 2]
    sample_id = val.rows[idx]["sample_id"]
    plot_scene(val, idx, scores[1], args.output / f"median_{sample_id}.png")
    print(f"Median mean per-scene AP {ap:.4f}, sample {sample_id}")


if __name__ == "__main__":
    main()
