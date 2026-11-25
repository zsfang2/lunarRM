"""Compare local terrain derivatives as additional inputs to the boundary probe."""

import argparse
import csv
from functools import partial
from pathlib import Path

import numpy as np

from data.features import geometry_features
from data.loader import LunarGeometryDataset
from data.paths import DEFAULT_DATA_ROOT
from experiments.boundary_guided import probe
from matplotlib import pyplot as plt


# Add one scalar to the original lookup at a time. Every addition uses 8 bins.
CURVATURE_CUTS = (-.2, -.06, -.015, 0, .015, .06, .2)
ANGLE_CUTS = (-25, -10, -3, 0, 3, 10, 25)
ADDITIONS = (
    ("local_with_curvature", 0, "curvature", CURVATURE_CUTS),
    ("path_with_curvature", 1, "curvature", CURVATURE_CUTS),
    ("path_with_tx_slope", 1, "tx_slope_deg", ANGLE_CUTS),
    ("path_with_tx_elevation", 1, "tx_elevation_deg", ANGLE_CUTS),
    ("path_with_ray_angle_gap", 1, "ray_angle_gap_deg", ANGLE_CUTS),
)
SIZES = probe.BIN_COUNTS + tuple(probe.BIN_COUNTS[parent] * (len(cuts) + 1)
                                for _, parent, _, cuts in ADDITIONS)
NAMES = probe.FEATURES + tuple(name for name, *_ in ADDITIONS)


def terrain_fields(dem, tx, *, spacing_m, tx_agl_m, rx_agl_m):
    geo = geometry_features(dem, tx, spacing_m=spacing_m, dtype=np.float32)
    dy, dx = -geo["relative_row"], -geo["relative_col"]
    distance = np.hypot(dx, dy)
    grad_y, grad_x = np.gradient(dem, spacing_m)
    # Horizontal direction points from each receiver toward the transmitter.
    slope = np.divide(dx * grad_x + dy * grad_y, distance, out=np.zeros_like(distance),
                      where=distance > 0)
    slope_deg = np.rad2deg(np.arctan(slope))
    dz = tx_agl_m - rx_agl_m - geo["relative_height"]
    elevation = np.rad2deg(np.arctan2(dz, distance))
    elevation[tx] = 0  # Same sentinel as slope for all direction-based channels.
    return {"curvature": geo["curvature_proxy"], "tx_slope_deg": slope_deg,
            "tx_elevation_deg": elevation, "ray_angle_gap_deg": elevation - slope_deg}


def derivative_codes(dem, tx, clearance, *, settings):
    fields = terrain_fields(dem, tx, **settings)
    for axis, base in zip((1, 0), probe.geometry_codes(dem, tx, clearance), strict=True):
        extra = []
        for _, parent, key, cuts in ADDITIONS:
            left, right = probe.pair(fields[key], axis)
            sub_bin = np.searchsorted(cuts, (left + right) * .5, side="right")
            extra.append(base[parent] * (len(cuts) + 1) + sub_bin)
        yield (*base, *extra)


def tally(dataset, rows, code_builder):
    totals = [np.zeros((size, 3), dtype=np.int64) for size in SIZES]
    for row in rows:
        _, _, axes = probe.scene(dataset, row, code_builder=code_builder)
        for total, counts in zip(totals, probe.counts_for(axes, SIZES), strict=True):
            total += counts
    return totals


def fit_scores(tables):
    base = probe.fit_scores(tables[:2])
    scores = list(base)
    for table, (_, parent, _, cuts) in zip(tables[2:], ADDITIONS, strict=True):
        prior = np.repeat(base[parent], len(cuts) + 1)
        hits = table[:, 1:].mean(axis=1)
        scores.append((hits + 64 * prior) / (table[:, 0] + 64))
    return scores


def recall_at_tenth(scores, counts, positives):
    # Spend exactly 10% of the pair budget, averaging over ties at the cutoff.
    _, rank = np.unique(-scores, return_inverse=True)
    n = np.bincount(rank, weights=counts)
    hits = np.bincount(rank, weights=positives)
    remaining = .10 * n.sum() - (np.cumsum(n) - n)
    fraction = np.clip(remaining / np.maximum(n, 1), 0, 1)
    return float(fraction @ hits / hits.sum()) if hits.sum() else np.nan


def plot_example(dataset, scores, settings, builder, output):
    sample_id = "02629_00"  # The same scene as the original probe's median example.
    idx = next(i for i, row in enumerate(dataset.rows) if row["sample_id"] == sample_id)
    dem, tx, axes = probe.scene(dataset, idx, code_builder=builder)
    fields = terrain_fields(dem, tx, **settings)
    maps = np.full((3, *dem.shape), np.nan)
    gap_model = NAMES.index("path_with_ray_angle_gap")
    for axis, (valid, codes, jumps) in zip((1, 0), axes, strict=True):
        panel = maps[:, :, :-1] if axis == 1 else maps[:, :-1]
        data = (scores[1][codes[1]], scores[gap_model][codes[gap_model]], np.mean(jumps, axis=0))
        np.fmax(panel, np.where(valid, data, np.nan), out=panel)

    fig, axs = plt.subplots(2, 3, figsize=(12, 7.7), layout="constrained")
    panels = (
        (dem, "Elevation and transmitter", "terrain", {}, "m"),
        (fields["tx_slope_deg"], "Local slope toward Tx", "RdBu_r", {"vmin": -35, "vmax": 35}, "deg"),
        (fields["ray_angle_gap_deg"], "Tx elevation minus local slope angle", "RdBu_r",
         {"vmin": -35, "vmax": 35}, "deg"),
        (maps[0], "Boundary risk with path geometry", "magma", {"vmin": 0, "vmax": 1}, "score"),
        (maps[1], "Boundary risk after adding angle gap", "magma", {"vmin": 0, "vmax": 1}, "score"),
        (maps[2], "Observed jumps across the two bands", "Greys", {"vmin": 0, "vmax": 1}, "fraction"),
    )
    for ax, (values, title, cmap, limits, unit) in zip(axs.flat, panels, strict=True):
        im = ax.imshow(values, interpolation="nearest",
                       cmap=plt.get_cmap(cmap).with_extremes(bad="#82a6ae"), **limits)
        ax.plot(tx[1], tx[0], "*", ms=10, color="#1ae1bd", mec="black", mew=.8)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=.78, label=unit)
    fig.suptitle(f"{sample_id}    |    star = Tx, blue-grey = no common valid pair", fontsize=13)
    fig.savefig(output, dpi=160)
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
    settings = {key: train.geometry_config[key] for key in ("spacing_m", "tx_agl_m", "rx_agl_m")}
    if any(val.geometry_config[key] != value for key, value in settings.items()):
        raise ValueError("train/val geometry mismatch")
    builder = partial(derivative_codes, settings=settings)
    train_ids = probe.terrain_rows(train.rows, 512, np.random.default_rng(415))
    val_ids = probe.terrain_rows(val.rows, len(val.rows), np.random.default_rng(5775))
    scores = fit_scores(tally(train, train_ids, builder))
    totals = tally(val, val_ids, builder)
    np.savez(args.output / "terrain_derivative_tables.npz", **dict(zip(NAMES, scores, strict=True)))
    with (args.output / "terrain_derivative_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("features", "frequency_mhz", "train_terrains", "val_terrains", "valid_pairs",
                         "positive_pairs", "average_precision", "recall_at_top_10_percent"))
        for name, score, table in zip(NAMES, scores, totals, strict=True):
            for freq, hits in zip((415, 5775), table[:, 1:].T, strict=True):
                counts = table[:, 0]
                writer.writerow((name, freq, len(train_ids), len(val_ids), counts.sum(), hits.sum(),
                                 probe.average_precision(score, counts, hits),
                                 recall_at_tenth(score, counts, hits)))
    plot_example(val, scores, settings, builder, args.output / "terrain_derivatives_02629_00.png")


if __name__ == "__main__":
    main()
