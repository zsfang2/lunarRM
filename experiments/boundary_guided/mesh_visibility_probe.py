"""Test direct visibility on two candidate triangular surfaces, without fitting the released maps."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from data.features import BAND_FREQUENCIES_HZ, distance_3d, fspl_from_distance
from data.loader import LunarGeometryDataset
from data.path_features import REFERENCE_HZ
from training.config import resolve_config
from .probe import terrain_rows
from .train import CONFIG


def surface_height(dem, row, col, main_diagonal):
    """Linear interpolation on either uniform triangulation of the DEM node grid."""
    row = np.clip(row, 0, dem.shape[0] - 1)
    col = np.clip(col, 0, dem.shape[1] - 1)
    i = np.minimum(row.astype(int), dem.shape[0] - 2)
    j = np.minimum(col.astype(int), dem.shape[1] - 2)
    a, b = row - i, col - j
    z, zr, zc, zrc = dem[i, j], dem[i + 1, j], dem[i, j + 1], dem[i + 1, j + 1]
    mixed = np.minimum(a, b) if main_diagonal else np.maximum(a + b - 1, 0)
    return z + a * (zr - z) + b * (zc - z) + mixed * (zrc - zr - zc + z)


def visible(dem, tx, row, col, main_diagonal):
    """The gap is affine between successive row, column or diagonal grid crossings."""
    dr, dc = row - tx[0], col - tx[1]
    z_tx = dem[tx] + 3.0
    dz = surface_height(dem, row, col, main_diagonal) + 1.0 - z_tx
    clear = np.ones(row.shape, dtype=bool)
    # Tx is on integer coordinates in all three lattice directions.
    for change in (dr, dc, dr - dc if main_diagonal else dr + dc):
        steps = np.arange(1, int(np.ceil(np.abs(change).max())))
        t = steps[None, :] / np.maximum(np.abs(change[:, None]), 1e-12)
        interior = t < 1.0
        t = np.minimum(t, 1.0)
        z_surface = surface_height(dem, tx[0] + dr[:, None] * t, tx[1] + dc[:, None] * t, main_diagonal)
        clear &= ~np.any(interior & (z_surface > z_tx + dz[:, None] * t + 1e-8), axis=1)
    return clear


def depth_lookup(samples, output):
    """Train smoothing tables on 2/3 of the terrains and score unseen terrains."""
    order = np.random.default_rng(427).permutation(len(samples))
    split = 2 * len(order) // 3
    train = np.concatenate([samples[i] for i in order[:split]])
    test = np.concatenate([samples[i] for i in order[split:]])
    truth, test_truth = train[:, -1], test[:, -1]
    prior = truth.mean()
    scores = []
    for column, name in enumerate(("constant", "local_slope", "path_and_shadow_distance", "add_nine_rays")):
        n_codes = max(train[:, column].max(), test[:, column].max()) + 1
        count = np.bincount(train[:, column], minlength=n_codes)
        positives = np.bincount(train[:, column], weights=truth, minlength=n_codes)
        probability = ((positives + 16 * prior) / (count + 16))[test[:, column]]
        # Average precision with exact ties at each distinct operating point.
        _, rank = np.unique(-probability, return_inverse=True)
        tp = np.bincount(rank, weights=test_truth)
        precision = tp.cumsum() / np.bincount(rank).cumsum()
        scores.append(
            dict(
                features=name,
                train_terrains=split,
                eval_terrains=len(order) - split,
                train_pixels=len(truth),
                eval_pixels=len(test_truth),
                prevalence=test_truth.mean(),
                ap=np.dot(tp, precision) / tp.sum(),
                brier=np.mean((probability - test_truth) ** 2),
            )
        )
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)


def narrow_samples():
    """Yield the fixed train-only sample used for the candidate-mesh audits."""
    cfg = resolve_config(CONFIG)
    source = LunarGeometryDataset(cfg.data_root, "train", include_profiles=True, cache_dir=cfg.cache_dir)
    rng = np.random.default_rng(271127)
    selected = terrain_rows(source.rows, 192, rng)
    field = source.store.array
    frequency = BAND_FREQUENCIES_HZ["58"]
    for index in selected:
        info = source.rows[index]
        dem = field("hm")[int(info["hm_row"])]
        tx = int(info["tx_row"]), int(info["tx_col"])
        q = source.profile_store.get(dem, tx)[1] * np.float32(np.sqrt(frequency / REFERENCE_HZ))
        valid = np.unpackbits(field("mask58")[index], bitorder="big").reshape(dem.shape).astype(bool)
        rows, cols = np.indices(dem.shape)
        eligible = (
            valid
            & (q >= 0)
            & (q < 0.6)
            & ((rows - tx[0]) ** 2 + (cols - tx[1]) ** 2 > 1)
            & (rows > 0)
            & (cols > 0)
            & (rows < dem.shape[0] - 1)
            & (cols < dem.shape[1] - 1)
        )
        cells = np.flatnonzero(eligible)
        if not cells.size:
            continue
        row, col = np.unravel_index(rng.choice(cells, min(96, len(cells)), replace=False), dem.shape)
        dem = dem.astype(np.float64)
        fspl = fspl_from_distance(distance_3d(dem, tx)[row, col], frequency)
        excess = field("pl58")[index, row, col] - fspl
        yield info, dem, tx, q, row, col, excess


def audit(output):
    records = []
    samples = []
    for info, dem, tx, q, row, col, excess in narrow_samples():
        if (q < 0).any():
            distance_to_blocked = distance_transform_edt(q >= 0)[row, col]
        else:
            distance_to_blocked = np.full(row.shape, np.inf)
        for diagonal in (True, False):
            hits = np.zeros(row.shape, dtype=np.int64)
            for dy in (-1 / 3, 0.0, 1 / 3):
                for dx in (-1 / 3, 0.0, 1 / 3):
                    result = visible(dem, tx, row + dy, col + dx, diagonal)
                    hits += result
                    if dy == 0 and dx == 0:
                        centre = result
            if diagonal:
                slope = np.hypot(*np.gradient(dem))[row, col]
                local = np.digitize(slope, (0.05, 0.15, 0.4))
                gap = np.digitize(q[row, col], (0.1, 0.3))
                distance = np.digitize(np.hypot(row - tx[0], col - tx[1]), (50.0, 125.0))
                shadow = np.digitize(distance_to_blocked, (2.0, 4.0, 8.0), right=True)
                path = ((local * 3 + gap) * 3 + distance) * 4 + shadow
                subcell = path * 3 + np.digitize(hits, (1, 9))
                samples.append(np.column_stack((np.zeros_like(row), local, path, subcell, excess >= 20)))
            for name, select in (
                ("all", np.ones(row.shape, bool)),
                ("lt3", excess < 3),
                ("ge20", excess >= 20),
            ):
                records.append(
                    dict(
                        terrain_id=info["terrain_id"],
                        sample_id=info["sample_id"],
                        diagonal="main" if diagonal else "anti",
                        group=name,
                        pixels=int(select.sum()),
                        centre_visible=int(centre[select].sum()),
                        all_nine=int((hits[select] == 9).sum()),
                        no_hits=int((hits[select] == 0).sum()),
                        within_2px_blocked=int((distance_to_blocked[select] <= 2).sum()),
                        within_4px_blocked=int((distance_to_blocked[select] <= 4).sum()),
                        hits_sum=int(hits[select].sum()),
                    )
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    depth_lookup(samples, output.with_name(output.stem + "_lookup.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/boundary_guided/transport_diagnosis/mesh_visibility_probe.csv"),
    )
    audit(parser.parse_args().output)
