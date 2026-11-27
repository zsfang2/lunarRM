"""Area-averaged direct rays and angular support on two candidate lunar Rx meshes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from training.config import resolve_config
from .mesh_visibility_probe import narrow_samples, surface_height, visible
from .train import CONFIG


def triangle_samples(order):
    """Centroids of order**2 equal-area subtriangles in two barycentric coordinates."""
    points = []
    for i in range(order):
        for j in range(order - i):
            points.append(((i + 1 / 3) / order, (j + 1 / 3) / order))
            if i + j < order - 1:
                points.append(((i + 2 / 3) / order, (j + 2 / 3) / order))
    return points


def solid_angle(vectors):
    """Unsigned solid angle at the origin of triangles with shape (N, 3, 3)."""
    unit = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    a, b, c = unit.transpose(1, 0, 2)
    triple = np.einsum("ij,ij->i", a, np.cross(b, c))
    denom = 1 + np.sum(a * b + b * c + c * a, axis=1)
    return 2 * np.arctan2(np.abs(triple), denom)


def direct_observation(dem, tx, row, col, main_diagonal, nrays, order=4):
    """Return full visibility, nominal open-ray hit counts, and gain relative to centre FSPL.

    On these uniform triangulations an interior node bisects the Delaunay edge
    joining two Rx centroids. Each triangle has weight 1/2 in XY griddata.
    """
    tx_z = dem[tx] + 3.0
    centre_distance_sq = (row - tx[0]) ** 2 + (col - tx[1]) ** 2 + (dem[row, col] + 1.0 - tx_z) ** 2
    complete = np.ones(len(row), dtype=bool)
    gain_ratio = np.zeros((2, len(row)))
    hits = np.zeros_like(gain_ratio)
    nodes = triangle_samples(order)
    for side, sign in enumerate((-1, 1)):
        dy, dx = sign, -sign if main_diagonal else sign
        rows = np.column_stack((row, row + dy, row))
        cols = np.column_stack((col, col, col + dx))
        vectors = np.stack((rows - tx[0], cols - tx[1], dem[rows, cols] + 1.0 - tx_z), axis=-1)
        hits[side] = nrays * solid_angle(vectors) / (4 * np.pi)
        for a, b in nodes:
            y, x = row + a * dy, col + b * dx
            clear = visible(dem, tx, y, x, main_diagonal)
            complete &= clear
            dz = surface_height(dem, y, x, main_diagonal) + 1.0 - tx_z
            gain_ratio[side] += clear * centre_distance_sq / ((y - tx[0]) ** 2 + (x - tx[1]) ** 2 + dz**2)
    return complete, hits.min(axis=0), gain_ratio / len(nodes)


def audit(output):
    data_root = Path(resolve_config(CONFIG).data_root)
    nrays = json.loads((data_root / "metadata.json").read_text())["simulation"]["samples_per_tx"]
    records = []
    for info, dem, tx, _, row, col, excess in narrow_samples():
        for main in (True, False):
            complete, hits, relative = direct_observation(dem, tx, row, col, main, nrays)
            for group, valid in (("lt3", excess < 3), ("ge20", excess >= 20)):
                strong = valid & complete & (hits >= 50)
                # Restrict dB comparisons to the fully supported stratum, where each facet is positive.
                facets = relative[:, strong]
                direct_linear = -10 * np.log10(facets.mean(0))
                direct_log = -10 * np.log10(facets).mean(0)
                records.append(
                    dict(
                        terrain_id=info["terrain_id"],
                        sample_id=info["sample_id"],
                        diagonal="main" if main else "anti",
                        group=group,
                        pixels=int(valid.sum()),
                        all_clear=int((valid & complete).sum()),
                        clear_hits_ge10=int((valid & complete & (hits >= 10)).sum()),
                        clear_hits_ge50=int(strong.sum()),
                        clear_hits_ge100=int((valid & complete & (hits >= 100)).sum()),
                        sum_release_minus_direct_db=float((excess[strong] - direct_linear).sum()),
                        max_abs_direct_minus_fspl_db=float(np.abs(direct_linear).max(initial=0)),
                        max_linear_vs_db_projection_db=float(
                            np.abs(direct_linear - direct_log).max(initial=0)
                        ),
                    )
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/boundary_guided/transport_diagnosis/direct_facet_probe.csv"),
    )
    audit(parser.parse_args().output)
