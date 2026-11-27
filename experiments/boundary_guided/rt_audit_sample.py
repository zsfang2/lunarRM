"""Freeze 12 train terrains by relief and retain coordinates from the earlier facet probe."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .direct_facet_probe import direct_observation
from .mesh_visibility_probe import narrow_samples
from .probe import terrain_rows
from .train import CONFIG
from training.config import resolve_config


def prepare(output):
    root = Path(resolve_config(CONFIG).data_root)
    with (root / "train_index.csv").open() as stream:
        index = list(csv.DictReader(stream))
    dem = np.load(root / "train_hm.npy", mmap_mode="r")
    rows = terrain_rows(index, 192, np.random.default_rng(271127))
    ordered = sorted(rows, key=lambda i: (float(np.ptp(dem[int(index[i]["hm_row"])])), i))
    chosen = [int(group[len(group) // 2]) for group in np.array_split(ordered, 12)]
    manifest = []
    for rank, i in enumerate(chosen):
        record = index[i]
        manifest.append(dict(sample_id=record["sample_id"], index=i, hm_row=int(record["hm_row"]),
                             tx=[int(record["tx_row"]), int(record["tx_col"])],
                             relief_m=float(np.ptp(dem[int(record["hm_row"])])),
                             split="check" if rank % 3 == 1 else "calibration"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "terrains.json").write_text(json.dumps(manifest, indent=2) + "\n")
    ids = {r["sample_id"] for r in manifest}
    for info, height, tx, _, row, col, excess in narrow_samples():
        if info["sample_id"] in ids:
            clear, expected, _ = direct_observation(height, tx, row, col, True, 4e9)
            np.savez(output / (info["sample_id"] + "_points.npz"), row=row, col=col, excess=excess,
                     candidate_clear=clear, expected_hits=expected)
            ids.remove(info["sample_id"])
        if not ids:
            break
    if ids:
        raise RuntimeError(f"Selected samples missing from previous probe: {sorted(ids)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
