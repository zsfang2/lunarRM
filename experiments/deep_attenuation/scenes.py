"""Terrain-disjoint fitting, development and cross-fitting subsets."""

import numpy as np
from torch.utils.data import Dataset

from data.loader import LunarGeometryDataset
from data.storage import BANDS
from data.transforms import augment_code, spatial_transform


def partition(rows, seed):
    rng = np.random.default_rng(seed)
    result = {}
    for group in sorted({r["group"] for r in rows}):
        terrains = sorted({r["terrain_id"] for r in rows if r["group"] == group})
        shuffled = rng.permutation(terrains)
        ndev = max(1, round(.10 * len(terrains)))
        for i, terrain in enumerate(shuffled):
            result[str(terrain)] = -1 if i < ndev else (i - ndev) % 2
    return result


class AttenuationScenes(Dataset):
    def __init__(self, source, assignments, folds, seed, augment=False):
        self.source, self.seed, self.augment, self.epoch = source, seed, augment, 0
        self.folds = [assignments[r["terrain_id"]] for r in source.rows]
        self.indices = [i for i, f in enumerate(self.folds) if f in folds]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.source.rows[i]
        field = self.source.store.array
        dem = field("hm")[int(row["hm_row"])]
        tx = int(row["tx_row"]), int(row["tx_col"])
        profiles = self.source.profile_store.get(dem, tx)
        pl = np.stack([field("pl" + band)[i] for band in BANDS])
        packed = np.stack([field("mask" + band)[i] for band in BANDS])
        mask = np.unpackbits(packed, axis=1).reshape(pl.shape).astype(bool)
        code = augment_code(self.seed, self.epoch, row["sample_id"], "pair") if self.augment else 0
        if code:
            marker = np.zeros(dem.shape, bool)
            marker[tx] = True
            tx = np.argwhere(spatial_transform(marker, code))[0]
        return (spatial_transform(dem, code), np.asarray(tx), spatial_transform(profiles, code),
                spatial_transform(pl, code), spatial_transform(mask, code), self.folds[i])


def source_for(cfg, split):
    return LunarGeometryDataset(cfg.data_root, split, include_profiles=True, cache_dir=cfg.cache_dir)
