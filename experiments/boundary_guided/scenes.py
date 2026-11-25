"""Read each Tx/DEM once for both supervision bands and split folds by terrain."""

import numpy as np
from torch.utils.data import Dataset

from data.loader import LunarGeometryDataset
from data.storage import BANDS, GRID
from data.transforms import augment_code, spatial_transform


class Scenes(Dataset):
    def __init__(self, cfg, split, *, exclude_fold=None):
        self.source = LunarGeometryDataset(cfg.data_root, split, include_profiles=True, cache_dir=cfg.cache_dir)
        rows = self.source.rows
        rng = np.random.default_rng(cfg.seed)
        fold_of = {}
        for group in sorted({row["group"] for row in rows}):
            terrains = sorted({row["terrain_id"] for row in rows if row["group"] == group})
            fold_of.update((terrain, i % 2) for i, terrain in enumerate(rng.permutation(terrains)))
        self.folds = [fold_of[row["terrain_id"]] for row in rows]
        self.indices = [i for i, fold in enumerate(self.folds) if fold != exclude_fold]
        self.seed, self.epoch, self.augment = cfg.seed, 0, split == "train"

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        row = self.source.rows[i]
        field = self.source.store.array
        dem = field("hm")[int(row["hm_row"])]
        tx = int(row["tx_row"]), int(row["tx_col"])
        clearance = self.source.profile_store.get(dem, tx)[0]
        target = np.stack([field("pl" + band)[i] for band in BANDS])
        mask = np.unpackbits(np.stack([field("mask" + band)[i] for band in BANDS]),
                             axis=-1, bitorder="big").reshape(2, *GRID).astype(bool)
        code = augment_code(self.seed, self.epoch, row["sample_id"], "pair") if self.augment else 0
        if code:
            marker = np.zeros(GRID, bool)
            marker[tx] = True
            tx = np.argwhere(spatial_transform(marker, code))[0]
        return (spatial_transform(dem, code), np.asarray(tx), spatial_transform(clearance, code),
                spatial_transform(target, code), spatial_transform(mask, code), self.folds[i])
