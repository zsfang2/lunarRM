"""Cache label-free terrain profiles and fit train-only path feature scales.

One canonical cache entry serves both frequencies and all spatial augmentations.
The Fresnel ratio at f is the reference ratio multiplied by sqrt(f / 1 GHz).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil

import numpy as np
from tqdm import tqdm

from data.cache import FeatureCache, cache_key
from data.features import profile_features, BAND_FREQUENCIES_HZ


PATH_VERSION = "canonical-bilinear-profile-v1"
REFERENCE_HZ = 1e9


class PathFeatureStore:
    def __init__(self, root, *, data_root, geometry, step_m=1., chunk_size=128):
        self.cache = FeatureCache(root, data_root=data_root) if root else None
        self.geometry = dict(geometry)
        self.step_m, self.chunk_size = step_m, chunk_size

    def get(self, dem, tx):
        # Identity is content based: relocation, band and D4 do not duplicate files.
        dem = np.asarray(dem, dtype=np.float32)
        identity = {"version": PATH_VERSION, "dtype": "float32", "shape": list(dem.shape),
                    "dem_sha256": hashlib.sha256(dem.tobytes()).hexdigest(),
                    "tx": [int(v) for v in tx], "geometry": self.geometry,
                    "step_m": self.step_m, "reference_frequency_hz": REFERENCE_HZ}
        key = cache_key(identity)
        names = ("clearance_m", "fresnel_reference")
        cached = self.cache.get(key, identity, names, dem.shape) if self.cache else None
        if cached is None:
            result = profile_features(dem, tx, REFERENCE_HZ, step_m=self.step_m,
                                      chunk_size=self.chunk_size, dtype=np.float64,
                                      **{k: self.geometry[k] for k in ("spacing_m", "tx_agl_m", "rx_agl_m")})
            cached = {"clearance_m": result["clearance_m"].astype(np.float32),
                      "fresnel_reference": result["fresnel"].astype(np.float32)}
            if self.cache:
                self.cache.put(key, identity, cached)
        return np.stack([cached[k] for k in names])


def validate_path_statistics(stats):
    required = {"version", "step_m", "reference_frequency_hz", "rms_clearance_m", "rms_fresnel",
                "weighting", "pixel_count"}
    if not isinstance(stats, dict) or set(stats) != required:
        raise ValueError("path normalization statistic fields mismatch")
    if (stats["version"] != PATH_VERSION or stats["reference_frequency_hz"] != REFERENCE_HZ or
            stats["weighting"] != "all_train_pixels_equal_bands"):
        raise ValueError("path normalization contract mismatch")
    for key in ("step_m", "rms_clearance_m", "rms_fresnel"):
        value = stats[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError("invalid path normalization scale")
    if stats["step_m"] == 0 or type(stats["pixel_count"]) is not int or stats["pixel_count"] < 1:
        raise ValueError("invalid path normalization sample count/step")


_WORKER = None


def _initialize(root, split, cache_dir, step_m, chunk_size):
    global _WORKER
    from data.loader import LunarInputDataset
    import torch
    torch.set_num_threads(1)
    ds = LunarInputDataset(root, split, bands=("415",))
    store = PathFeatureStore(cache_dir, data_root=root, geometry=ds.geometry_config,
                             step_m=step_m, chunk_size=chunk_size)
    _WORKER = ds, store


def _prepare_row(index):
    ds, store = _WORKER
    row = ds.rows[index]
    dem = np.array(ds.store.array("hm")[int(row["hm_row"])], dtype=np.float32)
    values = store.get(dem, (int(row["tx_row"]), int(row["tx_col"]))).astype(np.float64)
    return np.sum(values**2, axis=(1, 2)), dem.size


def prepare_profiles(root, cache_dir, normalization, *, workers=4, step_m=1., chunk_size=128,
                     splits=("train", "val")):
    """Prepare canonical input rows; never open PL/masks. Interrupted caches are reusable."""
    from data.loader import LunarInputDataset
    from data.normalization import FrozenNormalization
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be nonnegative")
    if "train" not in splits or len(set(splits)) != len(splits) or set(splits) - {"train", "val", "test"}:
        raise ValueError("splits must include train and unique train/val/test names")
    artifact = normalization.to_dict()
    for split in splits:
        dataset = LunarInputDataset(root, split, bands=("415",))
        normalization.validate_dataset(dataset)
        initargs = (root, split, cache_dir, step_m, chunk_size)
        totals, count = np.zeros(2, np.float64), 0
        if workers:
            executor = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_initialize, initargs=initargs)
            iterator = executor.map(_prepare_row, range(len(dataset.rows)), chunksize=1)
        else:
            executor = None
            _initialize(*initargs)
            iterator = map(_prepare_row, range(len(dataset.rows)))
        try:
            for squares, pixels in tqdm(iterator, total=len(dataset.rows), desc=f"Profiles {split}", unit="map"):
                totals += squares
                count += pixels
        finally:
            if executor:
                executor.shutdown(wait=True, cancel_futures=True)
        dataset.store.validate_input_identity()
        if split == "train":
            rms = np.sqrt(totals/count)
            artifact["path_statistics"] = {
                "version": PATH_VERSION, "step_m": step_m, "reference_frequency_hz": REFERENCE_HZ,
                "rms_clearance_m": float(rms[0]),
                "rms_fresnel": float(rms[1]*np.sqrt(np.mean(list(BAND_FREQUENCIES_HZ.values()))/REFERENCE_HZ)),
                "weighting": "all_train_pixels_equal_bands", "pixel_count": count}
    return FrozenNormalization(artifact)


def main():
    from data.normalization import FrozenNormalization
    from data.paths import DEFAULT_DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--normalization-file", default="cache/frequency_train_normalization_v1.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--step-m", type=float, default=1.)
    args = parser.parse_args()
    output, root = Path(args.output).resolve(), Path(args.data_root).resolve()
    if output.is_relative_to(root):
        parser.error("normalization output must be outside source data")
    if args.step_m <= 0 or not np.isfinite(args.step_m):
        parser.error("step-m must be positive and finite")
    norm = FrozenNormalization.from_file(args.normalization_file)
    from data.loader import LunarInputDataset
    cache_root = Path(args.cache_dir).resolve()
    FeatureCache(cache_root, data_root=root)
    rows = sum(len(LunarInputDataset(root, split, bands=("415",)).rows) for split in ("train", "val"))
    ready = sum(1 for _ in cache_root.glob("*.npz")) if cache_root.exists() else 0
    # Reserve the uncompressed remainder plus 1 GiB for writes; NPZ is usually smaller.
    required = max(0, rows-ready)*2*256*256*4 + 1024**3
    existing = cache_root
    while not existing.exists():
        existing = existing.parent
    available = shutil.disk_usage(existing).free
    if available < required:
        parser.error(f"profile cache needs approximately {required/1024**3:.1f} GiB free; "
                     f"only {available/1024**3:.1f} GiB available. Select --cache-dir on a larger disk "
                     "(PROFILE_CACHE in experiments/settings.sh).")
    result = prepare_profiles(str(root), args.cache_dir, norm, workers=args.workers, step_m=args.step_m)
    if output.exists():
        if FrozenNormalization.from_file(output).identity != result.identity:
            parser.error("existing normalization differs; select a new output")
    else:
        result.save(output)
    print(json.dumps({"normalization_file": str(output), "normalization_id": result.identity,
                      "path_statistics": result.to_dict()["path_statistics"], "training_started": False}))


if __name__ == "__main__":
    main()
