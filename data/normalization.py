"""Frozen train-only normalization and a common seven-channel input adapter."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from data.features import BAND_FREQUENCIES_HZ, fspl_from_distance
from data.geometry import GEOMETRY_CHANNELS, GEOMETRY_UNITS, physical_geometry
from data.storage import GRID


FEATURE_NAMES = (*GEOMETRY_CHANNELS, "log_frequency")
FEATURE_UNITS = (*GEOMETRY_UNITS, "ln(frequency_hz/1e9)")
METHOD = "canonical-sample-pixel-float64-moments-v1"
POLICIES = {"height": "clip_to_0_1", "other_channels": "no_clipping",
            "zero_scale": "replace_exact_zero_with_one", "weighting": "equal_pixels_per_terrain_tx",
            "frequency": "ln(frequency_hz/1e9)"}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class FrozenNormalization:
    """Validated, copy-isolated artifact suitable for embedding in a checkpoint."""

    def __init__(self, artifact):
        try:
            self._data = copy.deepcopy(artifact)
            self._validate()
            self.identity = _digest(self._data)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("missing or incompatible normalization artifact") from exc

    def _validate(self):
        a = self._data
        required = {"format_version", "method", "feature_names", "units", "geometry_config",
                    "height_range_m", "bands_hz", "policies", "train_input_identity", "train_sample_ids",
                    "sample_count", "pixel_count", "statistics", "zero_scale_channels"}
        if not isinstance(a, dict) or set(a) not in (required, required | {"path_statistics"}):
            raise ValueError("normalization artifact fields mismatch")
        if type(a["format_version"]) is not int or a["format_version"] != 1 or a["method"] != METHOD:
            raise ValueError("normalization version/method mismatch")
        if a["feature_names"] != list(FEATURE_NAMES) or a["units"] != list(FEATURE_UNITS):
            raise ValueError("normalization feature order/units mismatch")
        if a["height_range_m"] != [0, 496] or a["bands_hz"] != BAND_FREQUENCIES_HZ or a["policies"] != POLICIES:
            raise ValueError("normalization public scales/policies mismatch")
        cfg = a["geometry_config"]
        if set(cfg) != {"spacing_m", "tx_agl_m", "rx_agl_m", "min_distance_m"}:
            raise ValueError("normalization geometry fields mismatch")
        physical_geometry(np.zeros((1, 1)), (0, 0), **cfg)
        ids = a["train_sample_ids"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids)
                or ids != sorted(set(ids)) or type(a["sample_count"]) is not int
                or a["sample_count"] != len(ids) or type(a["pixel_count"]) is not int
                or a["pixel_count"] != len(ids)*GRID[0]*GRID[1]):
            raise ValueError("normalization sample identities/counts mismatch")
        identity = a["train_input_identity"]
        if identity.get("split") != "train" or not identity.get("files"):
            raise ValueError("normalization requires train input identity")
        stats = a["statistics"]
        if set(stats) != {"rms_xyz", "log_distance_mean", "log_distance_std"} or len(stats["rms_xyz"]) != 3:
            raise ValueError("normalization statistic fields mismatch")
        values = [*stats["rms_xyz"], stats["log_distance_mean"], stats["log_distance_std"]]
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError("normalization statistics must be finite numbers")
        if any(v < 0 for v in [*stats["rms_xyz"], stats["log_distance_std"]]):
            raise ValueError("normalization scales must be nonnegative")
        zero = [name for name, value in zip(("dx", "dy", "dz", "log_distance"),
                [*stats["rms_xyz"], stats["log_distance_std"]]) if value == 0]
        if a["zero_scale_channels"] != zero:
            raise ValueError("normalization zero-scale policy record mismatch")
        if "path_statistics" in a:
            from data.path_features import validate_path_statistics
            validate_path_statistics(a["path_statistics"])
            if a["path_statistics"]["pixel_count"] != a["pixel_count"]:
                raise ValueError("path normalization training population mismatch")
        _digest(a)  # Require a finite JSON-compatible artifact.

    def to_dict(self):
        return copy.deepcopy(self._data)

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def save(self, path):
        """Publish complete JSON without replacing an existing frozen artifact."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".normalization-", delete=False) as f:
                temporary = f.name
                json.dump(self._data, f, indent=2, allow_nan=False)
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())
            os.link(temporary, path)  # atomic no-overwrite publication
        finally:
            if temporary is not None:
                os.unlink(temporary)

    def validate_dataset(self, dataset):
        if isinstance(dataset, NormalizedDataset):
            raise ValueError("dataset is already normalized")
        dataset.store.validate_input_identity()
        if dataset.geometry_config != self._data["geometry_config"]:
            raise ValueError("dataset geometry does not match normalization")
        if dataset.metadata.get("heightmap_range_m") != self._data["height_range_m"]:
            raise ValueError("dataset height range does not match normalization")
        if dataset.metadata.get("bands_hz") != self._data["bands_hz"]:
            raise ValueError("dataset frequency units do not match normalization")
        if dataset.split == "train" and dataset.input_identity != self._data["train_input_identity"]:
            raise ValueError("training input identity does not match normalization")

    def apply(self, sample):
        if "features" in sample or "normalization_id" in sample:
            raise ValueError("sample is already normalized")
        if sample.get("input_contract") != "raw-antenna-geometry-v1" or sample.get("geometry_config") != self._data["geometry_config"]:
            raise ValueError("raw geometry contract does not match normalization")
        raw = sample["raw_geometry"]
        if raw.shape != (6, *GRID) or raw.device.type != "cpu" or not torch.isfinite(raw).all():
            raise ValueError("expected finite raw CPU geometry (6,256,256)")
        frequency = sample["frequency_hz"]
        if sample.get("band") not in BAND_FREQUENCIES_HZ or frequency != BAND_FREQUENCIES_HZ[sample["band"]]:
            raise ValueError("frequency must match the band's physical Hz")
        stats = self._data["statistics"]
        scales = [496., 1., *stats["rms_xyz"], stats["log_distance_std"]]
        scales = torch.tensor([v if v != 0 else 1. for v in scales], dtype=torch.float64)[:, None, None]
        offsets = torch.tensor([0., 0., 0., 0., 0., stats["log_distance_mean"]], dtype=torch.float64)[:, None, None]
        normalized = ((raw.double() - offsets) / scales).float()
        normalized[0].clamp_(0, 1)
        frequency_channel = torch.full((1, *GRID), math.log(frequency/1e9), dtype=torch.float32)
        features = torch.cat((normalized, frequency_channel))
        if not torch.isfinite(features).all():
            raise ValueError("normalized features are not finite")
        distance = sample["distance_m"].numpy()
        baseline = fspl_from_distance(distance, frequency, dtype=np.float32,
                                      min_distance_m=self._data["geometry_config"]["min_distance_m"])
        return {**sample, "features": features, "baseline_db": torch.from_numpy(baseline),
                "normalization_id": self.identity}


class NormalizedDataset(Dataset):
    """Apply the same frozen input contract to training, validation or prediction."""

    def __init__(self, raw_dataset, normalization, *, geometry_enabled=True, frequency_channel=True, path_features=()):
        if not isinstance(normalization, FrozenNormalization):
            raise ValueError("a validated FrozenNormalization is required")
        normalization.validate_dataset(raw_dataset)
        self.raw_dataset, self.normalization = raw_dataset, normalization
        if type(geometry_enabled) is not bool or type(frequency_channel) is not bool:
            raise ValueError("geometry/frequency switches must be boolean")
        self.geometry_enabled, self.frequency_channel = geometry_enabled, frequency_channel
        self.feature_names = FEATURE_NAMES if geometry_enabled else ("H", "tx", "log_frequency")
        self.path_features = tuple(path_features)
        self.path_statistics = normalization.to_dict().get("path_statistics")
        from models.presets import PATH_FEATURES
        if self.path_features not in ((), PATH_FEATURES[:1], PATH_FEATURES[:2], PATH_FEATURES):
            raise ValueError("invalid path feature selection")
        if self.path_features:
            if not self.path_statistics or raw_dataset.profile_store is None:
                raise ValueError("path features require prepared train normalization; run python -m data.path_features")
            if self.path_statistics["step_m"] != raw_dataset.profile_store.step_m:
                raise ValueError("path sampling step differs from frozen normalization")
        self.feature_names += self.path_features
        for key in ("rows", "bands", "split", "augment", "root", "seed", "has_supervision", "input_identity"):
            setattr(self, key, getattr(raw_dataset, key))
        if self.has_supervision:
            self.supervision_identity = raw_dataset.supervision_identity

    def __len__(self):
        return len(self.raw_dataset)

    def set_epoch(self, epoch):
        self.validate_inputs()
        self.raw_dataset.set_epoch(epoch)

    def validate_inputs(self):
        """Call at training/resume boundaries before allocating a run."""
        self.normalization.validate_dataset(self.raw_dataset)

    def __getitem__(self, index):
        sample = self.normalization.apply(self.raw_dataset[index])
        if not self.geometry_enabled:
            sample["features"] = sample["features"][[0, 1, 6]]
        if not self.frequency_channel:
            sample["features"][-1].zero_()
        if self.path_features:
            from data.path_features import REFERENCE_HZ
            clearance, reference = sample["raw_path_features"]
            stats = self.path_statistics
            channels = {"los": (clearance >= 0).float(),
                        "clearance_m": clearance / (stats["rms_clearance_m"] or 1.),
                        "fresnel": reference * math.sqrt(sample["frequency_hz"]/REFERENCE_HZ) / (stats["rms_fresnel"] or 1.)}
            sample["features"] = torch.cat((sample["features"], torch.stack([channels[k] for k in self.path_features])))
            if not torch.isfinite(sample["features"]).all():
                raise ValueError("nonfinite path inputs")
        return sample


def fit_normalization(dataset, *, progress=False):
    """Stream each unaugmented train terrain/Tx once, in canonical identity order.

    Compute geometry in float64, not cast already rounded float32 features.
    RMS uses compensated sums; log-distance variance uses parallel Welford
    moments over per-sample pixels. No PL/mask or val/test arrays are read.
    """
    if isinstance(dataset, NormalizedDataset):
        raise ValueError("dataset is already normalized")
    if dataset.split != "train":
        raise ValueError("only train may fit normalization")
    if dataset.augment:
        raise ValueError("normalization fit forbids augmentation")
    if dataset.metadata.get("heightmap_range_m") != [0, 496]:
        raise ValueError("expected published train height range [0,496]")
    dataset.store.validate_input_identity()
    rows = sorted(dataset.rows, key=lambda row: row["sample_id"])
    sums, correction = np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    count, mean, m2 = 0, 0., 0.
    for row in tqdm(rows, desc="Fit train normalization", unit="sample", disable=not progress):
        dem = dataset.store.array("hm")[int(row["hm_row"])]
        geo = physical_geometry(dem, (int(row["tx_row"]), int(row["tx_col"])),
                                dtype=np.float64, **dataset.geometry_config)["channels"]
        square_sum = np.sum(geo[2:5]**2, axis=(1, 2), dtype=np.float64)
        adjusted = square_sum - correction
        total = sums + adjusted
        correction = (total-sums) - adjusted
        sums = total
        log_d = geo[5]
        n = log_d.size
        if log_d.min() == log_d.max():
            local_mean, local_m2 = float(log_d.flat[0]), 0.
        else:
            local_mean = float(log_d.mean(dtype=np.float64))
            local_m2 = float(np.sum((log_d-local_mean)**2, dtype=np.float64))
        delta = local_mean-mean
        m2 += local_m2 + delta*delta*count*n/(count+n)
        mean += delta*n/(count+n)
        count += n
    rms, std = np.sqrt(sums/count).tolist(), math.sqrt(max(0., m2/count))
    dataset.store.validate_input_identity()
    scales = [*rms, std]
    return FrozenNormalization({
        "format_version": 1, "method": METHOD,
        "feature_names": list(FEATURE_NAMES), "units": list(FEATURE_UNITS),
        "geometry_config": dataset.geometry_config.copy(), "height_range_m": [0, 496],
        "bands_hz": BAND_FREQUENCIES_HZ.copy(), "policies": POLICIES.copy(),
        "train_input_identity": dataset.input_identity,
        "train_sample_ids": [row["sample_id"] for row in rows],
        "sample_count": len(rows), "pixel_count": count,
        "statistics": {"rms_xyz": rms, "log_distance_mean": mean, "log_distance_std": std},
        "zero_scale_channels": [k for k,v in zip(("dx", "dy", "dz", "log_distance"), scales) if v == 0]})


def main():
    from data.loader import LunarInputDataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output, data_root = Path(args.output).resolve(), Path(args.data_root).resolve()
    if output.is_relative_to(data_root):
        parser.error("normalization output must be outside the read-only data root")
    if output.exists():
        parser.error("refusing to overwrite a frozen normalization artifact")
    start = time.perf_counter()
    normalization = fit_normalization(LunarInputDataset(data_root, "train", bands=("415",)), progress=True)
    normalization.save(output)
    print(json.dumps({"normalization_id": normalization.identity, "output": str(output),
                      "sample_count": normalization.to_dict()["sample_count"],
                      "preprocessing_seconds": time.perf_counter()-start, "optimizer_steps": 0}))


if __name__ == "__main__":
    main()
