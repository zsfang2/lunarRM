"""Persist complete raw-dB maps and export ordered template predictions."""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from functools import lru_cache
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data.features import BAND_FREQUENCIES_HZ
from models.network import forward_batch
from training.frequency_checkpoint import load_inference
from training.provenance import code_identity


SHAPE = (1, 256, 256)
BANDS = list(BAND_FREQUENCIES_HZ)


def band_for_frequency(frequency_hz):
    for band, hz in BAND_FREQUENCIES_HZ.items():
        if frequency_hz == hz:
            return band
    raise ValueError("frequency_hz must be 415000000 or 5775000000")


class SingleFrequencyPredictor:
    """Resident model. Each call accepts Tx (row, col), a metre DEM and frequency in Hz."""

    def __init__(self, checkpoint, device="cpu"):
        from models.network import build_model
        from training.checkpoint import read_checkpoint
        from training.config import resolve_config
        from training.frequency_checkpoint import validate_format

        state = read_checkpoint(checkpoint)
        self.normalization = validate_format(state)
        self.cfg = resolve_config(overrides={**state["config"], "device": device, "amp": False, "resume": None})
        self.model = build_model(self.cfg)
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, tx, dem, frequency_hz):
        from training.benchmark import prepare_from_memory

        band = band_for_frequency(frequency_hz)
        dem = np.asarray(dem)
        if dem.shape != SHAPE[1:]:
            raise ValueError("DEM must have shape (256, 256)")
        device = self.cfg.device
        with full_precision(), torch.autocast(torch.device(device).type, enabled=False):
            batch = prepare_from_memory(dem, tx, band, self.normalization, self.cfg,
                                        profile_backend="torch", profile_device=device)
            result = forward_batch(self.model, batch, device=device)[0].cpu().numpy()
        check_array(result)
        return result[0]


@contextmanager
def full_precision():
    """Use FP32 kernels, restoring the caller's backend preferences afterwards."""
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def destination(path, data_root):
    path, root = Path(path).resolve(), Path(data_root).resolve()
    if path == root or root in path.parents:
        raise ValueError("prediction output must be outside data-root")
    if path.exists():
        raise ValueError(f"output already exists: {path}")
    return path


def publish(path, write):
    """Publish a complete file exclusively; never replace an existing artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".prediction-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def check_array(value):
    if value.shape != SHAPE or value.dtype != np.dtype("float32") or not np.isfinite(value).all():
        raise ValueError("prediction map must be finite float32 with shape (1,256,256)")


def publish_map(output_dir, ordinal, sample_id, band, value):
    check_array(value)
    if band not in BANDS or not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("invalid map identity")
    relative = f"maps/{ordinal:08d}.npy"
    path = Path(output_dir) / relative
    publish(path, lambda stream: np.save(stream, value, allow_pickle=False))
    return {"sample_id": sample_id, "band": band, "frequency_hz": BAND_FREQUENCIES_HZ[band],
            "units": "dB", "shape": list(SHAPE), "dtype": "float32", "path": relative,
            "sha256": sha256(path)}


def write_manifest(output_dir, manifest):
    path = Path(output_dir) / "manifest.json"
    encoded = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    publish(path, lambda stream: stream.write(encoded))
    return path


def read_template(path, identities):
    rows, seen = [], set()
    with Path(path).open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["ID", "PL"]:
            raise ValueError("template header must be ID,PL")
        for row in reader:
            if len(row) != 2:
                raise ValueError("template must have exactly two columns")
            identity = row[0]
            match = re.fullmatch(r"pl(415|58)_(.+)_(0|[1-9][0-9]*)", identity)
            if not match or identity in seen:
                raise ValueError(f"invalid or duplicate template ID: {identity}")
            band, sample_id, pixel = match.groups()
            pixel = int(pixel)
            if (band, sample_id) not in identities or pixel >= 256 * 256:
                raise ValueError(f"unknown map or out-of-range pixel: {identity}")
            seen.add(identity)
            rows.append((identity, (band, sample_id), pixel))
    if not rows:
        raise ValueError("template has no prediction rows")
    return rows


def read_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    expected = {"kind": "full_pathloss_maps", "units": "dB",
                "shape": list(SHAPE), "dtype": "float32", "flatten_order": "C"}
    bands = manifest.get("bands")
    supported = {1: [BANDS], 2: [[band] for band in BANDS]}
    if (bands not in supported.get(manifest.get("format_version"), [])
            or any(manifest.get(k) != v for k, v in expected.items())):
        raise ValueError("unsupported map manifest contract")
    samples = manifest.get("sample_ids")
    if (not isinstance(samples, list) or not samples or
            any(not isinstance(s, str) or not s.strip() for s in samples) or
            len(set(samples)) != len(samples)):
        raise ValueError("manifest sample identities must be nonempty and unique")
    if manifest.get("split") not in ("train", "val", "test") or not manifest.get("data_root"):
        raise ValueError("manifest split/data-root missing")
    for identity in (manifest.get("checkpoint", {}).get("sha256"), manifest.get("normalization_id")):
        if not isinstance(identity, str) or not re.fullmatch("[0-9a-f]{64}", identity):
            raise ValueError("manifest provenance identity missing")
    expected_keys = {(band, sid) for band in bands for sid in samples}
    records, paths = {}, set()
    for record in manifest.get("maps", []):
        key = (record.get("band"), record.get("sample_id"))
        if key not in expected_keys or key in records:
            raise ValueError("duplicate or unknown map identity")
        relative = Path(record.get("path", ""))
        full = (path.parent / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts or path.parent not in full.parents
                or full in paths or full == path):
            raise ValueError("unsafe or duplicated map path")
        if (record.get("frequency_hz") != BAND_FREQUENCIES_HZ[key[0]] or
                record.get("units") != "dB" or record.get("shape") != list(SHAPE) or
                record.get("dtype") != "float32"):
            raise ValueError("map metadata contract mismatch")
        if sha256(full) != record.get("sha256"):
            raise ValueError("map hash mismatch")
        check_array(np.load(full, allow_pickle=False, mmap_mode="r"))
        records[key] = full
        paths.add(full)
    if set(records) != expected_keys:
        raise ValueError("manifest does not contain every sample/band map")
    return manifest, records


def export_template(manifest_path, template_path, output_csv):
    manifest, records = read_manifest(manifest_path)
    output_csv = destination(output_csv, manifest["data_root"])
    rows = read_template(template_path, records)

    @lru_cache(maxsize=4)
    def values(key):
        return np.load(records[key], allow_pickle=False, mmap_mode="r").reshape(-1, order="C")

    def write(stream):
        # Binary publication keeps exclusive/atomic behavior shared with maps.
        import io
        text = io.TextIOWrapper(stream, encoding="utf-8", newline="", write_through=True)
        try:
            writer = csv.writer(text)
            writer.writerow(["ID", "PL"])
            for identity, key, pixel in rows:
                value = float(values(key)[pixel])
                if not np.isfinite(value):
                    raise ValueError("non-finite exported prediction")
                writer.writerow([identity, repr(value)])
            text.flush()
        finally:
            text.detach()
    publish(output_csv, write)
    return {"csv": str(output_csv), "rows": len(rows), "sha256": sha256(output_csv),
            "manifest_sha256": sha256(manifest_path), "template_sha256": sha256(template_path)}


def uncached_device_batches(dataset, indices, cfg, device, batch_size):
    """Use the same raw-input adapter as timing; never request cached profiles."""
    from training.benchmark import prepare_from_memory
    for start in range(0, len(indices), batch_size):
        samples, sample_ids, bands = [], [], []
        for index in indices[start:start+batch_size]:
            band_index, row_index = divmod(index, len(dataset.rows))
            row, band = dataset.rows[row_index], dataset.bands[band_index]
            dem = np.array(dataset.raw_dataset.store.array("hm")[int(row["hm_row"])], dtype=np.float32)
            tx = int(row["tx_row"]), int(row["tx_col"])
            samples.append(prepare_from_memory(dem, tx, band, dataset.normalization, cfg,
                           profile_backend="torch", profile_device=device))
            sample_ids.append(row["sample_id"])
            bands.append(band)
        yield {**{key: torch.cat([sample[key] for sample in samples]) for key in samples[0]},
               "sample_id": sample_ids, "band": bands}


def predict_maps(checkpoint, *, split, output_dir, data_root=None, device="cpu", batch_size=2,
                 sample_ids=None, template=None, csv_path=None, cache_dir=None, profile_backend="numpy",
                 frequency_hz=None):
    if split not in ("train", "val", "test") or type(batch_size) is not int or batch_size < 1:
        raise ValueError("explicit valid split and positive batch size required")
    if csv_path is not None and template is None:
        raise ValueError("CSV output requires a template")
    if profile_backend not in ("numpy", "torch"):
        raise ValueError("profile_backend must be numpy or torch")
    if profile_backend == "torch" and cache_dir is not None:
        raise ValueError("Torch profile prediction recomputes inputs; omit cache_dir")
    requested = BANDS if frequency_hz is None else [band_for_frequency(frequency_hz)]
    checkpoint = Path(checkpoint).resolve()
    checkpoint_hash = sha256(checkpoint)
    model, dataset, state = load_inference(checkpoint, data_root=data_root, split=split, device=device, cache_dir=cache_dir)
    output_dir = destination(output_dir, dataset.root)
    all_ids = [row["sample_id"] for row in dataset.rows]
    selected = all_ids if sample_ids is None else list(sample_ids)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(all_ids):
        raise ValueError("sample IDs must be nonempty, unique and present in the requested split")
    if list(dataset.bands) != BANDS:
        raise ValueError("prediction requires both declared frequency bands")
    identities = [(band, sid) for band in requested for sid in selected]
    if template is not None:
        read_template(template, set(identities))
        csv_path = destination(csv_path or output_dir / "predictions.csv", dataset.root)
        if (csv_path == output_dir or csv_path in output_dir.parents or
                csv_path == output_dir / "manifest.json" or csv_path == output_dir / "maps" or
                output_dir / "maps" in csv_path.parents):
            raise ValueError("CSV output overlaps map directory")
    rows = {sid: index for index, sid in enumerate(all_ids)}
    indices = [dataset.bands.index(band) * len(all_ids) + rows[sid]
               for band, sid in identities]
    if profile_backend == "torch":
        from training.config import resolve_config
        cfg = resolve_config(overrides={**state["config"], "device": device, "amp": False})
        loader = uncached_device_batches(dataset, indices, cfg, device, batch_size)
    else:
        loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(42))
    output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    with full_precision(), torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
        for batch in loader:
            prediction = forward_batch(model, batch, device=device).cpu().numpy()
            if prediction.shape != (len(batch["sample_id"]), *SHAPE):
                raise ValueError("unexpected model prediction shape")
            for value, sid, band in zip(prediction, batch["sample_id"], batch["band"]):
                if (band, sid) != identities[len(records)]:
                    raise ValueError("prediction traversal identity mismatch")
                records.append(publish_map(output_dir, len(records), sid, band, value))
    dataset.validate_inputs()
    if sha256(checkpoint) != checkpoint_hash or len(records) != len(identities):
        raise ValueError("checkpoint changed or prediction traversal incomplete")
    manifest = {"format_version": 1 if frequency_hz is None else 2,
                "kind": "full_pathloss_maps", "split": split, "units": "dB",
                "shape": list(SHAPE), "dtype": "float32", "flatten_order": "C", "bands": requested,
                "sample_ids": selected, "data_root": str(Path(dataset.root).resolve()), "maps": records,
                "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_hash,
                               "global_step": state["global_step"]},
                "normalization_id": dataset.normalization.identity,
                "execution": {"device": str(device), "batch_size": batch_size,
                              "path_feature_execution": "torch_recompute" if profile_backend == "torch" else "dataset_cpu",
                              "torch_version": str(torch.__version__), "precision": "float32",
                              "amp": False, "matmul_tf32": False, "cudnn_tf32": False},
                "input_identity": dataset.input_identity, "code_identity": code_identity()}
    path = write_manifest(output_dir, manifest)
    result = {"manifest": str(path), "maps": len(records)}
    if template is not None:
        result["export"] = export_template(path, template, csv_path)
    return result
