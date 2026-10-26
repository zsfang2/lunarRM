"""Read-only access to official consolidated array layouts."""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np


GRID = (256, 256)
BANDS = ("415", "58")


def split_paths(root, split):
    root = Path(root).resolve()
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split: {split}")
    if (root / f"{split}_index.csv").is_file():
        directory, prefix = root, f"{split}_"
    elif (root / split / "index.csv").is_file():
        directory, prefix = root / split, ""
    else:
        raise FileNotFoundError(f"no official index for split {split!r} in {root}")
    return {name: directory / f"{prefix}{name}{'.csv' if name == 'index' else '.npy'}"
            for name in ("index", "hm", "pl415", "pl58", "mask415", "mask58")}


def read_index(path):
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "terrain_id", "hm_row", "tx_row", "tx_col", "tx_index", "group"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"index missing required columns: {sorted(required - set(reader.fieldnames or ())) }")
        rows = list(reader)
    if not rows:
        raise ValueError("index is empty")
    return rows


def file_identity(path, *, content_hash=False):
    """Array identity uses header plus file version, not a full content checksum."""
    path = Path(path)
    st = path.stat()
    result = {"size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    if content_hash:
        result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def open_array(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def validate_index_rows(rows, terrain_count, errors, split):
    sample_ids, terrains, terrain_to_hm, hm_to_terrain = set(), set(), {}, {}
    for i, row in enumerate(rows):
        sid, tid = row["sample_id"], row["terrain_id"]
        if not sid or not tid:
            errors.append(f"{split} row {i}: empty sample/terrain identity")
        if sid in sample_ids:
            errors.append(f"{split} row {i}: duplicate sample_id {sid}")
        sample_ids.add(sid)
        terrains.add(tid)
        try:
            h, r, c = (int(row[k]) for k in ("hm_row", "tx_row", "tx_col"))
            if not 0 <= h < terrain_count:
                errors.append(f"{split} row {i}: hm_row out of bounds")
            if not (0 <= r < GRID[0] and 0 <= c < GRID[1]):
                errors.append(f"{split} row {i}: TX out of bounds")
            if terrain_to_hm.setdefault(tid, h) != h or hm_to_terrain.setdefault(h, tid) != tid:
                errors.append(f"{split} row {i}: inconsistent terrain/hm_row mapping")
        except (ValueError, TypeError):
            errors.append(f"{split} row {i}: invalid hm_row or TX integer")
    if set(hm_to_terrain) != set(range(terrain_count)):
        errors.append(f"{split}: hm_row coverage does not match heightmaps")
    return terrains


class InputArrayStore:
    """Read-only input storage; supervision is attached explicitly by its caller.

    Both bands address the same index row. Optional legacy per-band path columns
    are identity assertions only, never alternate sources for consolidated data.
    Input identity excludes PL/masks, permitting independent inference loading.
    """

    def __init__(self, root, split):
        self.root, self.split = Path(root).resolve(), split
        self.paths = split_paths(self.root, split)
        self.rows = read_index(self.paths["index"])
        self._arrays, self._pid = {}, os.getpid()
        hm = open_array(self.paths["hm"])
        if hm.ndim != 3 or hm.shape[1:] != GRID or hm.dtype != np.dtype("float32"):
            raise ValueError("hm: expected (terrains,256,256) float32")
        errors = []
        terrains = validate_index_rows(self.rows, len(hm), errors, split)
        tx_keys, groups = set(), {}
        for i, row in enumerate(self.rows):
            try:
                tx_index = int(row["tx_index"])
                key = (row["terrain_id"], tx_index)
                if tx_index < 0 or key in tx_keys:
                    errors.append(f"{split} row {i}: invalid/duplicate terrain TX identity")
                tx_keys.add(key)
                if row["sample_id"] != f"{row['terrain_id']}_{tx_index:02d}":
                    errors.append(f"{split} row {i}: sample_id does not match terrain/TX identity")
            except (ValueError, TypeError):
                errors.append(f"{split} row {i}: invalid tx_index")
            if row["group"] not in ("single", "multi") or groups.setdefault(row["terrain_id"], row["group"]) != row["group"]:
                errors.append(f"{split} row {i}: invalid/inconsistent terrain group")
            for band in BANDS:
                if f"pl{band}" in row:
                    path = Path(row[f"pl{band}"])
                    if path.name != f"pl_{row['sample_id']}.npy" or path.parent.name != f"pl{band}":
                        errors.append(f"{split} row {i}: mismatched band {band} identity")
        sample_ids = {r["sample_id"] for r in self.rows}
        for other in ("train", "val", "test"):
            if other == split:
                continue
            try:
                other_paths = split_paths(self.root, other)
            except FileNotFoundError:
                continue
            other_rows = read_index(other_paths["index"])
            if terrains & {r["terrain_id"] for r in other_rows} or sample_ids & {r["sample_id"] for r in other_rows}:
                errors.append(f"{split}/{other}: terrain/sample overlap")
        if errors:
            raise ValueError("; ".join(errors[:10]))
        self.input_identity = {"split": split, "files": {
            "metadata.json": file_identity(self.root / "metadata.json", content_hash=True),
            str(self.paths["index"].relative_to(self.root)): file_identity(self.paths["index"], content_hash=True),
            str(self.paths["hm"].relative_to(self.root)): self._array_identity("hm", hm)}}
        self.supervision_identity = {"split": split, "files": {}}
        self._allowed = {"hm"}

    def _array_identity(self, field, array):
        return {**file_identity(self.paths[field]), "shape": list(array.shape), "dtype": str(array.dtype)}

    def validate_input_identity(self):
        """Reject input files changed after this view was constructed."""
        for name, expected in self.input_identity["files"].items():
            actual = file_identity(self.root / name, content_hash="sha256" in expected)
            if any(actual[key] != expected[key] for key in actual):
                raise ValueError(f"input identity changed: {name}")

    def attach_supervision(self, bands):
        if self.split == "test":
            raise ValueError("test supervision is withheld")
        for band in bands:
            for kind in ("pl", "mask"):
                field = f"{kind}{band}"
                array = open_array(self.paths[field])
                shape = (len(self.rows), 8192) if kind == "mask" else (len(self.rows), *GRID)
                dtype = np.dtype("uint8" if kind == "mask" else "float16")
                if array.shape != shape or array.dtype != dtype:
                    raise ValueError(f"{field}: expected {shape} {dtype}, got {array.shape} {array.dtype}")
                self.supervision_identity["files"][str(self.paths[field].relative_to(self.root))] = self._array_identity(field, array)
                self._allowed.add(field)

    def array(self, field):
        if field not in self._allowed:
            raise ValueError(f"field {field!r} is not enabled for this storage view")
        if self._pid != os.getpid():
            self._arrays, self._pid = {}, os.getpid()
        if field not in self._arrays:
            self._arrays[field] = open_array(self.paths[field])
        return self._arrays[field]

    def __getstate__(self):
        return {**self.__dict__, "_arrays": {}, "_pid": None}
