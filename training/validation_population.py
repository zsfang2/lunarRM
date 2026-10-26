"""Frozen published validation identity contract, independent of run subsets."""

import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from data.storage import file_identity


CONTRACT = "official-dual-band-v1"


def pair_digest(pairs):
    return hashlib.sha256(json.dumps(sorted(pairs), separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def _population():
    data = json.loads(Path(__file__).with_suffix(".json").read_text())
    ids = data["sample_ids"]
    if (data["format_version"] != 1 or data["bands"] != ["415", "58"] or data["items"] != 4660
            or len(ids) != 2330 or len(set(ids)) != 2330):
        raise ValueError("invalid frozen official validation population")
    pairs = [(b,sid) for b in data["bands"] for sid in ids]
    if pair_digest(pairs) != data["pairs_sha256"]:
        raise ValueError("frozen official population identity mismatch")
    return data


def load_population():
    return copy.deepcopy(_population())


def dataset_source_identity(dataset):
    """Read only metadata/index; callers validate their live array identities."""
    raw = getattr(dataset, "raw_dataset", dataset)
    store = getattr(raw, "store", None)
    if store is None:
        return {}
    return {"metadata": file_identity(raw.root / "metadata.json", content_hash=True)["sha256"],
            "index": file_identity(store.paths["index"], content_hash=True)["sha256"]}


def classify_coverage(pairs, source_sha256, *, limited):
    population = _population()
    pairs = [tuple(pair) for pair in pairs]
    if len(set(pairs)) != len(pairs):
        raise ValueError("duplicate evaluation identity")
    official = source_sha256 == population["source_sha256"]
    required = {(b,sid) for b in population["bands"] for sid in population["sample_ids"]}
    if official:
        if set(pairs) - required:
            raise ValueError("unexpected official validation identity")
        if not limited and set(pairs) != required:
            raise ValueError("incomplete official validation population; request a subset explicitly")
    exact = official and set(pairs) == required and len(pairs) == population["items"]
    return {"scope": ("subset" if limited else "full") if official else "synthetic",
            "validation_contract": CONTRACT,
            "coverage": {"population": population["name"], "official_source": official,
                         "source_sha256": dict(source_sha256), "official_items": population["items"],
                         "exact_official_pairs": exact, "pairs_sha256": pair_digest(pairs)}}


def require_full_coverage(report):
    population = _population()
    coverage = report.get("coverage", {})
    if (report.get("validation_contract") != CONTRACT or report.get("scope") != "full"
            or report.get("items_seen") != population["items"] or report.get("items_expected") != population["items"]
            or coverage.get("official_source") is not True or coverage.get("exact_official_pairs") is not True
            or coverage.get("population") != population["name"]
            or coverage.get("source_sha256") != population["source_sha256"]
            or coverage.get("pairs_sha256") != population["pairs_sha256"]):
        raise ValueError("best selection requires the complete frozen official dual-band validation population")
