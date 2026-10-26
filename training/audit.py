"""Read-only dataset and original three-stage baseline compatibility audit."""

import argparse
import ast
from collections import defaultdict
import csv
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

from data.loader import LunarGeometryDataset
from data.storage import file_identity


STAGES = ("train_first_UNet.py", "train_second_UNet.py", "train_residual_diffusion.py")


def _published_loader(root):
    path = root / "lunar_dataset.py"
    spec = importlib.util.spec_from_file_location("published_lunar_audit", path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module.LunarRadioMapDataset


def _baseline(root, data_root):
    """Parse tracked Python only; never import or execute baseline modules."""
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                             capture_output=True, check=True, timeout=30).stdout.decode().split("\0")
    if any(name not in tracked for name in STAGES):
        raise ValueError("baseline must contain the three tracked original training entries")
    imports, literals, identities = {}, {}, {}
    roots = set()
    for name in tracked:
        if not name.endswith(".py") or name.startswith("competition/"):
            continue
        path = root / name
        tree = ast.parse(path.read_text())
        imports[name] = []
        literals[name] = []
        identities[name] = file_identity(path, content_hash=True)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports[name].append({"line": node.lineno, "statement": ast.unparse(node)})
                modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                roots.update(module.split(".")[0] for module in modules if module)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.endswith((".pth", ".pt", ".ckpt")):
                literal = Path(node.value)
                literals[name].append({"line": node.lineno, "literal": node.value,
                    "exists": (literal if literal.is_absolute() else root / literal).is_file()})
    dependencies = {}
    for module in sorted(roots):
        if (root / module).exists() or (root / f"{module}.py").exists():
            dependencies[module] = "baseline_local_source"
        else:
            dependencies[module] = "locatable" if importlib.util.find_spec(module) is not None else "missing"
    weights = {name: (root / name).is_file() for name in (
        "results/train_k2net/best_k2_model.pth", "pretrained_models/k2unet/best_k2_model.pth",
        "pretrained_models/pmnet/best_pm_model.pt")}
    directories = {name: (data_root / name).is_dir() for name in
                   ("hm", "filt_hm", "tx", "rm415", "rm58", "k2_bin_415", "k2_bin_58")}
    blockers = [f"missing dependency: {name}" for name, status in dependencies.items() if status == "missing"]
    blockers += [f"missing weight: {name}" for name, present in weights.items() if not present]
    blockers += [f"missing original data layout: {name}" for name, present in directories.items() if not present]
    blockers += ["K²/filtered-terrain preprocessing provenance is not established by this audit",
                 "original RM numeric convention and competition packed-mask adaptation require verification",
                 "original random split/augmentation/launch paths require competition-specific adaptation"]
    return {"status": "blocked", "definition": "K² -> PMNet -> residual diffusion",
            "entrypoints": list(STAGES), "imports": imports, "weight_literals": literals,
            "source_identity": identities, "dependencies": dependencies, "required_weights": weights,
            "original_data_directories": directories, "blockers": blockers,
            "executed_training_entrypoints": False, "dependency_probe": "find_spec only; no import/ABI guarantee",
            "excluded_local_additions": "competition/ is not an original scoring or training source"}


def _template(root, dataset):
    manifest = json.loads((root / "manifest.json").read_text())
    sample_ids = manifest["sample_ids"]
    val = {row["sample_id"]: i for i,row in enumerate(dataset.rows)}
    # The published template subset omits hm_row; it is not a storage index.
    with (root / "subset_index.csv").open(newline="") as stream:
        subset = list(csv.DictReader(stream))
    if [row["sample_id"] for row in subset] != sample_ids or len(set(sample_ids)) != 100:
        raise ValueError("template subset/manifest sample identities mismatch")
    if any(any(dataset.rows[val[row["sample_id"]]].get(key) != value for key,value in row.items()) for row in subset):
        raise ValueError("template subset does not match val index")
    groups, count = defaultdict(set), 0
    with (root / "sample_submission.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["ID", "PL"]:
            raise ValueError("template header must be ID,PL")
        for row in reader:
            prefix, tail = row["ID"].split("_", 1)
            sid, pixel = tail.rsplit("_", 1)
            band, pixel = prefix.removeprefix("pl"), int(pixel)
            if prefix not in ("pl415", "pl58") or sid not in sample_ids or sid not in val or not 0 <= pixel < 65536:
                raise ValueError(f"invalid template identity: {row['ID']}")
            if pixel in groups[band, sid] or not np.isfinite(float(row["PL"])):
                raise ValueError("duplicate template ID or nonfinite placeholder")
            groups[band, sid].add(pixel)
            count += 1
    if count != manifest["rows"] or count != 800000 or len(groups) != 200:
        raise ValueError("template population mismatch")
    for (band, sid), pixels in groups.items():
        if len(pixels) != manifest["pixels_per_map"] or len(pixels) != 4000:
            raise ValueError("template pixel count mismatch")
        mask = np.unpackbits(dataset.store.array(f"mask{band}")[val[sid]], bitorder="big")
        if not mask[list(pixels)].all():
            raise ValueError("template selects invalid supervision pixels")
    return {"rows": count, "band_map_groups": len(groups), "scope": "public val format template",
            "manifest_source": manifest["source"], "prediction_or_score": False}


def run_audit(data_root, baseline_root):
    data_root, baseline_root = Path(data_root).resolve(), Path(baseline_root).resolve()
    report = {"checks": [], "scope": "read_only_compatibility",
              "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                              "numpy": np.__version__, "torch": str(torch.__version__), "cuda_training_tested": False}}

    def check(name, action):
        try:
            value = action()
            report["checks"].append({"name": name, "pass": True})
            return value
        except Exception as exc:
            report["checks"].append({"name": name, "pass": False, "error": f"{type(exc).__name__}: {exc}"})
            return None

    report["source_identity"] = check("published_sources", lambda: {
        name: file_identity(data_root / name, content_hash=True)
        for name in ("metadata.json", "lunar_dataset.py", "manifest.json", "sample_submission.csv")})
    published = check("published_loader", lambda: _published_loader(data_root))
    datasets = {}
    report["samples"] = []
    for split in ("train", "val"):
        ds = check(f"project/{split}", lambda: LunarGeometryDataset(data_root, split))
        datasets[split] = ds

        def parity():
            if ds is None or published is None:
                raise ValueError("required official/project parity cannot run")
            official = published(str(data_root), split=split, band="both", normalize=False,
                                 augment=False, return_name=True, return_mask=True)
            if len(official) != len(ds):
                raise ValueError("official/project length mismatch")
            for group in ("single", "multi"):
                i = next(i for i,r in enumerate(ds.rows) if r["group"] == group
                         and (group == "single" or r["tx_index"] == "17"))
                for b, band in enumerate(ds.bands):
                    item = ds[b*len(ds.rows)+i]
                    x, y, mask, name = official[b*len(ds.rows)+i]
                    for key, expected in (("raw_dem_m", x[0:1]), ("tx_map", x[1:2]),
                                          ("target_db", y), ("valid_mask", mask.bool())):
                        torch.testing.assert_close(item[key], expected, rtol=0, atol=0)
                    if name != f"{item['sample_id']}_{band}":
                        raise ValueError("official sample/band identity mismatch")
                    report["samples"].append({"split": split, "group": group, "band": band, "sample_id": item["sample_id"]})
            return {"items": len(ds), "input_identity": ds.input_identity,
                    "supervision_identity": ds.supervision_identity}

        report[split] = check(f"official_parity/{split}", parity)
    report["template"] = check("complete_template_mapping", lambda: _template(data_root, datasets["val"]))
    report["baseline"] = check("baseline_static_sources", lambda: _baseline(baseline_root, data_root))
    report["passed"] = all(check["pass"] for check in report["checks"])
    report["notes"] = ["Required checks that cannot run are failures, never silently omitted.",
                       "A dependency/layout blockers are reported separately; A was not trained.",
                       "Scoring source is published documentation plus project reference tests, not an official scoring implementation."]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if any(output.is_relative_to(Path(root).resolve()) for root in (args.data_root, args.baseline_root)):
        parser.error("audit output must be outside both read-only source roots")
    if output.exists():
        parser.error("audit output already exists")
    report = run_audit(args.data_root, args.baseline_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": report["passed"], "checks": len(report["checks"]),
                      "baseline_status": (report["baseline"] or {}).get("status"), "output": str(output)}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
