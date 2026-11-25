"""Compare single-frequency checkpoints on paired validation scenes and raw requests."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data.features import BAND_FREQUENCIES_HZ
from models.network import forward_batch
from training.benchmark import benchmark_case, runtime_info
from training.config import resolve_config
from training.error_analysis import dilate_square, target_jump
from training.frequency_checkpoint import load_inference
from training.losses import check_frequency_pairs
from training.prediction import destination, full_precision, publish
from training.validation_population import classify_coverage, dataset_source_identity


def edge_counts(target, prediction, valid, narrow, near):
    """Signed, same-axis matches; the tolerance changes location only."""
    counts = Counter()
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        ok = valid[a] & valid[b]
        region = narrow[a] | narrow[b]
        dt = target[b] - target[a]
        dp = prediction[b] - prediction[a]
        flat = ok & ~near[a] & ~near[b]
        counts.update(flat_pairs=int(flat.sum()), flat_false_jumps=int((flat & (np.abs(dp) >= 5)).sum()))
        for sign in (-1, 1):
            truth = ok & (sign * dt >= 5)
            hit = ok & (sign * dp >= 5)
            exact = truth & hit & region
            nearby_truth = dilate_square(truth)
            counts.update(truth=int((truth & region).sum()), predicted=int((hit & region).sum()),
                          exact=int(exact.sum()), recall2=int((truth & region & dilate_square(hit)).sum()),
                          precision2=int((hit & region & nearby_truth).sum()),
                          gt_amplitude=float(np.abs(dt[exact]).sum(dtype=np.float64)),
                          pred_amplitude=float(np.abs(dp[exact]).sum(dtype=np.float64)))
    return counts


def edge_report(counts):
    result = dict(counts)
    for key, numerator, denominator in (
        ("recall", "exact", "truth"), ("precision", "exact", "predicted"),
        ("recall_radius2", "recall2", "truth"), ("precision_radius2", "precision2", "predicted"),
        ("matched_gt_db", "gt_amplitude", "exact"), ("matched_prediction_db", "pred_amplitude", "exact"),
        ("flat_false_jump_rate", "flat_false_jumps", "flat_pairs"),
    ):
        result[key] = counts[numerator] / counts[denominator] if counts[denominator] else None
    return result


def add_region(totals, name, error, selected):
    values = error[selected]
    totals[name].update(pixels=values.size, sse=float(np.square(values).sum(dtype=np.float64)))


@torch.inference_mode()
def evaluate(model, ds, device, limit, pairs_per_batch):
    if ds.raw_dataset.profile_store is None:
        raise ValueError("clearance profiles are required for the regional comparison")
    n = len(ds.rows)
    size = n if limit is None else min(n, limit)
    order = [index for row in range(size) for index in (row, n + row)]
    loader = DataLoader(Subset(ds, order), batch_size=2 * pairs_per_batch)
    regions, edges = defaultdict(Counter), defaultdict(Counter)
    seen = []
    with full_precision():
        for batch in loader:
            check_frequency_pairs(batch["band"], batch["sample_id"], batch["augmentation_code"])
            p = forward_batch(model, batch, device=device)[:, 0].cpu().double().numpy()
            valid = batch["valid_mask"][:, 0].numpy()
            y = np.where(valid, batch["target_db"][:, 0].numpy(), 0.).astype(np.float64)
            error = p - y
            for j, band in enumerate(batch["band"]):
                seen.append((band, batch["sample_id"][j]))
                reference = batch["raw_path_features"][j, 1].numpy()
                rho = reference * np.sqrt(BAND_FREQUENCIES_HZ[band] / 1e9)
                rr, cc = np.ogrid[:rho.shape[0], :rho.shape[1]]
                interior = ((rr - int(batch["tx_row"][j]))**2 + (cc - int(batch["tx_col"][j]))**2) > 1
                narrow = interior & (rho >= 0) & (rho < .6)
                ok = valid[j]
                near = dilate_square(target_jump(y[j], ok)[0] >= 5)
                gap = dilate_square(~ok)
                edges[band].update(edge_counts(y[j], p[j], ok, narrow, near))
                for name, selected in (("all", ok), ("narrow_edge", ok & narrow & near),
                                       ("gap", ok & gap), ("away_from_gap", ok & ~gap)):
                    add_region(regions, f"{band}/{name}", error[j], selected)
                for label, subset in (("gap", gap), ("away_from_gap", ~gap)):
                    add_region(regions, f"{band}/{label}/edge", error[j], ok & subset & near)
                    add_region(regions, f"{band}/{label}/flat", error[j], ok & subset & ~near)
                if band == "58":
                    joint = ok & valid[j - 1]
                    delta = error[j] - error[j - 1]
                    for name, selected in (("all", joint), ("blocked", joint & interior & (rho < 0)),
                                           ("open", joint & interior & (rho >= .6))):
                        add_region(regions, f"frequency_difference/{name}", delta, selected)
    for region in regions.values():
        region["rmse_db"] = (float(np.sqrt(region["sse"] / region["pixels"])) if region["pixels"] else None)
    scores = [regions[f"{band}/all"]["rmse_db"] for band in ds.bands]
    return {**classify_coverage(seen, dataset_source_identity(ds), limited=size < n),
            "pairs": size, "equal_band_rmse_db": sum(scores)/2 if None not in scores else None,
            "regions": dict(regions), "narrow_edges": {b: edge_report(c) for b, c in edges.items()}}


def time_requests(model, ds, cfg, device):
    samples = Path(__file__).resolve().parents[1] / "diagnostic_samples.json"
    rows = {r["sample_id"]: r for r in ds.rows}
    results = []
    for sample in json.loads(samples.read_text()):
        row = rows[sample["sample_id"]]
        dem = ds.raw_dataset.store.array("hm")[int(row["hm_row"])]
        timing, _ = benchmark_case(model, dem, (int(row["tx_row"]), int(row["tx_col"])), sample["band"],
                                   ds.normalization, cfg, device=device,
                                   prepare_options={"profile_backend": "torch", "profile_device": device})
        results.append({"sample_id": row["sample_id"], **timing})
    durations = np.concatenate([r["raw_to_cpu"]["milliseconds"] for r in results])
    return {"runtime": runtime_info(device), "requests": results,
            "median_ms": float(np.median(durations)), "p95_ms": float(np.percentile(durations, 95)),
            "maximum_ms": float(durations.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="evaluate this run's validation-selected best.pt")
    source.add_argument("--checkpoint", type=Path, help="explicit checkpoint for diagnostics")
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pairs-per-batch", type=int, default=1)
    parser.add_argument("--limit-pairs", type=int)
    parser.add_argument("--time-requests", action="store_true", help="time six fixed official requests end to end")
    parser.add_argument("--output", type=Path, help="new JSON file; defaults to stdout")
    args = parser.parse_args()
    if args.pairs_per_batch < 1 or (args.limit_pairs is not None and args.limit_pairs < 1):
        parser.error("batch and limit must be positive")
    checkpoint = args.run_dir / "best.pt" if args.run_dir else args.checkpoint
    model, ds, state = load_inference(checkpoint, data_root=args.data_root, cache_dir=args.cache_dir,
                                      split="val", device=args.device, supervised=True)
    cfg = resolve_config(overrides=state["config"])
    epoch = state["epoch"]
    del state
    output = destination(args.output, ds.root) if args.output else None
    report = evaluate(model, ds, args.device, args.limit_pairs, args.pairs_per_batch)
    report["checkpoint"] = str(checkpoint.resolve())
    report["checkpoint_epoch"] = epoch
    if args.time_requests:
        report["latency"] = time_requests(model, ds, cfg, args.device)
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if output:
        publish(output, lambda f: f.write(serialized.encode()))
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
