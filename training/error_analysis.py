"""Inference-only error analysis of a fixed checkpoint and the full val split.

Full-raster statistics use every valid label pixel. Terrain visibility uses
1024 uniformly sampled raster pixels per input row, chosen without labels or
predictions, with one-metre bilinear terrain profiles. Nothing is trained.
"""
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/lunarrm_mpl")
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
from training.frequency_checkpoint import load_inference
from training.prediction import full_precision
from models.network import forward_batch
from data.features import BAND_FREQUENCIES_HZ

BANDS = ("415", "58")
BAND_LABEL = {"415": "415 MHz", "58": "5775 MHz"}
DISTANCE_EDGES = np.array([50., 100., 150., 200., 300.])
DISTANCE_LABELS = ["<50", "50-100", "100-150", "150-200", "200-300", ">=300"]
SLOPE_EDGES = np.array([5., 15., 30., 45.])
SLOPE_LABELS = ["<5", "5-15", "15-30", "30-45", ">=45"]
JUMP_EDGES = np.array([1., 3., 5., 10., 20.])
JUMP_LABELS = ["<1", "1-3", "3-5", "5-10", "10-20", ">=20"]
TARGET_EDGES = np.array([60., 80., 100., 120., 140., 160., 200.])
TARGET_LABELS = ["<60", "60-80", "80-100", "100-120", "120-140", "140-160", "160-200", ">=200"]
HIST_STEP = .05
HIST_BINS = 4001


class Accumulator:
    def __init__(self, labels):
        self.labels = labels
        self.count = np.zeros(len(labels), dtype=np.int64)
        self.sse = np.zeros(len(labels), dtype=np.float64)
        self.sae = np.zeros(len(labels), dtype=np.float64)
        self.signed = np.zeros(len(labels), dtype=np.float64)

    def add(self, category, error):
        category = np.asarray(category, dtype=np.int64).ravel()
        error = np.asarray(error, dtype=np.float64).ravel()
        assert category.shape == error.shape and np.isfinite(error).all()
        if not error.size:
            return
        assert category.min() >= 0 and category.max() < len(self.labels)
        self.count += np.bincount(category, minlength=len(self.labels))
        self.sse += np.bincount(category, weights=error**2, minlength=len(self.labels))
        self.sae += np.bincount(category, weights=np.abs(error), minlength=len(self.labels))
        self.signed += np.bincount(category, weights=error, minlength=len(self.labels))

    def report(self):
        n, sse = int(self.count.sum()), float(self.sse.sum())
        return [{"label": label, "pixels": int(c), "pixel_fraction": float(c/n) if n else None,
                 "sse": float(q), "sse_fraction": float(q/sse) if sse else None,
                 "rmse_db": float(np.sqrt(q/c)) if c else None,
                 "mae_db": float(a/c) if c else None, "bias_db": float(b/c) if c else None}
                for label, c, q, a, b in zip(self.labels, self.count, self.sse, self.sae, self.signed)]


def dilate_square(value, radius=2):
    """Boolean Chebyshev-radius dilation, padding outside the raster as false."""
    value = np.asarray(value, dtype=bool)
    if radius == 0:
        return value.copy()
    h, w = value.shape
    padded = np.pad(value, ((radius, radius), (0, 0)))
    vertical = np.logical_or.reduce([padded[i:i+h] for i in range(2*radius+1)])
    padded = np.pad(vertical, ((0, 0), (radius, radius)))
    return np.logical_or.reduce([padded[:, i:i+w] for i in range(2*radius+1)])


def target_jump(target, valid):
    """Largest absolute jump to a valid 4-neighbor, excluding invalid pairs."""
    jump = np.zeros(target.shape, dtype=np.float32)
    neighbor = np.zeros(target.shape, dtype=bool)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        selected = valid[a] & valid[b]
        delta = np.zeros(selected.shape, dtype=np.float32)
        delta[selected] = np.abs(target[a][selected]-target[b][selected])
        jump[a] = np.maximum(jump[a], delta)
        jump[b] = np.maximum(jump[b], delta)
        neighbor[a] |= selected
        neighbor[b] |= selected
    return jump, neighbor


def profiles(dem, tx, indices, geometry):
    """Minimum interior terrain clearance; no dependence on labels/predictions."""
    spacing = geometry["spacing_m"]
    tx_agl, rx_agl = geometry["tx_agl_m"], geometry["rx_agl_m"]
    dem = np.asarray(dem, dtype=np.float64)
    tr, tc = tx
    rr, cc = np.unravel_index(indices, dem.shape)
    horizontal = np.hypot(rr-tr, cc-tc)*spacing
    dz = dem[rr, cc]+rx_agl-dem[tr, tc]-tx_agl
    slant = np.hypot(horizontal, dz)
    steps = np.maximum(1, np.ceil(horizontal).astype(np.int64))
    clear = np.zeros(len(indices), dtype=np.float64)
    scaled = np.zeros(len(indices), dtype=np.float64)
    for start in range(0, len(indices), 64):
        end = min(start+64, len(indices))
        s = steps[start:end]
        if s.max() <= 1:
            continue
        j = np.arange(1, s.max(), dtype=np.float64)[None, :]
        interior = j < s[:, None]
        t = np.minimum(j/s[:, None], 1.)
        y = tr+(rr[start:end]-tr)[:, None]*t
        x = tc+(cc[start:end]-tc)[:, None]*t
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        y1, x1 = np.minimum(y0+1, dem.shape[0]-1), np.minimum(x0+1, dem.shape[1]-1)
        wy, wx = y-y0, x-x0
        terrain = dem[y0, x0]*(1-wy)*(1-wx)+dem[y1, x0]*wy*(1-wx)+dem[y0, x1]*(1-wy)*wx+dem[y1, x1]*wy*wx
        line = dem[tr, tc]+tx_agl+(dem[rr[start:end], cc[start:end]]+rx_agl-dem[tr, tc]-tx_agl)[:, None]*t
        gap = line-terrain
        denom = np.sqrt(slant[start:end, None]*t*(1-t))
        ratio = np.full_like(gap, np.inf)
        np.divide(gap, denom, out=ratio, where=interior & (denom > 0))
        clear[start:end] = np.where(s <= 1, 0., np.min(np.where(interior, gap, np.inf), axis=1))
        scaled[start:end] = np.where(s <= 1, 0., np.min(ratio, axis=1))
    return {"indices": np.asarray(indices), "clearance_m": clear, "scaled_fresnel": scaled, "interior": steps > 1}


def check_math():
    target = np.zeros((8, 8), dtype=np.float32)
    valid = np.ones((8, 8), bool)
    target[3, 3], valid[3, 3] = 999., False
    jump, _ = target_jump(target, valid)
    assert np.max(jump) == 0
    target[3, 3] = 0
    valid[:] = True
    target[:, 4:] = 10
    jump, _ = target_jump(target, valid)
    assert np.all(jump[:, 3:5] == 10) and np.all(jump[:, :3] == 0)
    single = np.zeros((7, 7), bool)
    single[3, 3] = True
    assert dilate_square(single).sum() == 25
    geom = {"spacing_m": 1., "tx_agl_m": 3., "rx_agl_m": 1.}
    dem = np.zeros((8, 8))
    p = profiles(dem, (3, 0), np.array([3*8+7]), geom)
    assert p["clearance_m"][0] > 0
    dem[:, 4] = 20
    p = profiles(dem, (3, 0), np.array([3*8+7]), geom)
    assert p["clearance_m"][0] < 0


def make_groups():
    return {"total": Accumulator(["all_valid"]),
            "distance_3d_m": Accumulator(DISTANCE_LABELS),
            "slope_degrees": Accumulator(SLOPE_LABELS),
            "target_neighbor_jump_db": Accumulator(JUMP_LABELS+["no_valid_neighbor"]),
            "target_pathloss_db": Accumulator(TARGET_LABELS),
            "near_target_boundary": Accumulator(["smooth_or_far", "within_2px_of_jump_ge5db"]),
            "near_invalid_label": Accumulator(["far_from_invalid", "within_2px_of_invalid"]),
            "geometry_group": Accumulator(["single", "multi"]),
            "los_sampled": Accumulator(["LoS", "NLoS"]),
            "los_by_distance_sampled": Accumulator([f"{l}/{d}m" for l in ("LoS", "NLoS") for d in DISTANCE_LABELS]),
            "los_by_boundary_sampled": Accumulator(["LoS/smooth", "LoS/boundary", "NLoS/smooth", "NLoS/boundary"]),
            "fresnel_sampled": Accumulator(["blocked", "LoS_clearance_below_0.6_radius", "LoS_clearance_ge_0.6_radius", "no_interior_profile"])}


def top_fraction_from_hist(count, sse, fraction):
    target = fraction*count.sum()
    remaining, contribution, threshold = target, 0., None
    for i in range(len(count)-1, -1, -1):
        if not count[i]:
            continue
        take = min(remaining, count[i])
        contribution += sse[i]*take/count[i]
        remaining -= take
        threshold = i*HIST_STEP
        if remaining <= 1e-6:
            break
    return {"pixel_fraction": fraction, "sse_fraction_approx": float(contribution/sse.sum()),
            "absolute_error_threshold_db_approx": threshold}


def render_overviews(report, per_map, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"415": "#2878b5", "58": "#e37922"}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    names = [("distance_3d_m", "3D Tx-Rx distance (m)"), ("slope_degrees", "Local terrain slope (degrees)"),
             ("target_neighbor_jump_db", "Largest valid-neighbor label jump (dB)")]
    for col, (key, title) in enumerate(names):
        for band in BANDS:
            records = report["bands"][band]["groups"][key]
            if key == "target_neighbor_jump_db":
                records = records[:-1]
            x = np.arange(len(records))
            axes[0, col].plot(x, [r["rmse_db"] for r in records], "o-", color=colors[band], label=BAND_LABEL[band])
            axes[1, col].plot(x, [100*r["sse_fraction"] for r in records], "o-", color=colors[band], label=BAND_LABEL[band])
            for ax in axes[:, col]:
                ax.set_xticks(x, [r["label"] for r in records], rotation=25)
                ax.grid(alpha=.2)
                ax.set_xlabel(title)
        axes[0, col].set_ylabel("RMSE (dB)")
        axes[1, col].set_ylabel("Share of band squared error (%)")
        axes[0, col].legend()
    fig.suptitle("Full validation: conditional error and contribution to squared error", fontsize=15)
    fig.savefig(out / "regions_by_band.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
    for band in BANDS:
        hist = report["bands"][band]["error_histogram"]
        count, sse = np.array(hist["count"]), np.array(hist["sse"])
        centers = (np.arange(len(count))+.5)*HIST_STEP
        axes[0, 0].plot(centers, 100*np.cumsum(count)/count.sum(), color=colors[band], label=BAND_LABEL[band])
        axes[0, 1].plot(100*np.cumsum(count[::-1])/count.sum(), 100*np.cumsum(sse[::-1])/sse.sum(), color=colors[band], label=BAND_LABEL[band])
        values = sorted(r["rmse_db"] for r in per_map if r["band"] == band)
        axes[0, 2].plot(values, 100*np.arange(1, len(values)+1)/len(values), color=colors[band], label=BAND_LABEL[band])
        for j, key in enumerate(("near_target_boundary", "near_invalid_label", "los_sampled")):
            records = report["bands"][band]["groups"][key]
            x = np.arange(2)+(0 if band == "415" else .36)
            bars = axes[1, j].bar(x, [r["rmse_db"] or 0 for r in records], width=.33, color=colors[band], label=BAND_LABEL[band])
            for bar, rec in zip(bars, records):
                axes[1, j].annotate(f"{100*rec['pixel_fraction']:.1f}% px\n{100*rec['sse_fraction']:.1f}% SSE", (bar.get_x()+bar.get_width()/2, bar.get_height()), ha="center", va="bottom", fontsize=8)
            axes[1, j].set_xticks(np.arange(2)+.18, {"near_target_boundary": ["Away from boundary", "Near label boundary"], "near_invalid_label": ["Away from invalid", "Near invalid label"], "los_sampled": ["LoS", "NLoS"]}[key])
            axes[1, j].set_ylabel("RMSE (dB)")
            axes[1, j].set_title("1024 uniform pixels/input row" if key == "los_sampled" else "Full valid population")
            axes[1, j].margins(y=.25)
    axes[0, 0].set(xlim=(0, 30), ylim=(0, 100), xlabel="Absolute error (dB)", ylabel="Cumulative valid pixels (%)", title="Pixel error distribution")
    axes[0, 1].set(xlim=(0, 30), ylim=(0, 100), xlabel="Highest-error pixels (% of valid pixels)", ylabel="Cumulative squared error (%)", title="Concentration of error")
    axes[0, 2].set(xlabel="Per-map valid-pixel RMSE (dB)", ylabel="Cumulative maps (%)", title="Distribution across 2330 maps/band")
    for ax in axes.ravel():
        ax.legend(fontsize=8)
        ax.grid(alpha=.15, axis="y")
    fig.suptitle("Full validation: error diagnosis", fontsize=15)
    fig.savefig(out / "diagnostic_overview.png", dpi=160)
    plt.close(fig)


def render_examples(model, dataset, per_map, out, device, fixed_examples=None):
    import matplotlib.pyplot as plt
    chosen = []
    for band in BANDS:
        candidates = sorted((r for r in per_map if r["band"] == band), key=lambda r:r["rmse_db"])
        for name, i in (("median", len(candidates)//2), ("p90", int(.9*(len(candidates)-1))), ("worst", len(candidates)-1)):
            chosen.append((name, candidates[i]))
    if fixed_examples is not None:
        by_identity = {(r["band"], r["sample_id"]): r for r in per_map}
        chosen = [(r["kind"], by_identity[(r["band"], r["sample_id"])]) for r in fixed_examples]
    artifacts = []
    for name, record in chosen:
        item = dataset[record["dataset_index"]]
        batch = {"features": item["features"][None], "baseline_db": item["baseline_db"][None],
                 "frequency_hz": torch.tensor([item["frequency_hz"]], dtype=torch.float64)}
        with full_precision(), torch.inference_mode():
            pred = forward_batch(model, batch, device=device).cpu().numpy()[0, 0]
        gt, mask, dem = (item[k].numpy()[0] for k in ("target_db", "valid_mask", "raw_dem_m"))
        error = pred.astype(np.float64)-gt.astype(np.float64)
        jump, _ = target_jump(gt, mask)
        edge = dilate_square((jump >= 5) & mask) & mask
        cmap = plt.get_cmap("viridis").with_extremes(bad="#d4d4d4")
        errcmap = plt.get_cmap("magma").with_extremes(bad="#d4d4d4", over="#49e3df")
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), layout="constrained")
        panels = [(dem, "DEM (m)", "terrain", 0, 496), (np.ma.array(gt, mask=~mask), "Ground truth (dB)", cmap, 20, 228),
                  (np.ma.array(pred, mask=~mask), "Prediction (dB)", cmap, 20, 228),
                  (np.ma.array(error, mask=~mask), "Signed error: prediction - label (dB)", plt.get_cmap("coolwarm").with_extremes(bad="#d4d4d4"), -20, 20),
                  (np.ma.array(np.abs(error), mask=~mask), "Absolute error (dB); cyan >20", errcmap, 0, 20),
                  (np.ma.array(edge.astype(float), mask=~mask), "Near label jump >=5 dB (radius 2 px)", plt.get_cmap("gray_r").with_extremes(bad="#d4d4d4"), 0, 1)]
        for ax, (v, title, cm, lo, hi) in zip(axes.ravel(), panels):
            im = ax.imshow(v, origin="upper", cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
            ax.plot(item["tx_col"], item["tx_row"], "rx", markersize=7)
            ax.set_title(title, fontsize=10)
            fig.colorbar(im, ax=ax, shrink=.8, extend="both" if "error" in title else "neither")
        fig.suptitle(f"{name.upper()} | {record['sample_id']} | {BAND_LABEL[record['band']]} | RMSE {record['rmse_db']:.3f}, MAE {record['mae_db']:.3f} dB\nExample set recorded in metrics.json; gray = invalid label", fontsize=12)
        stem = f"{record['band']}_{name}_{record['sample_id']}"
        fig.savefig(out / f"{stem}.png", dpi=160)
        plt.close(fig)
        np.savez_compressed(out / f"{stem}.npz", prediction_db=pred, target_db=gt, valid_mask=mask, dem_m=dem, near_target_boundary=edge)
        artifacts.append({"kind": name, **record, "png": f"{stem}.png"})
    return artifacts


def render_fresnel(d, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    labels = ["Blocked (NLoS)", "LoS, narrow clearance", "LoS, clear Fresnel zone"]
    for offset, band, color in ((-.19, "415", "#2878b5"), (.19, "58", "#e37922")):
        rows = d["bands"][band]["groups"]["fresnel_sampled"][:3]
        for ax, key, factor in zip(axes, ("rmse_db", "pixel_fraction", "sse_fraction"), (1, 100, 100)):
            bars = ax.bar(np.arange(3)+offset, [(r[key] or 0)*factor for r in rows], width=.36, color=color, label="415 MHz" if band == "415" else "5775 MHz")
            for bar in bars:
                ax.annotate(f"{bar.get_height():.2f}", (bar.get_x()+bar.get_width()/2, bar.get_height()), ha="center", va="bottom", fontsize=9)
    for ax, title, ylabel in zip(axes, ("Conditional error", "Population size", "Contribution to squared error"), ("RMSE (dB)", "Sampled valid pixels (%)", "Sampled band squared error (%)")):
        ax.set_xticks(np.arange(3), labels, rotation=18)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.grid(alpha=.15, axis="y")
        ax.margins(y=.15)
    fig.suptitle("Terrain profile diagnosis: LoS clearance threshold = 0.6 first-Fresnel radius\n1024 uniform pixels per input row; both bands; descriptive association", fontsize=13)
    fig.savefig(out / "fresnel_regions.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--examples", type=Path, help="fixed example identities for paired comparisons")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check_math()
    if args.self_check:
        print("Diagnostic math checks passed.")
        return
    if not args.checkpoint or not args.output_dir:
        parser.error("--checkpoint and --output-dir are required")
    out = args.output_dir.resolve()
    checkpoint = Path(args.checkpoint).resolve()
    if out.exists():
        raise RuntimeError("Complete report already exists; choose a new output directory")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this execution environment")
    started = time.perf_counter()
    print(f"Loading fixed best checkpoint on {args.device}; inference only.", flush=True)
    model, dataset, state = load_inference(str(checkpoint), data_root=args.data_root, cache_dir=args.cache_dir, split="val", device=args.device, supervised=True)
    geometry = dataset.normalization.to_dict()["geometry_config"]
    best_epoch = state["epoch"]
    from training.validation_population import classify_coverage, dataset_source_identity
    from training.provenance import code_identity
    from data.storage import file_identity
    from models.network import parameter_report
    if out.is_relative_to(dataset.root):
        raise ValueError("analysis output must be outside source data")
    coverage = classify_coverage([(b, r["sample_id"]) for b in BANDS for r in dataset.rows],
                                 dataset_source_identity(dataset), limited=False)
    if coverage["scope"] != "full":
        raise ValueError("error analysis requires the complete official validation set")
    expected = state["validation"]
    config, training_code = state["config"], state["code_identity"]
    from training.compare import training_context
    context = training_context(state, checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    del state
    groups = {band:make_groups() for band in BANDS}
    hist_count = {band:np.zeros(HIST_BINS, np.int64) for band in BANDS}
    hist_sse = {band:np.zeros(HIST_BINS, np.float64) for band in BANDS}
    tails = {band:{t:[0, 0.] for t in (5., 10., 20.)} for band in BANDS}
    profile_cache = {}
    per_map = []
    slope_cache = {}
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        shuffle=False, pin_memory=args.device.startswith("cuda"),
                        **({"prefetch_factor":2} if args.workers else {}))
    print("Full validation: all valid pixels; profile sampling: 1024 pixels per input row.", flush=True)
    with full_precision(), torch.inference_mode():
        for batch in tqdm(loader, desc="Full-val error analysis", unit="batch", mininterval=5, dynamic_ncols=True):
            prediction = forward_batch(model, batch, device=args.device).float().cpu().numpy()[:, 0]
            for i, band in enumerate(batch["band"]):
                row = int(batch["index_row"][i])
                sid = batch["sample_id"][i]
                hm_row = int(batch["hm_row"][i])
                dem = batch["raw_dem_m"][i, 0].numpy()
                target = batch["target_db"][i, 0].numpy()
                valid = batch["valid_mask"][i, 0].numpy().astype(bool)
                pred = prediction[i]
                assert np.isfinite(pred).all() and valid.any()
                delta_full = pred.astype(np.float64)-target.astype(np.float64)
                error = delta_full[valid]
                distance = batch["distance_m"][i, 0].numpy()
                distance_bins = np.searchsorted(DISTANCE_EDGES, distance, side="right")
                if hm_row not in slope_cache:
                    dy, dx = np.gradient(dem, geometry["spacing_m"])
                    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
                    slope_cache[hm_row] = np.searchsorted(SLOPE_EDGES, slope, side="right").astype(np.uint8)
                jump, has_neighbor = target_jump(target, valid)
                jump_bins = np.searchsorted(JUMP_EDGES, jump, side="right")
                jump_bins[~has_neighbor] = len(JUMP_LABELS)
                near_boundary = dilate_square((jump >= 5) & valid) & valid
                near_invalid = dilate_square(~valid) & valid
                gr = groups[band]
                assignments = {"total": np.zeros(error.size, dtype=np.uint8),
                               "distance_3d_m": distance_bins[valid], "slope_degrees": slope_cache[hm_row][valid],
                               "target_neighbor_jump_db": jump_bins[valid],
                               "target_pathloss_db": np.searchsorted(TARGET_EDGES, target[valid], side="right"),
                               "near_target_boundary": near_boundary[valid], "near_invalid_label": near_invalid[valid],
                               "geometry_group": np.full(error.size, int(batch["group"][i] == "multi"), dtype=np.uint8)}
                for key, categories in assignments.items():
                    gr[key].add(categories, error)
                absolute = np.abs(error)
                hist = np.minimum((absolute/HIST_STEP).astype(np.int64), HIST_BINS-1)
                hist_count[band] += np.bincount(hist, minlength=HIST_BINS)
                hist_sse[band] += np.bincount(hist, weights=error**2, minlength=HIST_BINS)
                for threshold in tails[band]:
                    selected = absolute >= threshold
                    tails[band][threshold][0] += int(selected.sum())
                    tails[band][threshold][1] += float(np.sum(error[selected]**2))
                if row not in profile_cache:
                    selected = np.random.default_rng(42+row).choice(dem.size, 1024, replace=False)
                    profile_cache[row] = profiles(dem, (int(batch["tx_row"][i]), int(batch["tx_col"][i])), selected, geometry)
                prof = profile_cache[row]
                index = prof["indices"]
                selected_valid = valid.ravel()[index]
                ray_error = delta_full.ravel()[index][selected_valid]
                nlos = prof["clearance_m"][selected_valid] < 0
                gr["los_sampled"].add(nlos, ray_error)
                gr["los_by_distance_sampled"].add(nlos.astype(int)*len(DISTANCE_LABELS)+distance_bins.ravel()[index][selected_valid], ray_error)
                gr["los_by_boundary_sampled"].add(nlos.astype(int)*2+near_boundary.ravel()[index][selected_valid], ray_error)
                ratio = prof["scaled_fresnel"][selected_valid] / math.sqrt(299792458.0/BAND_FREQUENCIES_HZ[band])
                fresnel = np.where(ratio < 0, 0, np.where(ratio < .6, 1, 2))
                fresnel[~prof["interior"][selected_valid]] = 3
                gr["fresnel_sampled"].add(fresnel, ray_error)
                per_map.append({"dataset_index": BANDS.index(band)*len(dataset.rows)+row,
                                "index_row": row, "sample_id": sid, "terrain_id": batch["terrain_id"][i],
                                "band": band, "group": batch["group"][i], "valid_pixels": int(valid.sum()),
                                "coverage": float(valid.mean()), "rmse_db": float(np.sqrt(np.mean(error**2))),
                                "mae_db": float(absolute.mean()), "bias_db": float(error.mean()),
                                "sse": float(np.sum(error**2)), "sae": float(absolute.sum()),
                                "p95_absolute_error_db": float(np.percentile(absolute, 95))})
    assert len(per_map) == 4660 and len(profile_cache) == 2330
    report = {**context, "checkpoint":str(checkpoint), "checkpoint_identity": file_identity(checkpoint, content_hash=True),
              "config": config, "model": parameter_report(model), "training_code_identity": training_code,
              "evaluation_code_identity": code_identity(), "data_identity": {
                  "input": dataset.input_identity, "supervision": dataset.supervision_identity},
              "validation_coverage": coverage,
              "best_epoch":best_epoch, "split":"val", "scope":"full",
              "items":len(per_map), "device":args.device, "fp32":True, "amp":False, "tf32":False,
              "geometry_config":geometry, "bands":{}, "training_started":False,
              "definitions": {"all_full_statistics":"Every valid pixel in all 2330 maps per frequency; raw dB errors.",
                              "near_target_boundary":"Any valid pixel within Chebyshev radius 2 of a valid 4-neighbor label jump >=5 dB. Label-derived diagnostic only, never model input.",
                              "neighbor_jump":"Max absolute dB difference to a valid 4-neighbor. Invalid values excluded before differencing.",
                              "near_invalid_label":"Valid pixels within Chebyshev radius 2 of any invalid label; outside-raster pixels excluded.",
                              "slope":"atan(hypot(dDEM/dx,dDEM/dy)) in degrees, 1m grid spacing.",
                              "los_sampled":"1024 uniform raster pixels without replacement per input row, seed=42+index_row. Identical sample positions across bands. Filter by per-band validity afterward. 1m maximum horizontal profile spacing; bilinear DEM; interior samples only; clearance>=0 is LoS. Distinct from validity mask.",
                              "fresnel_sampled":"Minimum clearance divided by first-Fresnel radius sqrt(lambda*slant_distance*t*(1-t)). Geometric descriptor, not proof of simulated diffraction.",
                              "group_fractions":"Pixel and SSE fractions use the population within each group table; sampled profile fractions refer only to sampled valid pixels.",
                              "buckets":"Left-closed intervals; exact threshold belongs to the upper bin.",
                              "tail_histogram":"0.05 dB bins, final overflow >=200dB. Percentile/tail-fraction thresholds approximated from bins; >=5/10/20dB statistics exact.",
                              "interpretation":"Conditional associations, not causal attribution. Target-boundary stratification is descriptive and inherently related to target difficulty."}}
    for band in BANDS:
        total = groups[band]["total"].report()[0]
        if expected and expected.get("scope") == "full":
            reference = expected["bands"][band]
            assert total["pixels"] == reference["valid_pixels"]
            assert abs(total["rmse_db"]-reference["rmse_db"]) < 1e-4, (band, total, reference)
        for key, acc in groups[band].items():
            if key != "total" and not key.endswith("sampled"):
                assert acc.count.sum() == total["pixels"]
                assert np.isclose(acc.sse.sum(), total["sse"], rtol=1e-10)
        report["bands"][band] = {"total":total, "groups":{k:v.report() for k,v in groups[band].items() if k != "total"},
                                "absolute_error_thresholds":{str(t):{"pixels":v[0], "pixel_fraction":v[0]/total["pixels"], "sse_fraction":v[1]/total["sse"]} for t,v in tails[band].items()},
                                "top_error_pixels":[top_fraction_from_hist(hist_count[band], hist_sse[band], f) for f in (.01, .05, .1, .2)],
                                "error_histogram":{"bin_width_db":HIST_STEP, "count":hist_count[band].tolist(), "sse":hist_sse[band].tolist()}}
    report["equal_band_rmse_db"] = sum(report["bands"][b]["total"]["rmse_db"] for b in BANDS)/2
    with (out / "per_map.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_map[0]))
        writer.writeheader()
        writer.writerows(per_map)
    print("Full validation score reproduced. Rendering figures...", flush=True)
    render_overviews(report, per_map, out)
    fixed = json.loads(args.examples.read_text()) if args.examples else None
    report["selected_examples"] = render_examples(model, dataset, per_map, out, args.device, fixed)
    from training.curves import plot_curve
    plot_curve(checkpoint.parent, out / "learning_curve.png")
    render_fresnel(report, out)
    report["wall_seconds"] = time.perf_counter()-started
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    summary = ["# 验证结果", "", f"平均 RMSE：**{report['equal_band_rmse_db']:.6f} dB**；checkpoint epoch：{best_epoch}。", "",
               "| 频段 | RMSE / dB | MAE / dB |", "|---|---:|---:|"]
    for band in BANDS:
        t = report["bands"][band]["total"]
        summary.append(f"| {BAND_LABEL[band]} | {t['rmse_db']:.6f} | {t['mae_db']:.6f} |")
    summary.extend(["", "- [诊断总览](diagnostic_overview.png)", "- [距离与区域](regions_by_band.png)",
                    "- [菲涅耳净空](fresnel_regions.png)", "- [逐图 CSV](per_map.csv)", "- [完整统计](metrics.json)"])
    if (out / "learning_curve.png").exists():
        summary.append("- [训练曲线](learning_curve.png)")
    summary.extend(f"- [{r['band']} / {r['sample_id']}]({r['png']})" for r in report["selected_examples"])
    summary.extend(["", "整体指标使用完整验证集全部有效像素；路径分组使用每个输入样本的 1024 个固定抽样点。",
                    "标签突变邻域只用于误差诊断。颜色范围和抽样规则在实验间保持一致。"])
    (out / "README.md").write_text("\n".join(summary)+"\n")
    print(json.dumps({"output":str(out), "equal_band_rmse_db":report["equal_band_rmse_db"], "wall_seconds":report["wall_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
