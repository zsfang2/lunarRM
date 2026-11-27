"""Compare raw RT faces, matched projections, and masked release values on the same pixels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import griddata

C = 299792458.
FREQ = {"415": 415e6, "58": 5775e6}


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def loss(gain):
    val = np.full(gain.shape, np.nan)
    pos = gain > 0
    val[pos] = -10 * np.log10(gain[pos].astype(np.float64))
    return val


def neighbours(values, size):
    # Up-facing A has centroid (r+2/3,c+1/3), B has (r+1/3,c+2/3).
    cells = values.reshape(size - 1, size - 1, 2)
    return cells[:-1, 1:, 0], cells[1:, :-1, 1]


def raster(data, size):
    def padded(interior, default=np.nan):
        return np.pad(interior, 1, constant_values=default)
    result = {}
    for key in ("tagged", "total"):
        a, b = neighbours(data[key].astype(np.float64), size)
        result[key + "_db"] = padded((loss(a) + loss(b)) / 2)
        linear = loss((a + b) / 2)
        linear[(a == 0) | (b == 0)] = np.nan
        result[key + "_lin"] = padded(linear)
    for name, hits in (("direct", data["direct_hits"]),
                       ("total", data["direct_hits"].astype(np.uint64) + data["indirect_hits"])):
        a, b = neighbours(hits, size)
        result[name + "_min_hits"] = padded(np.minimum(a, b), 0)
    return result


def check_projection():
    n = 16
    row, col = np.indices((n - 1, n - 1))
    centers_rc = np.stack((np.stack((row + 2 / 3, col + 1 / 3), -1),
                           np.stack((row + 1 / 3, col + 2 / 3), -1)), axis=-2).reshape(-1, 2)
    xy = np.column_stack((centers_rc[:, 1], n - 1 - centers_rc[:, 0]))
    values = np.random.default_rng(42).uniform(size=len(xy))
    y, x = np.indices((n, n))
    reference = np.flipud(griddata(xy, values, (x, y), method="linear"))
    a, b = neighbours(values, n)
    np.testing.assert_allclose(reference[1:-1, 1:-1], (a + b) / 2, atol=1e-12)
    assert np.isfinite(reference).sum() == (n - 2)**2


def pair_error(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    # Ignore subnormal-scale gain for the log diagnostic only. Always check zero support separately.
    valid = (a >= 1e-30) & (b >= 1e-30)
    return float(abs(10 * np.log10(a[valid] / b[valid])).max(initial=0))


def face_check(run, scene, band, data):
    t, d, i = data["total"], data["tagged"], data["indirect"]
    output = dict(run=run, scene=scene, band=band, backend=str(data["variant"]),
                  faces=len(t), direct_faces=int((d > 0).sum()),
                  direct_hits=int(data["direct_hits"].sum()), indirect_hits=int(data["indirect_hits"].sum()),
                  partition_max_db=pair_error(t, d.astype(float) + i),
                  partition_support_diff=int(np.count_nonzero((t > 0) != ((d > 0) | (i > 0)))),
                  partition_relative_l1=float(abs(t.astype(float) - d - i).sum() / t.astype(float).sum()),
                  stock_direct_max_db="", stock_direct_support_diff="", stock_full_max_db="", seconds=float(data["seconds"]))
    if "direct_only" in data:
        output.update(stock_direct_max_db=pair_error(d, data["direct_only"]),
                      stock_direct_support_diff=int(np.count_nonzero((d > 0) != (data["direct_only"] > 0))))
    if "stock_total" in data:
        output["stock_full_max_db"] = pair_error(t, data["stock_total"])
    return output


def synthetic(run, root):
    a = np.load(root / "flat_58_full_42.npz")
    b = np.load(root / "flat_415_full_42.npz")
    rh, rl = raster(a, 49), raster(b, 49)
    row, col = np.indices((49, 49))
    distance = np.sqrt((row - 15)**2 + (col - 12)**2 + 4)
    fspl = 20 * np.log10(4 * np.pi * FREQ["58"] * distance / C)
    reliable = (rh["direct_min_hits"] >= 32) & (distance >= 4)
    err = rh["tagged_lin"][reliable] - fspl[reliable]
    slope = np.polyfit(np.log10(distance[reliable]), rh["tagged_lin"][reliable], 1)[0]
    ridge = raster(np.load(root / "ridge_58_full_42.npz"), 49)
    front = (col >= 10) & (col <= 16) & (row >= 9) & (row <= 22)
    back = (col >= 32) & (col <= 44) & (row >= 9) & (row <= 22)
    shift = rh["tagged_lin"][reliable] - rl["tagged_lin"][reliable]
    return dict(run=run, n=int(reliable.sum()), slope_db_decade=slope, median_abs_fspl_db=np.median(abs(err)),
                p95_abs_fspl_db=np.percentile(abs(err), 95), median_band_shift_db=np.median(shift),
                max_band_shift_error_db=max(abs(shift - 20 * np.log10(FREQ["58"] / FREQ["415"]))),
                ridge_lit_support=int((ridge["direct_min_hits"][front] > 0).sum()), ridge_lit_n=int(front.sum()),
                ridge_shadow_support=int((ridge["direct_min_hits"][back] > 0).sum()), ridge_shadow_n=int(back.sum()),
                ridge_shadow_full_support=int((ridge["total_min_hits"][back] > 0).sum()))


def summarize_points(points):
    results = []
    for run in sorted({p["run"] for p in points}):
        for band in FREQ:
            for split in ("all", "calibration", "check"):
                cohort = [p for p in points if p["run"] == run and p["band"] == band and p["valid"] and p["clear"]
                          and p["nominal_expected"] >= 50 and (split == "all" or p["split"] == split)]
                for label, pred in (("high_excess_lt3", lambda x: x < 3), ("high_excess_ge20", lambda x: x >= 20)):
                    group = [p for p in cohort if pred(p["high_excess_db"])]
                    for threshold in (1, 8, 32, 50):
                        supported = [p for p in group if p["direct_min_hits"] >= threshold]
                        if not supported:
                            continue
                        direct = np.array([p["gt"] - p["tagged_lin"] for p in supported])
                        total = np.array([p["gt"] - p["total_lin"] for p in supported])
                        log_gap = np.array([p["tagged_db"] - p["tagged_lin"] for p in supported])
                        results.append(dict(run=run, band=band, split=split, group=label, min_hits=threshold,
                                            eligible=len(group), supported=len(supported),
                                            scenes=len({p["scene"] for p in supported}),
                                            mean_gt_minus_direct=direct.mean(), median_gt_minus_direct=np.median(direct),
                                            mean_gt_minus_full=total.mean(), median_gt_minus_full=np.median(total),
                                            median_direct_fraction=np.median(10 ** ((direct - total) / 10)),
                                            max_direct_projection_gap_db=np.max(abs(log_gap))))
    return results


def seed_controls(root, manifest, bands):
    results = []
    folder = root / "n16777216"
    for rec in manifest:
        for band in FREQ:
            grids = {}
            keep = np.unpackbits(bands[band][1][rec["index"]]).reshape(256, 256).astype(bool)
            for mode in ("full", "no_refraction"):
                for seed in (42, 43, 44):
                    path = folder / f"{rec['sample_id']}_{band}_{mode}_{seed}.npz"
                    if path.exists():
                        with np.load(path) as data:
                            ras = raster(data, 256)
                        grids[mode, seed] = ras["total_lin"]
                        keep &= (ras["total_min_hits"] >= 8) & np.isfinite(ras["total_lin"])
            if len(grids) != 6 or not keep.any():
                continue
            full, off = [np.stack([grids[mode, s][keep] for s in (42, 43, 44)])
                         for mode in ("full", "no_refraction")]
            results.append(dict(scene=rec["sample_id"], split=rec["split"], band=band, supported=int(keep.sum()),
                                sum_full_repeat_variance_db2=full.var(axis=0, ddof=1).sum(),
                                sum_off_minus_full_db=(off.mean(0) - full.mean(0)).sum()))
    return results


def plot_example(root, points):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    run = "blocked_n4000000000_b64000000"
    eligible = [p for p in points if p["run"] == run and p["band"] == "58" and p["split"] == "check" and
                p["clear"] and p["valid"] and p["nominal_expected"] >= 50 and p["direct_min_hits"] >= 32
                and p["high_excess_db"] >= 20]
    if not eligible:
        return
    errors = np.array([p["gt"] - p["total_lin"] for p in eligible])
    chosen = eligible[np.argmin(abs(errors - np.median(errors)))]
    name = chosen["scene"]
    path = root / "maps" / f"{run}_{name}_58.npz"
    with np.load(path) as raw:
        dem, tx, official = raw["dem"], raw["tx"], np.where(raw["valid"], raw["gt"], np.nan)
        sim = raw["total_lin"]
        direct = raw["tagged_lin"]
        discrepancy = np.where(raw["direct_min_hits"] >= 32, official - sim, np.nan)
    r, c = chosen["row"], chosen["col"]
    other = root / "maps" / f"{run}_{name}_415.npz"
    if not other.exists():
        return
    with np.load(other) as low:
        gt_low = np.where(low["valid"], low["gt"], np.nan)
    panels = [(dem, "Terrain elevation", "terrain", dem.min(), dem.max(), "m"),
              (gt_low, "Released PL · 415 MHz", "viridis", 40, 145, "dB"),
              (official, "Released PL · 5775 MHz", "viridis", 40, 145, "dB"),
              (direct, "RT direct PL · 5775 MHz", "viridis", 40, 145, "dB"),
              (sim, "RT full PL · 5775 MHz", "viridis", 40, 145, "dB"),
              (discrepancy, "Released PL minus full RT PL", "RdBu_r", -40, 40, "dB")]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 8.0), layout="constrained")
    for ax, (value, title, palette, lo, hi, unit) in zip(axes.flat, panels):
        cm = plt.get_cmap(palette).copy()
        cm.set_bad("#d8d8d8")
        im = ax.imshow(value, vmin=lo, vmax=hi, cmap=cm, origin="upper", interpolation="nearest")
        ax.scatter(tx[1], tx[0], c="white", edgecolors="black", marker="*", s=145, linewidths=1, label="Tx")
        ax.scatter(c, r, facecolors="none", edgecolors="#ff50c7", s=90, linewidths=2, label="Probe")
        ax.set_title(title, fontsize=11)
        ax.set(xlabel="Column (m)", ylabel="Row (m)")
        fig.colorbar(im, ax=ax, shrink=0.78, label=unit)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{name}  |  row {r}, col {c}  |  5775 MHz: released {chosen['gt']:.1f}, "
                 f"direct {chosen['tagged_lin']:.1f}, full {chosen['total_lin']:.1f} dB", fontsize=13)
    fig.savefig(root / "matched_example.png", dpi=160)
    plt.close(fig)
    (root / "example.json").write_text(json.dumps({k: v.item() if isinstance(v, np.generic) else v
                                                  for k, v in chosen.items()}, indent=2) + "\n")


def compare_registration(root, manifest, points):
    run = "blocked_n4000000000_b64000000"
    offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
    shifts, local = [], []
    for rec in manifest:
        name = rec["sample_id"]
        for band in FREQ:
            path = root / "maps" / f"{run}_{name}_{band}.npz"
            if not path.exists():
                continue
            with np.load(path) as data:
                gt, pred = data["gt"], data["total_lin"]
                supported = np.isfinite(pred) & (data["total_min_hits"] >= 8)
                valid = data["valid"][2:-2, 2:-2].copy()
            height, width = pred.shape
            grids = []
            for dy, dx in offsets:
                window = np.s_[2 + dy:height - 2 + dy, 2 + dx:width - 2 + dx]
                grids.append(pred[window])
                valid &= supported[window]
            truth = gt[2:-2, 2:-2]
            for (dy, dx), candidate in zip(offsets, grids):
                err = candidate[valid] - truth[valid]
                shifts.append(dict(scene=name, split=rec["split"], band=band, dy=dy, dx=dx, n=len(err),
                                   sse=np.dot(err, err)))
            best_local_pl = np.maximum.reduce(grids)
            for p in points:
                if (p["run"] != run or p["scene"] != name or p["band"] != band or not p["valid"] or not p["clear"]
                    or p["nominal_expected"] < 50 or p["high_excess_db"] < 20 or p["direct_min_hits"] < 32):
                    continue
                y, x = p["row"] - 2, p["col"] - 2
                if 0 <= y < valid.shape[0] and 0 <= x < valid.shape[1] and valid[y, x]:
                    local.append(dict(scene=name, split=rec["split"], band=band, row=y+2, col=x+2,
                                      gt=p["gt"], full=p["total_lin"], max_pl_5x5=best_local_pl[y, x],
                                      gap_to_max_db=p["gt"] - best_local_pl[y, x]))
    if shifts:
        write_csv(root / "registration.csv", shifts)
    if local:
        write_csv(root / "local_shift_bound.csv", local)


def frequency_pairs(points):
    paired = []
    high = {(p["run"], p["scene"], p["row"], p["col"]): p for p in points if p["band"] == "58"}
    fspl_step = 20 * np.log10(FREQ["58"] / FREQ["415"])
    for low in points:
        if low["band"] != "415":
            continue
        other = high.get((low["run"], low["scene"], low["row"], low["col"]))
        if (other is None or not (low["valid"] and other["valid"] and low["clear"]) or low["nominal_expected"] < 50
            or min(low["direct_min_hits"], other["direct_min_hits"]) < 32):
            continue
        group = "deep" if low["high_excess_db"] >= 20 else "ordinary" if low["high_excess_db"] < 3 else "middle"
        paired.append(dict(run=low["run"], scene=low["scene"], split=low["split"], row=low["row"], col=low["col"],
                           group=group, gt_extra_step_db=other["gt"] - low["gt"] - fspl_step,
                           rt_extra_step_db=other["total_lin"] - low["total_lin"] - fspl_step,
                           direct_extra_step_db=other["tagged_lin"] - low["tagged_lin"] - fspl_step))
    return paired


def summarize_args(root, data_root):
    check_projection()
    partition_checks = []
    for path in sorted((root / "blocked_n1048576_b131072").glob("*_full_42.npz")):
        with np.load(path) as blocks, np.load(root / "n1048576" / path.name) as native:
            if str(blocks["variant"]) != str(native["variant"]):
                continue
            np.testing.assert_array_equal(blocks["direct_hits"], native["direct_hits"])
            error = pair_error(blocks["tagged"], native["tagged"])
            if error > 0.001:
                raise ValueError(f"Direct gain changed on partitioning {path}: {error} dB")
            partition_checks.append(dict(file=path.name, faces=len(blocks["tagged"]), differing_hit_counts=0,
                                         max_direct_change_db=error, backend=str(blocks["variant"])))
    if partition_checks:
        write_csv(root / "block_checks.csv", partition_checks)
    manifest = json.loads((root / "terrains.json").read_text())
    maps = root / "maps"
    maps.mkdir(exist_ok=True)
    height = np.load(data_root / "train_hm.npy", mmap_mode="r")
    bands = {band: [np.load(data_root / f"train_{k}{band}.npy", mmap_mode="r") for k in ("pl", "mask")]
             for band in FREQ}
    faces, points, stats, analytic = [], [], [], []
    for folder in sorted(root.iterdir()):
        if not (folder.name.startswith("n") or folder.name.startswith("blocked_n")):
            continue
        run = folder.name
        for name in ("flat", "ridge"):
            for band in FREQ:
                path = folder / f"{name}_{band}_full_42.npz"
                if path.exists():
                    with np.load(path) as data:
                        faces.append(face_check(run, name, band, data))
        if (folder / "ridge_58_full_42.npz").exists() and (folder / "flat_415_full_42.npz").exists():
            analytic.append(synthetic(run, folder))
        for rec in manifest:
            name = rec["sample_id"]
            sampled = np.load(root / f"{name}_points.npz")
            row, col = sampled["row"], sampled["col"]
            dem = height[rec["hm_row"]]
            for band in FREQ:
                path = folder / f"{name}_{band}_full_42.npz"
                if not path.exists():
                    continue
                index = rec["index"]
                gt = bands[band][0][index].astype(float)
                valid = np.unpackbits(bands[band][1][index]).reshape(dem.shape).astype(bool)
                with np.load(path) as data:
                    check = face_check(run, name, band, data)
                    pure = folder / f"{name}_{band}_direct_42.npz"
                    if pure.exists():
                        with np.load(pure) as reference:
                            a, b = data["tagged"], reference["direct_only"]
                            check.update(stock_direct_max_db=pair_error(a, b),
                                         stock_direct_support_diff=int(np.count_nonzero((a > 0) != (b > 0))))
                    faces.append(check)
                    ras = raster(data, len(dem))
                np.savez_compressed(maps / f"{run}_{name}_{band}.npz", dem=dem, tx=rec["tx"], gt=gt,
                                    valid=valid, **ras)
                for j, (y, x) in enumerate(zip(row, col)):
                    points.append(dict(run=run, scene=name, split=rec["split"], band=band, row=int(y), col=int(x),
                                       high_excess_db=sampled["excess"][j], clear=int(sampled["candidate_clear"][j]),
                                       nominal_expected=sampled["expected_hits"][j], valid=int(valid[y, x]), gt=gt[y, x],
                                       **{k: v[y, x] for k, v in ras.items()}))
                for h in (1, 8, 32):
                    for group, key in (("direct", "tagged"), ("total", "total")):
                        use = valid & (ras[group + "_min_hits"] >= h) & np.isfinite(ras[key + "_lin"])
                        x = gt[use] - ras[key + "_lin"][use]
                        stats.append(dict(run=run, scene=name, split=rec["split"], band=band, component=group,
                                          min_hits=h, official_valid=int(valid.sum()), supported=int(len(x)),
                                          release_minus_sim_sum=x.sum(), squared_error=np.dot(x, x)))
    for name, records in (("face_checks", faces), ("previous_points", points),
                          ("coverage", stats), ("analytic", analytic)):
        write_csv(root / (name + ".csv"), records)
    write_csv(root / "strata.csv", summarize_points(points))
    seeds = seed_controls(root, manifest, bands)
    if seeds:
        write_csv(root / "material_controls.csv", seeds)
    pairs = frequency_pairs(points)
    if pairs:
        write_csv(root / "paired_frequency.csv", pairs)
    compare_registration(root, manifest, points)
    plot_example(root, points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/rt110"))
    parser.add_argument("--data", type=Path, default=Path("/home/DataDisk/zsfang/lunarRM"))
    args = parser.parse_args()
    summarize_args(args.output, args.data)
