"""Audit the free-space direct-power hypothesis and local image reconstruction errors."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.features import distance_3d, fspl_from_distance
from data.path_features import REFERENCE_HZ
from training.config import resolve_config
from .diagnose import AuditScenes, BANDS, SAMPLE, load_pair, sheet, write_rows
from .network import geometry
from .probe import terrain_rows
from .train import CONFIG, FREQUENCIES, ROOT


REGIONS = ("blocked", "narrow", "open")
EXCESS_BINS = np.array([3.0, 10.0, 20.0])
EXCESS_LABELS = ("<3", "3_to_10", "10_to_20", "ge20")
PATCH_MODELS = ("identity", "move", "offset", "contrast_offset", "move_contrast_offset")


def paired_labels(output):
    """Measure frequency dependence on exactly the same ground-truth receiver cells."""
    ds = AuditScenes(resolve_config(CONFIG), "val")
    counts = np.zeros((3, 4, 4), dtype=np.int64)
    rows, cols = np.ogrid[:256, :256]
    profile = ds.source.profile_store
    high_band_scale = np.float32(np.sqrt(FREQUENCIES[1] / REFERENCE_HZ))
    step_px = profile.step_m / ds.source.geometry_config["spacing_m"]
    # The two free-space references at one cell differ by a constant.
    fspl_delta = 20 * np.log10(FREQUENCIES[1] / FREQUENCIES[0])
    for dem, tx, _, target, mask, reference in ds:
        valid = mask.all(axis=0) & ((rows - tx[0]) ** 2 + (cols - tx[1]) ** 2 > step_px**2)
        q = (reference * high_band_scale)[valid]
        region = (q >= 0).astype(np.intp) + (q >= 0.6)
        fspl = fspl_from_distance(distance_3d(dem, tx)[valid], FREQUENCIES[0])
        low = np.searchsorted(EXCESS_BINS, target[0][valid] - fspl, side="right")
        high = np.searchsorted(EXCESS_BINS, target[1][valid] - (fspl + fspl_delta), side="right")
        counts += np.bincount(16 * region + 4 * low + high, minlength=48).reshape(counts.shape)
    records = [
        dict(region=region, excess415_db=low, excess5775_db=high, pixels=int(counts[g, i, j]))
        for g, region in enumerate(REGIONS)
        for i, low in enumerate(EXCESS_LABELS)
        for j, high in enumerate(EXCESS_LABELS)
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output, "paired_excess.csv", records)


def plot_profile(example, output):
    """Visualize the high-band failure and same-cell low-band truth for the established example."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ds = AuditScenes(resolve_config(CONFIG), "val")
    index = next(i for i, row in enumerate(ds.source.rows) if row["sample_id"] == SAMPLE)
    dem, tx, _, target, mask, reference = ds[index]
    with np.load(example) as cached:
        for key, expected in (("dem", dem), ("tx", tx), ("target", target[1]), ("mask", mask[1])):
            np.testing.assert_array_equal(cached[key], expected)
        pred = cached["pred"]
    distance = distance_3d(dem, tx)
    fspl = np.stack([fspl_from_distance(distance, f) for f in FREQUENCIES])
    observed = np.where(mask, target - fspl, np.nan)
    estimated = np.where(mask[1], pred - fspl[1], np.nan)
    q = reference * np.float32(np.sqrt(FREQUENCIES[1] / REFERENCE_HZ))
    row = 192
    fig = plt.figure(figsize=(12.2, 7.3), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.1, 0.8))
    panels = [
        ("Elevation (m)", dem, dict(cmap="terrain")),
        ("5775 MHz  |  true PL minus FSPL (dB)", observed[1], {}),
        ("5775 MHz  |  predicted PL minus FSPL (dB)", estimated, {}),
    ]
    for col, (title, values, options) in enumerate(panels):
        ax = fig.add_subplot(grid[0, col])
        if col:
            options = dict(cmap=plt.get_cmap("magma").with_extremes(bad="#b7c7d2"), vmin=-3, vmax=55)
        im = ax.imshow(values, **options)
        ax.axhline(row, color="cyan", lw=1)
        ax.scatter(tx[1], tx[0], marker="*", color="white", edgecolor="black", s=110, zorder=3)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, shrink=0.78, extend="both" if col else "neither")
    ax = fig.add_subplot(grid[1, :])
    x = np.arange(dem.shape[1])
    narrow = (q[row] >= 0) & (q[row] < 0.6)
    ax.fill_between(
        x,
        0,
        1,
        where=narrow,
        transform=ax.get_xaxis_transform(),
        step="mid",
        color="#e9bd56",
        alpha=0.35,
        label="Narrow clearance (5775 MHz)",
    )
    ax.plot(x, observed[0, row], color="#517e8e", lw=1.4, label="415 MHz truth")
    ax.plot(x, observed[1, row], color="#221646", lw=1.8, label="5775 MHz truth")
    ax.plot(x, estimated[row], color="#c55228", lw=1.6, label="5775 MHz model")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set(xlim=(0, len(x) - 1), xlabel=f"Column on row {row} (1 m / pixel)", ylabel="PL minus FSPL (dB)")
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    fig.suptitle(f"Terrain / Tx {SAMPLE}   |   star = Tx, cyan line = profile, blue-grey = missing target")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "power_profile.png", dpi=155)
    plt.close(fig)


def patch_scores(pred, target, narrow):
    """Fit each oracle on alternating pixels of an 8x8 patch, then swap and score.

    Use only valid narrow centres. The 4-pixel border leaves room for every tested
    translation; within a patch one common translation/gain/offset must serve all pixels.
    """
    size, border = 8, 4

    def tiles(v, dy=0, dx=0):
        inner = v[border + dy : v.shape[0] - border + dy, border + dx : v.shape[1] - border + dx]
        h, w = inner.shape
        return inner.reshape(h // size, size, w // size, size).transpose(0, 2, 1, 3).reshape(-1, size * size)

    y = tiles(target).astype("d")
    m = tiles(narrow)
    checker = (np.indices((size, size)).sum(0).ravel() % 2).astype(bool)
    keep = ((m & checker).sum(1) >= 8) & ((m & ~checker).sum(1) >= 8)
    y, m = y[keep], m[keep]
    score = dict.fromkeys(PATCH_MODELS, 0.0)
    if not len(y):
        return 0, 0, score
    shifts = [(0, 0)] + [(a, b) for a in range(-2, 3) for b in range(-2, 3) if a or b]
    candidates = [tiles(pred, dy, dx)[keep].astype("d") for dy, dx in shifts]
    for parity in (checker, ~checker):
        fit, test = m & parity, m & ~parity
        n = fit.sum(1)
        y_mean = np.where(fit, y, 0).sum(1) / n
        best_fit = {k: np.full(len(y), np.inf) for k in PATCH_MODELS}
        best_test = {k: np.zeros(len(y)) for k in PATCH_MODELS}

        def try_model(name, p):
            sq = (p - y) ** 2
            train_cost = np.where(fit, sq, 0).sum(1)
            better = train_cost < best_fit[name]
            best_fit[name][better] = train_cost[better]
            best_test[name][better] = np.where(test, sq, 0).sum(1)[better]

        for i, p in enumerate(candidates):
            p_mean = np.where(fit, p, 0).sum(1) / n
            pc = p - p_mean[:, None]
            var = np.where(fit, pc**2, 0).sum(1)
            cov = np.where(fit, pc * (y - y_mean[:, None]), 0).sum(1)
            gain = np.clip(np.divide(cov, var, out=np.ones_like(var), where=var > 1e-8), 0.25, 4.0)
            affine = pc * gain[:, None] + y_mean[:, None]
            if i == 0:
                try_model("identity", p)
                try_model("offset", pc + y_mean[:, None])
                try_model("contrast_offset", affine)
            try_model("move", p)
            try_model("move_contrast_offset", affine)
        for k in score:
            score[k] += best_test[k].sum()
    return len(y), int(m.sum()), score


@torch.inference_mode()
def audit(args):
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG, overrides={"device": args.device})
    locator, model, states = load_pair(args.run, "angle", cfg, args.device)
    norm = states[0]["normalization"]
    ds = AuditScenes(cfg, "val")
    patch_ids = set(terrain_rows(ds.source.rows, 128, np.random.default_rng(1789)))
    # Band, geometry, observed excess-PL bin, {N, model SSE, model signed error, FSPL floor penalty}.
    hist = np.zeros((2, 3, 4, 4))
    edges = np.zeros((2, 4))  # N, midpoint squared error, half-step squared error, endpoint mean SSE
    total = np.zeros((2, 2))
    patch_rows = []
    cursor = 0
    for dem, tx, clearance, target, mask, reference in DataLoader(ds, batch_size=8, num_workers=2):
        dem, tx, clearance = (v.to(args.device) for v in (dem, tx, clearance))
        common, angle, dist = geometry(dem, tx, clearance, norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            risk = sheet(locator(common, angle))
        inputs = [v.repeat_interleave(2, 0) for v in (common, dist, risk)]
        pred = (
            model(*inputs, common.new_tensor(FREQUENCIES).repeat(len(dem))).reshape_as(target).cpu().numpy()
        )
        y, valid = target.float().numpy(), mask.numpy()
        geom = norm["geometry_config"]
        rr, cc = np.ogrid[: y.shape[-2], : y.shape[-1]]
        xy = tx.cpu().numpy()
        inside = (rr - xy[:, 0, None, None]) ** 2 + (cc - xy[:, 1, None, None]) ** 2 > (
            norm["path_statistics"]["step_m"] / geom["spacing_m"]
        ) ** 2
        d = dist[:, 0].cpu().numpy()
        for b, f in enumerate(FREQUENCIES):
            q = reference.numpy() * np.float32(np.sqrt(f / norm["path_statistics"]["reference_frequency_hz"]))
            groups = (q >= 0).astype(np.intp) + (q >= 0.6)
            obs = valid[:, b] & inside
            idx = groups[obs]
            excess = (y[:, b] - fspl_from_distance(d, f))[obs]
            bins = 4 * idx + np.searchsorted(EXCESS_BINS, excess, side="right")
            diff = pred[:, b].astype("d") - y[:, b]
            err = diff[obs]
            for j, weight in enumerate((None, err * err, err, np.maximum(excess, 0.0) ** 2)):
                hist[b, :, :, j] += np.bincount(bins, weights=weight, minlength=12).reshape(3, 4)
            total[b] += [valid[:, b].sum(), np.square(diff[valid[:, b]]).sum()]
            narrow = (groups == 1) & obs
            for first, second in ((np.s_[:, :, :-1], np.s_[:, :, 1:]), (np.s_[:, :-1, :], np.s_[:, 1:, :])):
                pair = (
                    valid[:, b][first]
                    & valid[:, b][second]
                    & (narrow[first] | narrow[second])
                    & (np.abs(y[:, b][first] - y[:, b][second]) >= 5)
                )
                a, z = diff[first][pair], diff[second][pair]
                edges[b] += [
                    len(a),
                    np.square((a + z) * 0.5).sum(),
                    np.square((a - z) * 0.5).sum(),
                    0.5 * (a @ a + z @ z),
                ]
            for j in range(len(y)):
                if cursor + j not in patch_ids:
                    continue
                n, pixels, score = patch_scores(pred[j, b], y[j, b], narrow[j])
                item = ds.source.rows[cursor + j]
                patch_rows.append(
                    dict(
                        terrain=item["terrain_id"],
                        sample_id=item["sample_id"],
                        frequency_mhz=BANDS[b],
                        patches=n,
                        pixels=pixels,
                        **score,
                    )
                )
        cursor += len(dem)
    assert cursor == len(ds) and len(patch_rows) == len(BANDS) * len(patch_ids)
    np.testing.assert_allclose(edges[:, 1:3].sum(1), edges[:, 3], rtol=1e-10)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, steps = [], []
    for b, freq in enumerate(BANDS):
        rmse = np.sqrt(total[b, 1] / total[b, 0])
        np.testing.assert_allclose(rmse, states[1]["metrics"][f"rmse{freq}"], atol=0.0002, rtol=0)
        for g, name in enumerate(REGIONS):
            n, sse, _, _ = hist[b, g].sum(0)
            for k, (count, mse_sum, bias_sum, penalty) in enumerate(hist[b, g]):
                rows.append(
                    dict(
                        frequency_mhz=freq,
                        region=name,
                        excess_db=EXCESS_LABELS[k],
                        pixels=int(count),
                        region_fraction=count / n,
                        region_sse_share=mse_sum / sse,
                        model_bias_db=bias_sum / count if count else None,
                        model_sse=mse_sum,
                        positive_excess_squared_sum=penalty,
                        region_rmse_db=np.sqrt(sse / n),
                    )
                )
        count, centre, step, sq = edges[b]
        steps.append(
            dict(
                frequency_mhz=freq,
                narrow_jump_pairs=int(count),
                pair_rmse_db=np.sqrt(sq / count),
                midpoint_sse_share=centre / sq,
                contrast_sse_share=step / sq,
            )
        )
    write_rows(args.output, "fspl_excess.csv", rows)
    write_rows(args.output, "jump_pairs.csv", steps)
    write_rows(args.output, "patch_oracles.csv", patch_rows)
    for row in steps:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:7")
    p.add_argument("--run", type=Path, default=Path(ROOT))
    p.add_argument("--output", type=Path, default=Path("reports/boundary_guided/transport_diagnosis"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--paired-labels-only", action="store_true", help="audit both ground-truth bands on CPU"
    )
    mode.add_argument("--plot-example", type=Path, help="render a transect from diagnose.py's example.npz")
    args = p.parse_args()
    if args.paired_labels_only:
        paired_labels(args.output)
    elif args.plot_example:
        plot_profile(args.plot_example, args.output)
    else:
        audit(args)
