"""Score validation pathloss by direct-path clearance and local 3-D grazing angle."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .diagnose import AuditScenes, BANDS, SAMPLE, load_pair, sheet, write_rows
from .network import geometry
from .train import CONFIG, FREQUENCIES, ROOT
from training.config import resolve_config


PATH_NAMES = ("blocked", "q_0_to_0.1", "q_0.1_to_0.3", "q_0.3_to_0.6", "open", "no_interior")
ANGLE_NAMES = ("lt1", "1_to_3", "3_to_5", "5_to_10", "ge10")


def grazing_angle(dem, tx, cfg, step_m):
    """Absolute angle between the Rx-to-Tx direction and the local DEM tangent plane."""
    spacing = cfg["spacing_m"]
    dy = (torch.arange(dem.shape[1], device=dem.device)[None, :, None] - tx[:, 0, None, None]) * spacing
    dx = (torch.arange(dem.shape[2], device=dem.device)[None, None, :] - tx[:, 1, None, None]) * spacing
    h_tx = dem[torch.arange(len(dem), device=dem.device), tx[:, 0], tx[:, 1]]
    dz = h_tx[:, None, None] + cfg["tx_agl_m"] - dem - cfg["rx_agl_m"]
    gy, gx = torch.gradient(dem, spacing=spacing, dim=(1, 2))
    # Upward unit normal proportional to (-gx, -gy, 1); direction to Tx = (-dx, -dy, dz).
    norm_product = torch.sqrt((1 + gx.square() + gy.square()) * (dx.square() + dy.square() + dz.square()))
    sine = (gx * dx + gy * dy + dz).abs() / norm_product.clamp_min(1e-12)
    return torch.rad2deg(torch.asin(sine.clamp(max=1))), dx.square() + dy.square() <= step_m**2


def accumulate(table, path, angle, error, valid):
    group = (path * len(ANGLE_NAMES) + angle).ravel()
    size = len(PATH_NAMES) * len(ANGLE_NAMES)
    obs = valid.ravel()
    g, e = group[obs], error.ravel()[obs].astype("d")
    sums = (
        np.bincount(group, minlength=size),
        np.bincount(g, minlength=size),
        np.bincount(g, weights=e * e, minlength=size),
        np.bincount(g, weights=np.abs(e), minlength=size),
        np.bincount(g, weights=e, minlength=size),
    )
    table += np.stack(sums, axis=-1).reshape(table.shape)


def report_rows(table, freq):
    full = slice(None)
    path_groups = dict(all=full, los=slice(1, 5), blocked=0, narrow=slice(1, 4), open=4, no_interior=5)
    path_groups.update({PATH_NAMES[i]: i for i in (1, 2, 3)})
    angle_groups = dict(all=full, lt3=slice(0, 2), lt5=slice(0, 3), ge5=slice(3, 5))
    angle_groups.update({name: i for i, name in enumerate(ANGLE_NAMES)})
    _, n_total, sse_total, _, _ = table.sum((0, 1))
    rows = []
    for name, pi in path_groups.items():
        for label, ai in angle_groups.items():
            if label != "all" and name not in ("los", "open", "narrow"):
                continue
            n_geom, n, sse, sae, bias = table[pi, ai].reshape(-1, 5).sum(0)
            rows.append(
                dict(
                    frequency_mhz=freq,
                    path=name,
                    rx_abs_angle_deg=label,
                    geometry_pixels=int(n_geom),
                    valid_pixels=int(n),
                    sse_db2=sse,
                    valid_coverage=n / n_geom if n_geom else None,
                    valid_fraction=n / n_total,
                    sse_fraction=sse / sse_total,
                    rmse_db=np.sqrt(sse / n) if n else None,
                    mae_db=sae / n if n else None,
                    bias_db=bias / n if n else None,
                )
            )
    return rows


def plot_scene(out, dem, tx, angle, paths, errors, valid):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(["#574374", "#e69f38", "#288272", "#cdcdcd"])
    norm = BoundaryNorm(np.arange(5) - 0.5, cmap.N)
    regimes = np.asarray([0, 1, 1, 1, 2, 3])[paths]
    fig, axs = plt.subplots(2, 3, figsize=(12.7, 7.7), layout="constrained")
    axs[0, 0].set_title("Elevation (m)")
    fig.colorbar(axs[0, 0].imshow(dem, cmap="terrain"), ax=axs[0, 0], shrink=0.75)
    axs[1, 0].set_title("Local angle on visible links (deg)")
    visible = (regimes[0] == 1) | (regimes[0] == 2)
    im = axs[1, 0].imshow(
        np.where(visible, angle, np.nan),
        vmin=0,
        vmax=15,
        cmap=plt.get_cmap("viridis").with_extremes(bad="#cdcdcd"),
    )
    fig.colorbar(im, ax=axs[1, 0], shrink=0.75, extend="max")
    cap = np.percentile(np.abs(errors[valid]), 98)
    for i, f in enumerate(BANDS):
        ax = axs[i, 1]
        im = ax.imshow(regimes[i], cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(f"{f} MHz direct-path geometry")
        cb = fig.colorbar(im, ax=ax, shrink=0.75, ticks=np.arange(4))
        cb.ax.set_yticklabels(["blocked", "narrow", "open", "short"])
        ax = axs[i, 2]
        im = ax.imshow(
            np.where(valid[i], np.abs(errors[i]), np.nan),
            vmin=0,
            vmax=cap,
            cmap=plt.get_cmap("magma").with_extremes(bad="#92b4c0"),
        )
        ax.set_title(f"{f} MHz absolute error (dB)")
        fig.colorbar(im, ax=ax, shrink=0.75, extend="max")
    for ax in axs.flat:
        ax.plot(tx[1], tx[0], "*", color="cyan", mec="black", ms=9)
        ax.set_axis_off()
    fig.suptitle(f"{SAMPLE}   |   star = Tx, blue-grey on error maps = missing label")
    fig.savefig(out / "propagation_regions.png", dpi=155)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args):
    torch.cuda.set_device(args.device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG, overrides={"device": args.device})
    locator, decoder, states = load_pair(args.run, "angle", cfg, args.device)
    norm = states[0]["normalization"]
    ds = AuditScenes(cfg, "val")
    ex = next(i for i, row in enumerate(ds.source.rows) if row["sample_id"] == SAMPLE)
    args.output.mkdir(parents=True, exist_ok=True)
    sums = np.zeros((2, len(PATH_NAMES), len(ANGLE_NAMES), 5), dtype="d")
    matched = np.zeros_like(sums)
    cursor = 0
    for dem, tx, clearance, target, mask, reference in DataLoader(ds, batch_size=16, num_workers=2):
        dem, tx, clearance, reference = (v.to(args.device) for v in (dem, tx, clearance, reference))
        common, model_angle, distance = geometry(dem, tx, clearance, norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = locator(common, model_angle)
        geom, d, edges = (v.repeat_interleave(2, dim=0) for v in (common, distance, sheet(logits)))
        f = common.new_tensor(FREQUENCIES).repeat(len(dem))
        pred = decoder(geom, d, edges, f).reshape_as(target).cpu()
        error = (pred - target.float()).numpy()
        angle, short = grazing_angle(dem, tx, norm["geometry_config"], norm["path_statistics"]["step_m"])
        bins = torch.bucketize(angle, angle.new_tensor([1, 3, 5, 10]), right=True).cpu().numpy()
        scale = common.new_tensor(FREQUENCIES).div(norm["path_statistics"]["reference_frequency_hz"]).sqrt()
        q = reference[:, None] * scale[None, :, None, None]
        path = torch.bucketize(q, q.new_tensor([0, 0.1, 0.3, 0.6]), right=True)
        path = path.masked_fill(short[:, None], 5).cpu().numpy()
        valid = mask.numpy()
        shared = valid.all(axis=1)
        for i in range(2):
            accumulate(sums[i], path[:, i], bins, error[:, i], valid[:, i])
            # Both bands on the same Rx pixels and the same 5775 MHz geometric partition.
            accumulate(matched[i], path[:, 1], bins, error[:, i], shared)
        if cursor <= ex < cursor + len(dem):
            j = ex - cursor
            plot_scene(
                args.output,
                dem[j].cpu().numpy(),
                tx[j].cpu().numpy(),
                angle[j].cpu().numpy(),
                path[j],
                error[j],
                valid[j],
            )
        cursor += len(dem)
        if cursor % 512 == 0:
            print(f"{cursor}/{len(ds)}", flush=True)
    assert cursor == len(ds)
    rows = []
    for i, freq in enumerate(BANDS):
        group = report_rows(sums[i], freq)
        all_pixels = group[0]
        assert all_pixels["geometry_pixels"] == cursor * 256**2
        np.testing.assert_allclose(
            all_pixels["rmse_db"], states[1]["metrics"][f"rmse{freq}"], atol=0.0002, rtol=0
        )
        rows.extend(group)
    write_rows(args.output, "propagation_regions.csv", rows)
    np.testing.assert_array_equal(matched[0, :, :, :2], matched[1, :, :, :2])
    write_rows(
        args.output,
        "propagation_regions_matched.csv",
        [r for i, f in enumerate(BANDS) for r in report_rows(matched[i], f)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(ROOT))
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/diagnosis"))
    evaluate(parser.parse_args())
