"""Audit the saved boundary and single-band map checkpoints on the full validation split."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .network import Locator, MapRegressor, edge_labels, geometry
from .scenes import Scenes
from .train import CONFIG, FREQUENCIES, ROOT
from training.config import resolve_config


BANDS = (415, 5775)
CASES = ("aligned", "shift4", "shift32", "scene_mean", "zero", "base_locator",
         "oracle_rank", "base_native", "base_decoder_angle_locator")
GEOMETRIES = ("blocked", "visible_narrow", "visible_open", "no_interior")
REGIONS = ("all", "near", "away", "gap", "gap_near", "narrow_near")
SAMPLE = "02629_00"


class AuditScenes(Scenes):
    def __getitem__(self, index):
        dem, tx, clearance, target, mask, _ = super().__getitem__(index)
        reference = self.source.profile_store.get(dem, tuple(tx))[1]
        return dem, tx, clearance, target, mask, reference


def load_pair(root, variant, cfg, device, *, map_phase="map"):
    pair, states = [], []
    for phase, model in (("full", Locator(variant)), (map_phase, MapRegressor(cfg))):
        state = torch.load(root / variant / phase / "best.pt", weights_only=True, map_location="cpu")
        assert (state["phase"], state["variant"]) == (phase, variant)
        model.load_state_dict(state.pop("model"))
        pair.append(model.to(device, memory_format=torch.channels_last).eval())
        states.append(state)
    assert tuple(states[1]["locator"]) == (states[0]["epoch"], states[0]["metrics"], states[0]["identity"])
    return *pair, states


def sheet(logits):
    p = logits.float().sigmoid()
    p[:, 0, :, -1] = 0
    p[:, 1, -1, :] = 0
    return p


def spatial_control(p, shift=None):
    # Operate on real horizontal/vertical edges only, preserving the padded border.
    out = torch.zeros_like(p)
    for src, dst in ((p[:, 0, :, :-1], out[:, 0, :, :-1]), (p[:, 1, :-1], out[:, 1, :-1])):
        dst.copy_(src.mean((-1, -2), keepdim=True) if shift is None else
                  torch.roll(src, (shift, shift), dims=(-2, -1)))
    return out


def oracle_ranks(p, truth, valid):
    # Reassign each image/axis's original scores to locations ordered by q.
    # Within each q class retain their original order. Keep unobserved edges intact.
    s, v = p.flatten(2), valid.flatten(2)
    q = truth.float().mean(1).flatten(2)
    src = s.masked_fill(~v, 4).argsort(dim=-1, stable=True)
    dst = (q * 3 + s).masked_fill(~v, 8).argsort(dim=-1, stable=True)
    oracle = torch.empty_like(s).scatter_(-1, dst, s.gather(-1, src))
    return torch.where(v, oracle, s).reshape_as(p)


def add_hist(table, logits, labels, valid):
    # Exact ranking of bfloat16 logits, jointly histogrammed with four GT classes.
    assert logits.dtype == torch.bfloat16 and torch.isfinite(logits).all()
    raw = logits.masked_fill(logits == 0, 0).contiguous().view(torch.int16).int()
    code = torch.where(raw < 0, -raw - 1, raw + 32768) * 4 + labels[:, 0].int() + 2 * labels[:, 1].int()
    table += np.bincount(code[valid].cpu().numpy(), minlength=65536 * 4).reshape(-1, 4)


def locator_results(hist):
    rows = []
    for name, table in hist.items():
        none, low, high, both = table[::-1].T
        n = none + low + high + both
        take = np.clip((.1 * n.sum() - (n.cumsum() - n)) / np.maximum(1, n), 0, 1)
        for label, hits in (("415", low + both), ("5775", high + both), ("both", both),
                            ("only415", low), ("only5775", high)):
            precision = hits.cumsum() / np.maximum(1, n.cumsum())
            rows.append(dict(locator=name, target=label, valid=int(n.sum()), hits=int(hits.sum()),
                             prevalence=hits.sum()/n.sum(), ap=(hits*precision).sum()/hits.sum(),
                             recall_top10=(hits*take).sum()/hits.sum(),
                             precision_top10=(hits*take).sum()/(n*take).sum()))
    return rows


def adjacent(values):
    return (F.pad(values[..., 1:] - values[..., :-1], (0, 1)),
            F.pad(values[..., 1:, :] - values[..., :-1, :], (0, 0, 0, 1)))


def observed_edges(target, mask):
    dx, dy = adjacent(target)
    vx = F.pad(mask[..., 1:] & mask[..., :-1], (0, 1))
    vy = F.pad(mask[..., 1:, :] & mask[..., :-1, :], (0, 0, 0, 1))
    x, y = (dx.abs() >= 5) & vx, (dy.abs() >= 5) & vy
    pixels = x | y | F.pad(x[..., :-1], (1, 0)) | F.pad(y[..., :-1, :], (0, 0, 1, 0))
    return (dx, dy), (x, y), mask & (F.max_pool2d(pixels.float(), 5, stride=1, padding=2) > 0)


def write_rows(out, name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def region_row(band, name, n, sse, total, bias=None):
    return dict(frequency=band, region=name, pixels=int(n), valid_fraction=n/total[0],
                rmse_db=np.sqrt(sse/n) if n else None, sse_fraction=sse/total[1],
                bias_db=bias/n if bias is not None and n else None)


def plot_example(out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with np.load(out / "example.npz") as data:
        mask = data["mask"]
        boundary_mask = data["risk_valid"]
        lo, hi = np.percentile(data["target"][mask], [1, 99])
        lim = max(1., np.percentile(np.abs(data["change"][mask]), 98))
        panels = (
            ("DEM and transmitter", data["dem"], "terrain", {}, "m"),
            ("Predicted boundary risk", np.where(boundary_mask, data["risk"], np.nan),
             "magma", dict(vmin=0, vmax=1), "probability"),
            ("Observed boundary across bands", np.where(boundary_mask, data["oracle"], np.nan),
             "Greys", dict(vmin=0, vmax=1), "fraction"),
            ("5775 MHz ground truth", np.where(mask, data["target"], np.nan),
             "viridis", dict(vmin=lo, vmax=hi), "dB"),
            ("5775 MHz prediction", np.where(mask, data["pred"], np.nan),
             "viridis", dict(vmin=lo, vmax=hi), "dB"),
            ("Extra absolute error after shifting", np.where(mask, data["change"], np.nan),
             "RdBu_r", dict(vmin=-lim, vmax=lim), "dB"),
        )
        fig, axes = plt.subplots(2, 3, figsize=(12.8, 8.1), layout="constrained")
        for ax, (title, values, cmap, limits, unit) in zip(axes.flat, panels):
            im = ax.imshow(values, cmap=plt.get_cmap(cmap).with_extremes(bad="#92b4c0"),
                           interpolation="nearest", **limits)
            r, c = data["tx"]
            ax.plot(c, r, "*", ms=10, color="#fa9d2b", mec="black", mew=.8)
            ax.set_axis_off()
            ax.set_title(title, fontsize=12)
            fig.colorbar(im, ax=ax, shrink=.72, label=unit)
        fig.suptitle(f"{SAMPLE}   |   Star = Tx. Blue-grey = no valid reference.\n"
                     "Bottom right: red = aligned boundaries reduce error; shift = 32 cells on each axis.")
        fig.savefig(out / "diagnosis_example.png", dpi=155)
        plt.close(fig)


def diagnose(args):
    device, out = args.device, args.output
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    cfg = resolve_config(CONFIG, overrides={"device": device})
    models = {v:load_pair(args.run, v, cfg, device) for v in ("base", "angle")}
    norm = models["angle"][2][0]["normalization"]
    ds = AuditScenes(cfg, "val")
    terrains, ids = np.unique([r["terrain_id"] for r in ds.source.rows], return_inverse=True)
    ex = next(i for i,r in enumerate(ds.source.rows) if r["sample_id"] == SAMPLE)
    scene_sse = np.zeros((len(ds), len(CASES), 2))
    counts = np.zeros((len(ds), 2), np.int64)
    hist = {v:np.zeros((65536, 4), np.int64) for v in models}
    cuts = torch.zeros((8, 2, 3), device=device, dtype=torch.float64)
    regional = torch.zeros((len(CASES), len(REGIONS), 2, 2), device=device, dtype=torch.float64)
    steps = torch.zeros((2, 5), device=device, dtype=torch.float64)
    freq_error = torch.zeros((3, 2), device=device, dtype=torch.float64)
    total = 0
    for dem, tx, clearance, target, mask, reference in DataLoader(ds, batch_size=16, num_workers=4, pin_memory=True):
        dem, tx, clearance, target, mask, reference = (v.to(device) for v in (dem,tx,clearance,target,mask,reference))
        target = target.float()
        common, angle, dist = geometry(dem, tx, clearance, norm)
        valid_delta, edge_mask, near = observed_edges(target, mask)
        labels, valid = edge_labels(target, mask)
        ref = reference[:,None] * common.new_tensor([.415,5.775]).sqrt()[None,:,None,None]
        row, col = torch.meshgrid(torch.arange(dem.size(-2),device=device),
                                  torch.arange(dem.size(-1),device=device), indexing="ij")
        short = ((row-tx[:,0,None,None]).square() + (col-tx[:,1,None,None]).square() <= 1)[:,None]
        region = ((ref >= 0).long() + (ref >= .6).long()).masked_fill(short, 3)
        gap = mask & (F.max_pool2d((~mask).float(), 5, stride=1, padding=2) > 0)
        masks = (mask, near, mask & ~near, gap, gap & near, near & (region == 1))
        sl = slice(total, total + len(dem))
        counts[sl] = mask.sum((-1,-2)).cpu().numpy()
        p = {}
        for variant, (locator, _, _) in models.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = locator(common, angle)
            add_hist(hist[variant], logits, labels, valid)
            p[variant] = sheet(logits)
        controls = (p["angle"], spatial_control(p["angle"], 4), spatial_control(p["angle"], 32),
                    spatial_control(p["angle"]), torch.zeros_like(p["angle"]), p["base"],
                    oracle_ranks(p["angle"], labels, valid), p["base"], p["angle"])
        geom, distance = (v.repeat_interleave(2, dim=0) for v in (common,dist))
        freq = common.new_tensor(FREQUENCIES).repeat(len(dem))
        for i, edge in enumerate(controls):
            decoder = models["base" if CASES[i] in ("base_native", "base_decoder_angle_locator") else "angle"][1]
            pred = decoder(geom, distance, edge.repeat_interleave(2, dim=0), freq).reshape_as(target)
            err = torch.where(mask, pred-target, 0.)
            sq = err.square()
            scene_sse[sl,i] = sq.sum((-1,-2), dtype=torch.float64).cpu().numpy()
            for g, local in enumerate(masks):
                regional[i,g,:,0] += local.sum((0,2,3))
                regional[i,g,:,1] += (sq * local).sum((0,2,3), dtype=torch.float64)
            if i == 0:
                for g in range(8):
                    local = mask & (region == g//2) & (near == bool(g % 2))
                    cuts[g,:,0] += local.sum((0,2,3))
                    cuts[g,:,1] += (sq * local).sum((0,2,3), dtype=torch.float64)
                    cuts[g,:,2] += (err * local).sum((0,2,3), dtype=torch.float64)
                for dt, dp, ok in zip(valid_delta, adjacent(pred), edge_mask):
                    same = dt.sign() == dp.sign()
                    for j, amt in enumerate((ok, dt.abs(), dp.abs(), same, same & (dp.abs() >= 5))):
                        steps[:,j] += (torch.where(ok, amt, 0)).sum((0,2,3), dtype=torch.float64)
                diff = (err[:,1]-err[:,0]).square()
                for j, subset in enumerate((region[:,1] < 4, region[:,1] == 0, region[:,1] == 2)):
                    m = mask.all(1) & subset
                    freq_error[j,0] += m.sum()
                    freq_error[j,1] += (diff * m).sum(dtype=torch.float64)
            if total <= ex < sl.stop and i in (0,2):
                k = ex-total
                if i == 0:
                    example = dict(dem=dem[k], tx=tx[k], risk=p["angle"][k].amax(0),
                                   oracle=labels[k].float().mean(0).masked_fill(~valid[k], -1).amax(0),
                                   target=target[k,1], mask=mask[k,1], pred=pred[k,1], risk_valid=valid[k].any(0))
                else:
                    example["change"] = err[k,1].abs() - (example["pred"]-example["target"]).abs()
                    np.savez_compressed(out / "example.npz", **{key:v.cpu().numpy() for key,v in example.items()})
        total += len(dem)
        if total % 512 == 0:
            print(f"{total}/{len(ds)}", flush=True)
    assert total == 2330 and len(terrains) == 680
    cuts, regional, steps, freq_error = (v.cpu().numpy() for v in (cuts, regional, steps, freq_error))
    np.testing.assert_array_equal(cuts[:,:,0].sum(0), counts.sum(0))
    np.testing.assert_allclose(cuts[:,:,1].sum(0), scene_sse[:,0].sum(0), rtol=1e-11)
    rmse = np.sqrt(scene_sse.sum(0) / counts.sum(0))
    rows_loc = locator_results(hist)
    for variant, native in (("angle",0),("base",7)):
        loc, reg = models[variant][2]
        np.testing.assert_allclose(rmse[native], [reg["metrics"][f"rmse{b}"] for b in BANDS], atol=.0002, rtol=0)
        for r in rows_loc:
            if r["locator"] == variant and r["target"] in ("415","5775"):
                np.testing.assert_allclose(r["ap"], loc["metrics"]["ap"+r["target"]], atol=1e-5)
    write_rows(out, "locator.csv", rows_loc)
    region_rows = []
    for j, band in enumerate(BANDS):
        overall = regional[0,0,j]
        for g, v in enumerate(cuts[:,j]):
            region_rows.append(region_row(band, GEOMETRIES[g//2]+("_near" if g%2 else "_away"), *v[:2], overall, v[2]))
        for g, label in enumerate(REGIONS):
            region_rows.append(region_row(band, label, *regional[0,g,j], overall))
    write_rows(out, "error_regions.csv", region_rows)
    write_rows(out, "jumps.csv", [dict(band=b, true_jumps=int(n), gt_amplitude_db=dt/n, predicted_amplitude_db=dp/n,
                                       correct_sign=s/n, same_sign_and_ge5=h/n)
                                  for b,(n,dt,dp,s,h) in zip(BANDS,steps)])
    write_rows(out, "frequency_difference.csv", [dict(region=r,pixels=int(n),rmse_db=np.sqrt(s/n))
                                                for r,(n,s) in zip(("all","blocked","visible_open"),freq_error)])
    by_terrain = np.zeros((len(terrains),len(CASES),2))
    terrain_n = np.zeros((len(terrains),2))
    np.add.at(by_terrain, ids, scene_sse)
    np.add.at(terrain_n, ids, counts)
    rng = np.random.default_rng(4155775)
    boot = []
    for _ in range(2000):
        pick = rng.integers(len(terrains), size=len(terrains))
        boot.append(np.sqrt(by_terrain[pick].sum(0) / terrain_n[pick].sum(0)).mean(-1))
    boot = np.array(boot)
    conditions = []
    for i, name in enumerate(CASES):
        lo, hi = np.percentile(boot[:,i]-boot[:,0], [2.5,97.5])
        conditions.append(dict(condition=name, rmse415=rmse[i,0], rmse5775=rmse[i,1], mean_rmse=rmse[i].mean(),
                               delta_from_aligned=rmse[i].mean()-rmse[0].mean(), ci95_low=lo, ci95_high=hi,
                               near415=np.sqrt(regional[i,1,0,1]/regional[i,1,0,0]),
                               near5775=np.sqrt(regional[i,1,1,1]/regional[i,1,1,0])))
    write_rows(out, "guidance.csv", conditions)
    plot_example(out)
    print(json.dumps(conditions, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(ROOT))
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/diagnosis"))
    parser.add_argument("--device", default="cuda:7")
    with torch.inference_mode():
        diagnose(parser.parse_args())
