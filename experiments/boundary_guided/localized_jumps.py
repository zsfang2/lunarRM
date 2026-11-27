"""Measure signed map jumps conditional on the locator's pooled top 10% of edges."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F

from .diagnose import BANDS, adjacent, load_pair, sheet, write_rows
from .network import edge_labels, geometry
from .scenes import Scenes
from .train import CONFIG, FREQUENCIES, ROOT
from training.config import resolve_config


def evaluate(root, out, device, map_phase="map"):
    cfg = resolve_config(CONFIG, overrides={"device": device})
    locator, decoder, states = load_pair(root, "angle", cfg, device, map_phase=map_phase)
    ds = Scenes(cfg, "val")
    n = np.zeros(65536, np.int64)
    totals = np.zeros((2, 6, len(n)))
    for dem, tx, clearance, target, mask, _ in DataLoader(ds, batch_size=16, num_workers=4):
        dem, tx, clearance, target, mask = (v.to(device) for v in (dem,tx,clearance,target,mask))
        target = target.float()
        common, angle, dist = geometry(dem, tx, clearance, states[0]["normalization"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = locator(common, angle)
        labels, valid = edge_labels(target, mask)
        raw = logits.masked_fill(logits == 0, 0).contiguous().view(torch.int16).int()
        key = torch.where(raw < 0, -raw - 1, raw + 32768)
        n += np.bincount(key[valid].cpu().numpy(), minlength=len(n))
        args = [v.repeat_interleave(2, dim=0) for v in (common, dist, sheet(logits))]
        pred = decoder(*args, common.new_tensor(FREQUENCIES).repeat(len(dem))).reshape_as(target)
        dt, dp = (torch.stack(adjacent(value), dim=2) for value in (target, pred))
        own_valid = torch.stack((F.pad(mask[..., :-1] & mask[..., 1:], (0,1)),
                                 F.pad(mask[..., :-1,:] & mask[..., 1:,:], (0,0,0,1))), dim=2)
        for b in range(2):
            selected = valid & labels[:,b]
            k = key[selected].cpu().numpy()
            t, p = dt[:,b][selected], dp[:,b][selected]
            exact = (p.sign() == t.sign()) & (p.abs() >= 5)
            def near(sign):
                predicted = own_valid[:,b] & (sign * dp[:,b] >= 5)
                return F.max_pool2d(predicted.float(), 5, stride=1, padding=2)[selected] > 0
            tolerant = ((t > 0) & near(1)) | ((t < 0) & near(-1))
            totals[b,0] += np.bincount(k, minlength=len(n))
            for j, value in enumerate((t.abs(), p.abs(), p.sign() == t.sign(), exact, tolerant), 1):
                totals[b,j] += np.bincount(k, weights=value.cpu().numpy(), minlength=len(n))
    n = n[::-1]
    take = np.clip((n.sum()*.1 - n.cumsum() + n) / np.maximum(n, 1), 0, 1)
    rows = []
    for b, band in enumerate(BANDS):
        for region, weight in (("highest_risk_10pct",take),("other_90pct",1-take)):
            count, gt, pred, sign, exact, tolerant = totals[b,:,::-1] @ weight
            rows.append(dict(band=band, region=region, true_jumps_tie_weighted=count,
                             fraction_of_true_jumps=count/totals[b,0].sum(),
                             gt_amplitude_db=gt/count, predicted_amplitude_db=pred/count, correct_sign=sign/count,
                             exact_same_sign_ge5=exact/count, recall_radius2_same_sign_ge5=tolerant/count))
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out, "localized_jumps.csv", rows)
    print(rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(ROOT))
    parser.add_argument("--output", type=Path, default=Path("reports/boundary_guided/diagnosis"))
    parser.add_argument("--device", default="cuda:7")
    parser.add_argument("--map-phase", choices=("map", "map_signed_grad"), default="map")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(args.device)
    with torch.inference_mode():
        if args.map_phase != "map" and args.output == Path("reports/boundary_guided/diagnosis"):
            args.output = args.run / "angle" / args.map_phase
        evaluate(args.run, args.output, args.device, args.map_phase)
