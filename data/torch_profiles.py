"""Uncached terrain profiles on a Torch device, using the CPU reference geometry.

Only raster shape and physical constants are reusable. DEM/Tx-dependent samples
and reductions are reconstructed on every call, including benchmark warmups.
"""

import math

import torch

from data.features import SPEED_OF_LIGHT_M_S


@torch.inference_mode()
def profile_features_torch(dem, tx, frequency_hz, *, spacing_m=1., step_m=1.,
                           tx_agl_m=3., rx_agl_m=1., chunk_size=4096):
    """Match profile_features; float64 is the default at the calling boundary.

The caller supplies a 2D float32/float64 tensor on CPU or CUDA. Receiver chunks
bound temporary storage; padding uses the farthest corner to avoid a GPU-to-CPU
maximum/synchronization for each chunk. Samples at the antennas are excluded.
    """
    if (dem.ndim != 2 or min(dem.shape) < 1 or dem.dtype not in (torch.float32, torch.float64)
            or not torch.isfinite(dem).all()):
        raise ValueError("DEM must be finite 2D float32/float64")
    if (len(tx) != 2 or any(type(v) is not int for v in tx)
            or not (0 <= tx[0] < dem.shape[0] and 0 <= tx[1] < dem.shape[1])):
        raise ValueError("TX must be two in-bounds integer raster coordinates")
    for name, value in (("spacing_m", spacing_m), ("step_m", step_m), ("frequency_hz", frequency_hz)):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in (tx_agl_m, rx_agl_m)):
        raise ValueError("antenna heights must be nonnegative and finite")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    tr, tc = tx
    height, width = dem.shape
    max_steps = max(1, math.ceil(math.hypot(max(tr, height-1-tr), max(tc, width-1-tc))*spacing_m/step_m))
    clearance = torch.zeros(dem.numel(), device=dem.device, dtype=dem.dtype)
    fresnel = torch.zeros_like(clearance)
    if max_steps > 1:
        j = torch.arange(1, max_steps, device=dem.device, dtype=dem.dtype)[None]
        tx_height = dem[tr, tc] + tx_agl_m
        for start in range(0, dem.numel(), chunk_size):
            index = torch.arange(start, min(start+chunk_size, dem.numel()), device=dem.device)
            rr, cc = index // width, index % width
            dr, dc = (rr-tr).to(dem.dtype), (cc-tc).to(dem.dtype)
            # Integer raster offsets have exact squared sums at this grid size.
            # CUDA hypot can return 123.00000000000001 for (27,120), changing
            # ceil() and hence every sample on that ray; sqrt preserves 123.
            horizontal = torch.sqrt(dr*dr+dc*dc)*spacing_m
            steps = torch.ceil(horizontal/step_m).clamp_min(1)
            valid = j < steps[:, None]
            t = (j/steps[:, None]).clamp_max(1)
            rows = (tr+dr[:, None]*t).clamp(0, height-1)
            cols = (tc+dc[:, None]*t).clamp(0, width-1)
            r0, c0 = rows.floor().long(), cols.floor().long()
            r1, c1 = (r0+1).clamp_max(height-1), (c0+1).clamp_max(width-1)
            wr, wc = rows-r0, cols-c0
            terrain = (dem[r0, c0]*(1-wr)*(1-wc) + dem[r1, c0]*wr*(1-wc)
                       + dem[r0, c1]*(1-wr)*wc + dem[r1, c1]*wr*wc)
            vertical = dem[rr, cc] + rx_agl_m - tx_height
            line = tx_height + vertical[:, None]*t
            gap = line-terrain
            slant = torch.sqrt((dr*spacing_m)**2 + (dc*spacing_m)**2 + vertical**2)
            radius = torch.sqrt((SPEED_OF_LIGHT_M_S/frequency_hz)*slant[:, None]*t*(1-t))
            ratio = (gap/radius.masked_fill(~valid, 1)).masked_fill(~valid, torch.inf)
            minimum_gap = gap.masked_fill(~valid, torch.inf).amin(1)
            minimum_ratio = ratio.amin(1)
            no_interior = steps <= 1
            clearance[index] = minimum_gap.masked_fill(no_interior, 0)
            fresnel[index] = minimum_ratio.masked_fill(no_interior, 0)
    return {"los": (clearance >= 0).reshape(dem.shape),
            "clearance_m": clearance.reshape(dem.shape), "fresnel": fresnel.reshape(dem.shape)}
