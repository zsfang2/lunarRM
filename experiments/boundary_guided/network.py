"""Frequency-free boundary localization and boundary-conditioned, single-band regression."""

from dataclasses import replace
import math

import torch
from torch import nn
from torch.nn import functional as F

from data.features import SPEED_OF_LIGHT_M_S
from models.frequency_unet import FrequencyUNet
from models.unet import LunarUNet


def geometry(dem, tx, clearance, norm):
    """Batched DEMs (metres), Tx row/col and canonical minimum clearance (metres)."""
    batch, h, w = dem.shape
    cfg, stats = norm["geometry_config"], norm["statistics"]
    spacing = cfg["spacing_m"]
    dx = (torch.arange(w, device=dem.device)[None, None, :] - tx[:, 1, None, None]) * spacing
    dy = (torch.arange(h, device=dem.device)[None, :, None] - tx[:, 0, None, None]) * spacing
    dx, dy = dx.expand_as(dem), dy.expand_as(dem)
    marker = (dx == 0) & (dy == 0)
    dz = (dem - dem[torch.arange(batch, device=dem.device), tx[:, 0], tx[:, 1]][:, None, None]
          + cfg["rx_agl_m"] - cfg["tx_agl_m"])
    horizontal = (dx.square() + dy.square()).sqrt()
    distance = (horizontal.square() + dz.square()).sqrt().clamp_min(cfg["min_distance_m"])
    gy, gx = torch.gradient(dem, spacing=spacing, dim=(1, 2))
    slope = -(gx * dx + gy * dy) / horizontal.clamp_min(spacing)
    angle = (torch.atan2(-dz, horizontal) - slope.atan()).masked_fill(marker, 0)
    sx, sy, sz = [v or 1. for v in stats["rms_xyz"]]
    common = torch.stack(((dem / 496).clamp(0, 1), marker, dx / sx, dy / sy, dz / sz,
                          (distance.log() - stats["log_distance_mean"]) / (stats["log_distance_std"] or 1.),
                          clearance >= 0, clearance / (norm["path_statistics"]["rms_clearance_m"] or 1.)), 1)
    return common, angle[:, None], distance[:, None]


class Locator(LunarUNet):
    def __init__(self, variant):
        super().__init__(in_channels=9, base_channels=32)
        self.head = nn.Conv2d(32, 2, 1)
        self.use_angle = {"base": False, "angle": True}[variant]
        with torch.no_grad():
            self.enc1.block[0].weight[:, -1].zero_()

    def forward(self, common, angle):
        x = torch.cat((common, angle if self.use_angle else torch.zeros_like(angle)), 1)
        return super().forward(x.contiguous(memory_format=torch.channels_last))

    def probabilities(self, common, angle):
        x, y = self(common, angle).float().sigmoid().unbind(1)
        return torch.stack((F.pad(x[..., :-1], (0, 1)), F.pad(y[:, :-1], (0, 0, 0, 1))), 1)


class MapRegressor(FrequencyUNet):
    def __init__(self, cfg):
        edges = ("boundary_x", "boundary_y")
        super().__init__(replace(cfg, features=cfg.features + edges, path_features=cfg.path_features + edges))

    def forward(self, common, distance, boundary, frequency_hz):
        """One requested frequency per item, one loss map per item."""
        freq = frequency_hz.float().reshape(-1, 1, 1, 1)
        log_f = (freq / 1e9).log().expand_as(distance)
        features = torch.cat((common[:, :6], log_f, common[:, 6:], boundary), 1)
        fspl = 20 * (distance.log10() + freq.log10() + math.log10(4 * math.pi / SPEED_OF_LIGHT_M_S))
        return super().forward(features.contiguous(memory_format=torch.channels_last), fspl, frequency_hz)


def edge_labels(target, mask):
    """B,band,H,W -> B,band,axis,H,W labels and B,axis,H,W common-valid pairs."""
    common = mask.all(dim=1)
    x = F.pad((target[..., 1:] - target[..., :-1]).abs() >= 5, (0, 1))
    y = F.pad((target[..., 1:, :] - target[..., :-1, :]).abs() >= 5, (0, 0, 0, 1))
    vx = F.pad(common[..., 1:] & common[..., :-1], (0, 1))
    vy = F.pad(common[..., 1:, :] & common[..., :-1, :], (0, 0, 0, 1))
    return torch.stack((x, y), dim=2), torch.stack((vx, vy), dim=1)
