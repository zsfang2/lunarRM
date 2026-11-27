"""Single-frequency deep attenuation localization and terrain-referenced pathloss."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from data.features import BAND_FREQUENCIES_HZ, SPEED_OF_LIGHT_M_S
from data.path_features import REFERENCE_HZ
from data.torch_profiles import profile_features_torch
from experiments.boundary_guided.network import geometry
from models.unet import LunarUNet


DB_TO_LOG = math.log(10) / 10
DEEP_DB = 20.
FREQUENCIES = tuple(BAND_FREQUENCIES_HZ[b] for b in ("415", "58"))
N_FEATURES = 14


class Request(NamedTuple):
    features: torch.Tensor
    fspl: torch.Tensor
    relative_gain: torch.Tensor
    reference_pl: torch.Tensor
    narrow: torch.Tensor


def face_average(values):
    """Vertex quadrature averaged over both diagonals; replicate the border."""
    padded = F.pad(values, (1, 1, 1, 1), mode="replicate")
    neighbours = (padded[..., :-2, 1:-1] + padded[..., 2:, 1:-1]
                  + padded[..., 1:-1, :-2] + padded[..., 1:-1, 2:])
    return (2 * values + neighbours) / 6


def make_requests(dem, tx, profiles, frequency_hz, physical):
    """Build B independent requests, or B*K training requests in sample-major order."""
    if frequency_hz.ndim != 2 or frequency_hz.shape[0] != len(dem):
        raise ValueError("expected one or more requested frequencies per geometry")
    if not torch.isfinite(frequency_hz).all() or (frequency_hz <= 0).any():
        raise ValueError("frequency must be positive finite Hz")
    # Fixed metre scales; no statistics from development or evaluation terrains.
    norm = dict(geometry_config=physical, statistics=dict(rms_xyz=(255., 255., 496.),
                log_distance_mean=0., log_distance_std=math.log(512)), path_statistics=dict(rms_clearance_m=10.))
    common, angle, distance = geometry(dem, tx, profiles[:, 0], norm)
    visible = common[:, 6:7]
    support = face_average(visible)
    relative = face_average(visible / distance.square()) * distance.square()
    direct_excess = -relative.clamp_min(1e-12).log() / DB_TO_LOG
    direct_excess = torch.where(relative > 0, direct_excess, 0.)
    n = frequency_hz.shape[1]
    static = torch.cat((common, angle, support, direct_excess / DEEP_DB), dim=1).repeat_interleave(n, dim=0)
    freq = frequency_hz.float().reshape(-1, 1, 1, 1)
    fspl = 20 * (distance.repeat_interleave(n, 0).log10()
                 + (freq * (4 * math.pi / SPEED_OF_LIGHT_M_S)).log10())
    q = profiles[:, 1:2].repeat_interleave(n, 0) * (freq / REFERENCE_HZ).sqrt()
    features = torch.cat((static, q.asinh(), (freq / 1e9).log().expand_as(fspl), fspl / 100.), dim=1)
    horizontal_sq = (common[:, 2:3]*255).square() + (common[:, 3:4]*255).square()
    narrow = (q >= 0) & (q < .6) & (horizontal_sq.repeat_interleave(n, 0) > 1.001)
    return Request(features, fspl, relative.repeat_interleave(n, 0),
                   fspl + direct_excess.repeat_interleave(n, 0), narrow)


class DeepLocator(LunarUNet):
    def __init__(self):
        super().__init__(in_channels=N_FEATURES, base_channels=32)


def combine_power(fspl, relative_gain, background_db, attenuation_db, corrected):
    """Combine two effective powers in log space; attenuation is in positive dB."""
    # A missing candidate direct path contributes exactly zero gain.
    log_direct = relative_gain.clamp_min(1e-12).log().masked_fill(relative_gain == 0, -torch.inf)
    log_other = -DB_TO_LOG * (background_db + attenuation_db)
    if corrected:
        log_direct = log_direct - DB_TO_LOG * attenuation_db
    return fspl - torch.logaddexp(log_direct, log_other) / DB_TO_LOG


class AttenuationMap(LunarUNet):
    def __init__(self, corrected=True):
        super().__init__(in_channels=N_FEATURES + 1, base_channels=64)
        self.head = nn.Conv2d(64, 2, 1)
        self.corrected = corrected

    def forward(self, req, probability):
        features = torch.cat((req.features, probability), dim=1).contiguous(memory_format=torch.channels_last)
        raw = super().forward(features).float()
        background = 12. + 10. * raw[:, :1]
        attenuation = probability * DEEP_DB * F.softplus(raw[:, 1:])
        return combine_power(req.fspl, req.relative_gain, background, attenuation, self.corrected)


class SingleFrequencyMap(nn.Module):
    """Raw DEM (m), Tx (row, col) and one Hz value -> one H x W pathloss map (dB)."""
    def __init__(self, locator, decoder, physical):
        super().__init__()
        self.locator, self.decoder, self.physical = locator, decoder, physical

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state["phase"] not in ("corrected", "fixed"):
            raise ValueError("expected a second-stage best.pt")
        locator, decoder = DeepLocator(), AttenuationMap(state["phase"] == "corrected")
        locator.load_state_dict(state["full_locator"])
        decoder.load_state_dict(state["model"])
        return cls(locator, decoder, state["physical"]).to(device, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def forward(self, dem, tx, frequency_hz):
        device = next(self.parameters()).device
        dem = torch.as_tensor(dem, device=device, dtype=torch.float32)
        if dem.shape != (256, 256):
            raise ValueError("expected a 256 x 256 DEM")
        cfg = self.physical
        profiles = profile_features_torch(dem.double(), tx, REFERENCE_HZ, spacing_m=cfg["spacing_m"],
                                          tx_agl_m=cfg["tx_agl_m"], rx_agl_m=cfg["rx_agl_m"])
        paths = torch.stack((profiles["clearance_m"], profiles["fresnel"])).float()
        req = make_requests(dem[None], torch.tensor([tx], device=device), paths[None],
                            dem.new_tensor([[frequency_hz]]), cfg)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p = self.locator(req.features.contiguous(memory_format=torch.channels_last)).float().sigmoid()
        return self.decoder(req, p)[0, 0]
