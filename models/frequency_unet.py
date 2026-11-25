"""Shared ordinary U-Net with optional log-frequency FiLM and signed dB head."""

import torch
from torch import nn

from models.unet import DecoderRefinement, LunarUNet
from models.network import compose_pathloss_db


LAYER_CHANNELS = {"bottleneck": 512, "decoder_256": 256, "decoder_128": 128,
                  "decoder_64": 64, "decoder_32": 32}


class FrequencyUNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model_kind = "frequency_unet"
        self.use_fspl, self.frequency_channel = cfg.use_fspl, cfg.frequency_channel
        self.channels = len(cfg.features)
        self.frequency_index = cfg.features.index("log_frequency")
        self.signature = {"features": tuple(cfg.features), "film_enabled": cfg.film_enabled,
                          "film_layers": tuple(cfg.film_layers), "condition_dim": cfg.condition_dim,
                          "use_fspl": cfg.use_fspl, "frequency_channel": cfg.frequency_channel,
                          "width": cfg.width, "output_scale_db": 1., "frequency_unit": "Hz"}
        # Construct common weights before C-only modules, using a local RNG so
        # unrelated prior random draws and FiLM creation cannot perturb them.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            common_channels = self.channels - len(cfg.path_features)
            self.backbone = LunarUNet(in_channels=common_channels, base_channels=cfg.width)
            if cfg.film_enabled:
                self.frequency_mlp = nn.Sequential(nn.Linear(1, cfg.condition_dim), nn.SiLU(),
                                                  nn.Linear(cfg.condition_dim, cfg.condition_dim), nn.SiLU())
                self.film_projections = nn.ModuleDict({name: nn.Linear(cfg.condition_dim, 2*LAYER_CHANNELS[name]*cfg.width//32)
                                                       for name in cfg.film_layers})
                for projection in self.film_projections.values():
                    nn.init.zeros_(projection.weight)
                    nn.init.zeros_(projection.bias)
            else:
                self.frequency_mlp = None
                self.film_projections = nn.ModuleDict()
            if cfg.path_features:
                # Match the baseline's common initialization exactly. Added inputs
                # start with zero weights and learn from the same initial predictor.
                original = self.backbone.enc1.block[0]
                expanded = nn.Conv2d(self.channels, cfg.width, 3, padding=1, bias=False)
                with torch.no_grad():
                    expanded.weight.zero_()
                    expanded.weight[:, :common_channels].copy_(original.weight)
                self.backbone.enc1.block[0] = expanded

            self.decoder_refinement = None
            if cfg.decoder_refinement:
                self.decoder_refinement = DecoderRefinement(cfg.width)
                self.signature["decoder_refinement"] = True

    def get_extra_state(self):
        return self.signature.copy()

    def set_extra_state(self, state):
        if state != self.signature:
            raise ValueError("frequency model feature/conditioning/output signature mismatch")

    def residual_db(self, features, frequency_hz):
        if features.ndim != 4 or features.shape[1] != self.channels or min(features.shape[-2:]) < 16:
            raise ValueError(f"expected BCHW with {self.channels} channels and spatial size >=16")
        if not features.is_floating_point() or not torch.isfinite(features).all():
            raise ValueError("features must be finite floating values")
        if frequency_hz is None:
            raise ValueError("explicit frequency_hz is required")
        frequency = torch.as_tensor(frequency_hz, device=features.device, dtype=torch.float32)
        if frequency.shape != (features.shape[0],) or not torch.isfinite(frequency).all() or (frequency <= 0).any():
            raise ValueError("frequency_hz must contain one positive finite Hz value per sample")
        x = features
        if not self.frequency_channel:
            x = x.clone()
            x[:, self.frequency_index] = 0
        modulation = {}
        if self.frequency_mlp is not None:
            embedding = self.frequency_mlp(torch.log(frequency[:, None] / 1e9))
            for name, projection in self.film_projections.items():
                gamma, beta = projection(embedding).chunk(2, dim=1)
                modulation[name] = (gamma[:, :, None, None], beta[:, :, None, None])
        net = self.backbone
        e1 = net.enc1(x)
        e2 = net.enc2(net.pool(e1))
        e3 = net.enc3(net.pool(e2))
        e4 = net.enc4(net.pool(e3))
        x = net.bottleneck(net.pool(e4), modulation.get("bottleneck"))
        x = net.up4(x, e4, modulation.get("decoder_256"))
        x = net.up3(x, e3, modulation.get("decoder_128"))
        x = net.up2(x, e2, modulation.get("decoder_64"))
        x = net.up1(x, e1, modulation.get("decoder_32"))
        if self.decoder_refinement is not None:
            x = self.decoder_refinement(x)
        return net.head(x).float()

    def forward(self, features, baseline_db=None, frequency_hz=None):
        return compose_pathloss_db(self.residual_db(features, frequency_hz), baseline_db, use_fspl=self.use_fspl)
