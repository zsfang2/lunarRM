"""Lightweight U-Net baseline for lunar pathloss-map regression."""

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = min(8, out_channels)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, modulation=None) -> torch.Tensor:
        if modulation is None:
            return self.block(x)
        # Modulate after the final GroupNorm, immediately before its activation.
        for layer in self.block[:-1]:
            x = layer(x)
        gamma, beta = modulation
        return self.block[-1]((1 + gamma) * x + beta)


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, modulation=None) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((x, skip), dim=1), modulation)


class DecoderRefinement(nn.Module):
    """Full-resolution residual correction, initialized to the identity."""

    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 16, 1, bias=False), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False), nn.SiLU(),
            nn.Conv2d(16, channels, 1, bias=False),
        )
        nn.init.zeros_(self.layers[-1].weight)

    def forward(self, features):
        return features + self.layers(features)


class LunarUNet(nn.Module):
    """Three-channel input -> one normalized pathloss map."""

    def __init__(self, in_channels: int = 3, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, 2 * c)
        self.enc3 = ConvBlock(2 * c, 4 * c)
        self.enc4 = ConvBlock(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(8 * c, 16 * c)
        self.up4 = UpBlock(16 * c, 8 * c, 8 * c)
        self.up3 = UpBlock(8 * c, 4 * c, 4 * c)
        self.up2 = UpBlock(4 * c, 2 * c, 2 * c)
        self.up1 = UpBlock(2 * c, c, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        x = self.bottleneck(self.pool(e4))
        x = self.up4(x, e4)
        x = self.up3(x, e3)
        x = self.up2(x, e2)
        x = self.up1(x, e1)
        return self.head(x)
