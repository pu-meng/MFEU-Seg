"""SwiftFuse network assembly and checkpoint loader."""

from pathlib import Path
from typing import List, Optional

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import SwiftFormerEncoder
from .modules import DBCS, DWB, DoubleConv, DualStage, SSB


class SwiftFuseDecoder(nn.Module):
    """Four-stage decoder integrating SSB, DWB, DualStage, and DBCS."""

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList([
            DoubleConv(128, 64),
            DoubleConv(256, 128),
            DualStage(512, 256),
            DWB(),
        ])
        self.ups = nn.ModuleList([
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.ConvTranspose2d(512, 256, 2, stride=2),
        ])
        self.head = nn.Conv2d(64, 1, 1)
        self.ssb = SSB()
        self.dbcs = DBCS()

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        x = self.stages[3](self.ssb(features[3]))
        for level in (2, 1, 0):
            x = self.ups[level](x)
            s = features[level]
            if level == 0:
                s, x = self.dbcs(s, x)
            x = self.stages[level](torch.cat([x, s], dim=1))
        logits = F.interpolate(self.head(x), size=(256, 256), mode="bilinear", align_corners=False)
        return torch.sigmoid(logits)


class SwiftFuse(nn.Module):
    """SwiftFuse skin lesion segmentation network.

    Expects RGB inputs in [0, 1] of shape (B, 3, 256, 256) and returns
    foreground probabilities of shape (B, 1, 256, 256).
    """

    def __init__(self, pretrained_encoder_path: Optional[str] = None):
        super().__init__()
        self.encoder = SwiftFormerEncoder(pretrained_path=pretrained_encoder_path)
        self.align = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, 1)
            for in_ch, out_ch in zip(SwiftFormerEncoder.OUT_CHANNELS, (64, 128, 256, 512))
        ])
        self.decoder = SwiftFuseDecoder()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 256, 256):
            raise ValueError(f"Expected input shape (B, 3, 256, 256), got {tuple(x.shape)}")
        feats = self.encoder((x - self.mean) / self.std)
        aligned = [proj(f) for proj, f in zip(self.align, feats)]
        return self.decoder(aligned)

    def load_checkpoint(self, path: str) -> "SwiftFuse":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt.get("state_dict", ckpt))
        remapped = {}
        for k, v in state.items():
            nk = k.replace("decoder.e2.", "decoder.ssb.").replace("decoder.e3.", "decoder.dbcs.")
            remapped[nk] = v
        self.load_state_dict(remapped, strict=True)
        return self


def build_swiftfuse(pretrained_encoder_path: Optional[str] = None) -> SwiftFuse:
    """Build SwiftFuse (9.84 M parameters, 6.01 GFLOPs at 256x256)."""
    return SwiftFuse(pretrained_encoder_path=pretrained_encoder_path)
