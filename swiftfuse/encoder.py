"""SwiftFormer-S (EAA) multi-scale encoder wrapper."""

from pathlib import Path
from typing import List, Optional

import torch
from torch import nn

from .swiftformer import SwiftFormer_S


class SwiftFormerEncoder(nn.Module):
    """Four-stage SwiftFormer-S encoder extracting features at 1/4, 1/8, 1/16, and 1/32 scales."""

    OUT_CHANNELS = (48, 64, 168, 224)

    def __init__(self, pretrained_path: Optional[str] = None):
        super().__init__()
        self.backbone = SwiftFormer_S(pretrained=False)
        if pretrained_path is not None:
            ckpt = torch.load(Path(pretrained_path), map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt.get("state_dict", ckpt))
            self.backbone.load_state_dict(state, strict=True)
        self.backbone.norm = nn.Identity()
        self.backbone.head = nn.Identity()
        if hasattr(self.backbone, "dist_head"):
            self.backbone.dist_head = nn.Identity()

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        b = self.backbone
        x = b.patch_embed(x)
        outs: List[torch.Tensor] = []
        for i, stage in enumerate(b.network):
            x = stage(x)
            if i in (0, 2, 4, 6):
                outs.append(x)
        return outs
