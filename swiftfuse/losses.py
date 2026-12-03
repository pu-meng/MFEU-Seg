"""Combined Binary Cross-Entropy and Soft Dice Loss."""

import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """Combined BCE + Soft Dice loss operating on foreground probabilities in [0, 1]."""

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = probs.clamp(1e-6, 1.0 - 1e-6)
        bce = -(targets * probs.log() + (1.0 - targets) * (1.0 - probs).log()).mean()
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dims)
        denom = probs.sum(dims) + targets.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return bce + (1.0 - dice.mean())
