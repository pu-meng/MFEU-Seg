"""Evaluation script for SwiftFuse with 4-way flip Test-Time Augmentation (TTA)."""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.utils.data import DataLoader

from swiftfuse import build_swiftfuse
from train import SkinLesionDataset


def predict_mirror4(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    """4-way flip TTA: identity, horizontal flip, vertical flip, and both."""
    p0 = model(images)
    p1 = torch.flip(model(torch.flip(images, dims=[3])), dims=[3])
    p2 = torch.flip(model(torch.flip(images, dims=[2])), dims=[2])
    p3 = torch.flip(model(torch.flip(images, dims=[2, 3])), dims=[2, 3])
    return 0.25 * (p0 + p1 + p2 + p3)


def surface_distances(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """Compute HD95 and ASSD in pixels between two binary masks."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    if not pred_b.any() and not gt_b.any():
        return 0.0, 0.0
    if not pred_b.any() or not gt_b.any():
        diag = float(np.hypot(*pred_b.shape))
        return diag, diag

    pred_border = pred_b ^ binary_erosion(pred_b)
    gt_border = gt_b ^ binary_erosion(gt_b)
    dt_gt = distance_transform_edt(~gt_border)
    dt_pred = distance_transform_edt(~pred_border)
    d_pred_to_gt = dt_gt[pred_border]
    d_gt_to_pred = dt_pred[gt_border]
    all_d = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    hd95 = float(np.percentile(all_d, 95))
    assd = float(all_d.mean())
    return hd95, assd


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained SwiftFuse checkpoint.")
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--mask_dir", type=Path, required=True)
    parser.add_argument("--split_csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--no_tta", action="store_true", help="Disable 4-way flip TTA.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = SkinLesionDataset(args.image_dir, args.mask_dir, args.split_csv, split=args.split, augment=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = build_swiftfuse().load_checkpoint(str(args.checkpoint)).to(device).eval()

    tp = fp = fn = 0
    hd95_list = []
    assd_list = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            probs = model(images) if args.no_tta else predict_mirror4(model, images)
            preds = (probs.cpu().numpy() >= 0.5).astype(np.uint8)[:, 0]
            gts = (masks.numpy() >= 0.5).astype(np.uint8)[:, 0]
            for p, g in zip(preds, gts):
                tp += int((p & g).sum())
                fp += int((p & (1 - g)).sum())
                fn += int(((1 - p) & g).sum())
                hd95, assd = surface_distances(p, g)
                hd95_list.append(hd95)
                assd_list.append(assd)

    dice = 100.0 * (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    iou = 100.0 * tp / max(tp + fp + fn, 1.0)
    print(f"Split: {args.split} ({len(dataset)} images) | TTA: {'off' if args.no_tta else 'mirror4'}")
    print(f"Dice: {dice:.2f}% | IoU: {iou:.2f}% | HD95: {np.mean(hd95_list):.2f} px | ASSD: {np.mean(assd_list):.2f} px")


if __name__ == "__main__":
    main()
