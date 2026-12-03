"""Training script for SwiftFuse on dermoscopic skin lesion segmentation datasets."""

import argparse
import csv
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from swiftfuse import BCEDiceLoss, build_swiftfuse


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _find_file(root: Path, image_id: str, suffixes: Tuple[str, ...]) -> Path:
    for suf in suffixes:
        p = root / f"{image_id}{suf}"
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find file for {image_id} under {root}")


class SkinLesionDataset(Dataset):
    """Dataset loader driven by a two-column split CSV (image_id, split)."""

    IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
    MASK_SUFFIXES = ("_segmentation.png", "_lesion.bmp", ".png", ".bmp")

    def __init__(
        self,
        image_dir: Path,
        mask_dir: Path,
        split_csv: Path,
        split: str,
        image_size: int = 256,
        augment: bool = False,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.augment = augment
        with Path(split_csv).open("r", encoding="utf-8") as f:
            self.ids: List[str] = [r["image_id"] for r in csv.DictReader(f) if r["split"] == split]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_id = self.ids[idx]
        img_path = _find_file(self.image_dir, image_id, self.IMAGE_SUFFIXES)
        msk_path = _find_file(self.mask_dir, image_id, self.MASK_SUFFIXES)

        img = Image.open(img_path).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        msk = Image.open(msk_path).convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        img_np = np.asarray(img, dtype=np.float32) / 255.0
        msk_np = (np.asarray(msk, dtype=np.uint8) > 0).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                img_np = np.ascontiguousarray(img_np[:, ::-1, :])
                msk_np = np.ascontiguousarray(msk_np[:, ::-1])
            if random.random() < 0.5:
                img_np = np.ascontiguousarray(img_np[::-1, :, :])
                msk_np = np.ascontiguousarray(msk_np[::-1, :])
            k = random.randint(0, 3)
            if k:
                img_np = np.ascontiguousarray(np.rot90(img_np, k, axes=(0, 1)))
                msk_np = np.ascontiguousarray(np.rot90(msk_np, k, axes=(0, 1)))

        img_t = torch.from_numpy(img_np).permute(2, 0, 1)
        msk_t = torch.from_numpy(msk_np).unsqueeze(0)
        return img_t, msk_t


def evaluate_loss(model: torch.nn.Module, loader: DataLoader, criterion: torch.nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            probs = model(images)
            loss = criterion(probs, masks)
            total_loss += float(loss.item()) * images.size(0)
            total_samples += images.size(0)
    return total_loss / max(total_samples, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SwiftFuse for skin lesion segmentation.")
    parser.add_argument("--image_dir", type=Path, required=True, help="Directory containing dermoscopic images.")
    parser.add_argument("--mask_dir", type=Path, required=True, help="Directory containing binary segmentation masks.")
    parser.add_argument("--split_csv", type=Path, required=True, help="Split CSV file (e.g., splits/isic2018.csv).")
    parser.add_argument("--pretrained_encoder", type=str, default=None, help="Path to SwiftFormer_S.pth.")
    parser.add_argument("--output_dir", type=Path, default=Path("checkpoints"), help="Directory to save checkpoints.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_set = SkinLesionDataset(args.image_dir, args.mask_dir, args.split_csv, split="train", augment=True)
    val_set = SkinLesionDataset(args.image_dir, args.mask_dir, args.split_csv, split="val", augment=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_swiftfuse(pretrained_encoder_path=args.pretrained_encoder).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            probs = model(images)
            loss = criterion(probs, masks)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * images.size(0)
        scheduler.step()

        train_loss /= max(len(train_set), 1)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"epoch": epoch, "val_loss": val_loss, "model": model.state_dict()}, args.output_dir / "best.pth")

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:03d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | best={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
