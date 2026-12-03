# SwiftFuse

Official PyTorch implementation of **SwiftFuse: A Skin Lesion Segmentation Network Combining Complementary Feature Modeling and Bidirectional Cross-Source Guidance**.

**Authors**: Mengyu Pu, Peibo Song, and Fangxun Bao\*  
**Affiliation**: School of Mathematics, Shandong University, Jinan, 250100, China  
**Correspondence**: `fxbao@sdu.edu.cn`

---

## Overview

![SwiftFuse Architecture](assets/architecture.png)

SwiftFuse is an encoder–decoder skin lesion segmentation network unifying staged complementary feature modeling and channel-wise bidirectional cross-source guidance:

- **Encoder (`SwiftFormerEncoder` / EAA)**: Adapts an ImageNet-pretrained SwiftFormer-S backbone integrating local convolutions with Efficient Additive Attention (EAA) to aggregate global context at low computational overhead.
- **Bottleneck & Deep Decoder (`SSB`, `DWB`, `DualStage`)**: Sequentially deploys a Spatial–Spectral Synergy Block (SSB), a Directional Wave Block (DWB), and a Dual-Branch Decoding Module (DualStage) as conditional deep refinement modules.
- **High-Resolution Skip Connection (`DBCS`)**: Introduces a Dual-Branch Bidirectional Cross-Source Skip-Connection Module (DBCS) at the highest-resolution skip connection (`1/4` scale) to perform channel-wise bidirectional cross-source modulation between encoder boundary cues and decoder lesion-region semantics prior to fusion.

---

## Repository Structure

```text
SwiftFuse/
├── swiftfuse/
│   ├── __init__.py          # Public API: build_swiftfuse, SwiftFuse, BCEDiceLoss
│   ├── swiftformer.py       # Official SwiftFormer-S (EAA) backbone
│   ├── encoder.py           # Four-stage multi-scale encoder wrapper
│   ├── wave_operator.py     # Frequency-domain damped-wave base operator
│   ├── modules.py           # SSB, DWB, DualStage, DBCS, and DoubleConv
│   ├── model.py             # SwiftFuse network assembly & checkpoint loader
│   └── losses.py            # Combined BCE + Soft Dice loss
├── splits/
│   ├── ham10000.csv         # Deduplicated split IDs (6,983 / 1,010 / 2,020)
│   ├── isic2017.csv         # Deduplicated split IDs (1,997 / 149 / 600)
│   ├── isic2018.csv         # Deduplicated split IDs (1,780 / 258 / 518)
│   └── ph2.csv              # 7:1:2 split IDs (140 / 20 / 40)
├── train.py                 # Training script (AdamW, cosine schedule, --seed)
├── eval.py                  # Evaluation script (4-way flip TTA, Dice/IoU/HD95/ASSD)
├── assets/architecture.png
├── requirements.txt
└── LICENSE
```

---

## Main Results

Four-dataset equal-weight average performance across **HAM10000**, **ISIC2017**, **ISIC2018**, and **PH²** (`256×256` input resolution, 4-way flip TTA):

| Method | Avg. Dice (%) ↑ | Avg. IoU (%) ↑ | Avg. HD95 (px) ↓ | Avg. ASSD (px) ↓ | Params (M) ↓ | GFLOPs ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net 2D | 89.54 | 81.34 | 17.20 | 6.48 | 7.76 | 24.14 |
| MambaLiteUNet | 90.18 | 82.39 | 15.32 | 6.07 | **0.91** | **1.21** |
| CMUNeXt | 90.75 | 83.33 | 14.95 | 5.77 | 3.15 | 14.46 |
| FuseUNet | 90.81 | 83.38 | 15.07 | 5.67 | 4.69 | 7.94 |
| AD-GBC | 91.03 | 83.77 | 14.58 | 5.49 | 28.93 | 75.28 |
| FocalTransNet | 91.32 | 84.27 | 12.47 | 4.77 | 32.94 | 55.51 |
| nnU-Net 2D | 91.79 | 85.10 | 13.01 | 5.11 | 33.47 | 29.60 |
| S3H-Net | 92.23 | 85.86 | 12.03 | 4.82 | 54.09 | 24.51 |
| **SwiftFuse (Ours)** | **92.48** | **86.25** | **11.95** | **4.69** | 9.84 | 6.01 |

---

## Environment Setup

Tested with Python 3.10, PyTorch 2.3.0 (CUDA 12.1), on an NVIDIA GeForce RTX 4090 D (24 GB).

```bash
conda create -n swiftfuse python=3.10 -y
conda activate swiftfuse
pip install -r requirements.txt
```

> Note: `mamba-ssm` and `causal-conv1d` require a CUDA-enabled PyTorch environment matching your local CUDA toolkit.

---

## Quick Start

### 1. Build and Verify the Model

```python
import torch
from swiftfuse import build_swiftfuse

model = build_swiftfuse().cuda().eval()
x = torch.randn(1, 3, 256, 256, device="cuda")
with torch.no_grad():
    prob = model(x)
print("Output shape:", tuple(prob.shape))
print("Parameters:", f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
```

To initialize the encoder with official ImageNet-pretrained SwiftFormer-S weights, download `SwiftFormer_S.pth` from the [official SwiftFormer repository](https://github.com/Amshaker/SwiftFormer) and pass `--pretrained_encoder path/to/SwiftFormer_S.pth` to `train.py` (or `build_swiftfuse(pretrained_encoder_path="path/to/SwiftFormer_S.pth")`).

### 2. Datasets & Exact Splits

Download the four public dermoscopic benchmarks from their official sources:
- [HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
- [ISIC 2017](https://challenge.isic-archive.com/data/#2017)
- [ISIC 2018](https://challenge.isic-archive.com/data/#2018)
- [PH²](https://www.fc.up.pt/addi/ph2%20database.html)

Exact deduplicated train/validation/test image ID splits used in our experiments are provided under [`splits/`](splits/).

### 3. Training & Evaluation

```bash
# Train on ISIC 2018
python train.py \
  --image_dir /path/to/ISIC2018/images \
  --mask_dir /path/to/ISIC2018/masks \
  --split_csv splits/isic2018.csv \
  --pretrained_encoder /path/to/SwiftFormer_S.pth \
  --output_dir checkpoints/isic2018 \
  --seed 42

# Evaluate with 4-way flip TTA
python eval.py \
  --image_dir /path/to/ISIC2018/images \
  --mask_dir /path/to/ISIC2018/masks \
  --split_csv splits/isic2018.csv \
  --checkpoint checkpoints/isic2018/best.pth
```

---

## Pretrained Weights

Trained segmentation checkpoints for all four benchmarks will be uploaded to **GitHub Releases** upon publication.

---

## License

This repository is released under the [MIT License](LICENSE).
