# MFEU-Seg

Official PyTorch implementation of **MFEU-Seg: Multi-scale Feature Extraction and Utilization for Skin Lesion Segmentation**.

**Authors**: Mengyu Pu, Peibo Song, Hongfan Zhao, Xin Kang, and Fangxun Bao\*  
**Affiliation**: School of Mathematics, Shandong University, Jinan, 250100, China  
**Correspondence**: `fxbao@sdu.edu.cn`

---

## Overview

![MFEU-Seg Architecture](assets/architecture.png)

MFEU-Seg is an encoder–decoder skin lesion segmentation network combining multi-scale feature extraction in the encoder with multi-stage feature processing and bidirectional skip guidance in the decoder:

- **Encoder (`SwiftFormerEncoder` / EAA)**: Adapts an ImageNet-pretrained SwiftFormer-S backbone integrating local convolutions with efficient additive attention (EAA) to extract multi-scale local and global representations at low computational cost.
- **Bottleneck & Deep Decoder (`SSB`, `DWB`, `DBB`)**: Sequentially deploys a Spatial-Spectral Block (SSB), a Directional Wave Block (DWB), and a Dual-Branch Block (DBB) to enhance features via channel weighting based on frequency information, directional wave propagation, and parallel sequence modeling and local convolution.
- **High-Resolution Skip Connection (`BGFB`)**: Introduces a Bidirectional Gated Fusion Block (BGFB) at the highest-resolution skip connection (`1/4` scale) to separately generate frequency-spatial features from encoder and decoder features and enable mutual guidance prior to concatenation.

> **Implementation Naming Note**: To preserve full compatibility with existing training scripts, public APIs, and released checkpoint parameter keys, the Python package retains the original `swiftfuse` package name and internal class/attribute names (`SwiftFuse` → **MFEU-Seg**, `DualStage` → **DBB**, `DBCS` → **BGFB**). All network architectures, parameter counts (`9.84 M`), GFLOPs (`6.01`), and weights are identical to the paper.

---

## Repository Structure

```text
MFEU-Seg/
├── swiftfuse/
│   ├── __init__.py          # Public API: build_swiftfuse, SwiftFuse, BCEDiceLoss
│   ├── swiftformer.py       # Official SwiftFormer-S (EAA) backbone
│   ├── encoder.py           # Four-stage multi-scale encoder wrapper
│   ├── wave_operator.py     # Frequency-domain damped-wave base operator
│   ├── modules.py           # SSB, DWB, DualStage (DBB), DBCS (BGFB), and DoubleConv
│   ├── model.py             # MFEU-Seg (SwiftFuse) network assembly & checkpoint loader
│   └── losses.py            # Combined BCE + Soft Dice loss
├── experiments/
│   └── dice-significance/   # Full 40 paired Wilcoxon tests (README.md, results.csv, reproduce.py)
├── splits/
│   ├── isic2017.csv         # Deduplicated split IDs (1,997 / 149 / 600)
│   ├── isic2018.csv         # Deduplicated split IDs (1,780 / 258 / 518)
│   ├── ham10000.csv         # Deduplicated split IDs (6,983 / 1,010 / 2,020)
│   └── ph2.csv              # 7:1:2 split IDs (140 / 20 / 40)
├── train.py                 # Training script (AdamW, cosine schedule, --seed)
├── eval.py                  # Evaluation script (4-way flip TTA, Dice/IoU/HD95/ASSD)
├── assets/architecture.png
├── requirements.txt
└── LICENSE
```

---

## Main Results

Four-dataset equal-weight average performance across **ISIC2017**, **ISIC2018**, **HAM10000**, and **PH²** (`256×256` evaluation grid, 4-way flip TTA; matching Table 3 of the paper):

| Method | Params (M) ↓ | GFLOPs ↓ | Avg. Dice (%) ↑ | Avg. IoU (%) ↑ | Avg. HD95 (px) ↓ | Avg. ASSD (px) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| nnU-Net 2D | 33.47 | 29.60 | 91.79 | 85.10 | 13.01 | 5.11 |
| VM-UNet | 27.43 | 13.20 | 88.69 | 80.57 | 20.44 | 8.86 |
| U-Net 2D (Baseline) | 7.76 | 24.14 | 89.54 | 81.34 | 17.20 | 6.48 |
| MambaLiteUNet | **0.91** | **1.21** | 90.18 | 82.39 | 15.32 | 6.07 |
| CMUNeXt | 3.15 | 14.46 | 90.75 | 83.33 | 14.95 | 5.77 |
| FuseUNet | 4.69 | 7.94 | 90.81 | 83.38 | 15.07 | 5.67 |
| AD-GBC | 28.93 | 75.28 | 91.03 | 83.77 | 14.58 | 5.49 |
| FocalTransNet | 32.94 | 55.51 | 91.31 | 84.26 | 14.30 | 5.44 |
| S3H-Net | 54.09 | 24.51 | 92.23 | 85.86 | 12.03 | 4.82 |
| SkinFormer | 6.52 | 12.53 | 90.71 | 83.25 | 15.03 | 6.51 |
| **MFEU-Seg (Ours)** | 9.84 | 6.01 | **92.48** | **86.25** | **11.95** | **4.69** |

Full paired Wilcoxon signed-rank statistical test results across all four datasets (40 comparisons with Holm correction) are provided in [`experiments/dice-significance/`](experiments/dice-significance/).

---

## Environment Setup

Tested with Python 3.10, PyTorch 2.3.0 (CUDA 12.1), on an NVIDIA GeForce RTX 4090 D (24 GB).

```bash
conda create -n mfeu-seg python=3.10 -y
conda activate mfeu-seg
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
- [ISIC 2017](https://challenge.isic-archive.com/data/#2017)
- [ISIC 2018](https://challenge.isic-archive.com/data/#2018)
- [HAM10000](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T)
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
