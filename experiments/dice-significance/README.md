# MFEU-Seg paired Dice significance tests

The results cover **all 40 comparisons** from the manuscript's original significance table. They compare MFEU-Seg with ten models on each of four datasets. The [CSV](results.csv) preserves the unrounded raw and Holm-adjusted p-values and the anonymous signed-rank aggregates. The [verification script](reproduce.py) recomputes every p-value from those aggregates.

## Methods

- We subtract the comparator's Dice from MFEU-Seg's Dice for each paired observation. The observation is a test image for ISIC2017 (600 images), ISIC2018 (518 images), and PH² (40 images).
- For HAM10000, we use the official `lesion_id` to group 2,020 test images into 1,495 lesions. For each model separately, we take the unweighted arithmetic mean of the original per-image Dice scores within each lesion. We then pair those model-specific means by lesion and give each lesion one observation in the test. The 1,495 lesions include 408 with multiple images.
- We apply two-sided paired Wilcoxon signed-rank tests, removing zero differences and assigning midranks to ties in the absolute differences. We preserve the original p-value calculations. ISIC2017 and ISIC2018 use the normal approximation without continuity correction. HAM10000 and PH² use the exact rank-sum distribution.
- The ten comparisons in each dataset form a separate Holm correction family. Significance is determined from the unrounded adjusted p-value at `p < 0.05`.

The observed direction compares the positive and negative rank sums for the paired differences. A larger positive sum favors MFEU-Seg; a larger negative sum favors the comparator. In the tables, **Not significant** means that the adjusted p-value does not meet the threshold. An observed direction on such a row is descriptive.

These tests use the recorded per-image Dice scores from the manuscript evaluations. In the HAM10000 benchmark, CMUNeXt, FuseUNet, AD-GBC, and S3H-Net used a threshold of at least 128 on the resized 8-bit masks, while MFEU-Seg and the other six models used a nonzero threshold. FocalTransNet uses the original 224 × 224 model input and saved binary predictions. For scoring, those predictions are mapped to the common 256 × 256 grid using OpenCV nearest-neighbor interpolation (INTER_NEAREST) and compared with the original nonzero-binarized 256 × 256 ground truth. The other nine comparisons retain their recorded per-image Dice scores. The image- or lesion-level ranks and the pixel-pooled Dice in the main results summarize performance differently.

## Results

| Dataset | Favors MFEU-Seg | Not significant | Favors comparator |
| --- | ---: | ---: | ---: |
| ISIC2017 | 6 | 3 | 1 |
| ISIC2018 | 6 | 4 | 0 |
| HAM10000 | 10 | 0 | 0 |
| PH² | 6 | 4 | 0 |
| **Total** | **28** | **11** | **1** |

### ISIC2017

| Comparator | Raw p | Holm p | Observed rank direction | Holm outcome |
| --- | ---: | ---: | --- | --- |
| nnU-Net 2D | 0.0016074066 | 0.0096444396 | MFEU-Seg | MFEU-Seg |
| VM-UNet | 8.0686057e-55 | 8.0686057e-54 | MFEU-Seg | MFEU-Seg |
| U-Net 2D | 6.4705738e-10 | 5.8235164e-09 | MFEU-Seg | MFEU-Seg |
| MambaLiteUNet | 0.061374535 | 0.18412361 | MFEU-Seg | Not significant |
| CMUNeXt | 0.0042210851 | 0.021105425 | MFEU-Seg | MFEU-Seg |
| FuseUNet | 0.077153997 | 0.18412361 | MFEU-Seg | Not significant |
| AD-GBC | 3.1769625e-05 | 0.00022238738 | MFEU-Seg | MFEU-Seg |
| FocalTransNet | 5.5670779e-06 | 4.4536623e-05 | MFEU-Seg | MFEU-Seg |
| S3H-Net | 0.011076124 | 0.044304494 | Comparator | Comparator |
| SkinFormer | 0.072618406 | 0.18412361 | MFEU-Seg | Not significant |

### ISIC2018

| Comparator | Raw p | Holm p | Observed rank direction | Holm outcome |
| --- | ---: | ---: | --- | --- |
| nnU-Net 2D | 0.93790835 | 0.93790835 | Comparator | Not significant |
| VM-UNet | 1.9066953e-09 | 1.9066953e-08 | MFEU-Seg | MFEU-Seg |
| U-Net 2D | 0.002550949 | 0.012754745 | MFEU-Seg | MFEU-Seg |
| MambaLiteUNet | 0.015664878 | 0.062659511 | MFEU-Seg | Not significant |
| CMUNeXt | 7.5987591e-05 | 0.00053191314 | MFEU-Seg | MFEU-Seg |
| FuseUNet | 3.8893569e-07 | 3.5004212e-06 | MFEU-Seg | MFEU-Seg |
| AD-GBC | 0.06860399 | 0.13720798 | MFEU-Seg | Not significant |
| FocalTransNet | 0.0015659615 | 0.0093957691 | MFEU-Seg | MFEU-Seg |
| S3H-Net | 0.03254898 | 0.097646939 | MFEU-Seg | Not significant |
| SkinFormer | 2.4890373e-05 | 0.00019912298 | MFEU-Seg | MFEU-Seg |

### HAM10000

| Comparator | Raw p | Holm p | Observed rank direction | Holm outcome |
| --- | ---: | ---: | --- | --- |
| nnU-Net 2D | 1.1453418e-11 | 3.4360254e-11 | MFEU-Seg | MFEU-Seg |
| VM-UNet | 9.5869049e-72 | 9.5869049e-71 | MFEU-Seg | MFEU-Seg |
| U-Net 2D | 1.4093451e-32 | 7.0467255e-32 | MFEU-Seg | MFEU-Seg |
| MambaLiteUNet | 1.6211371e-57 | 1.2969097e-56 | MFEU-Seg | MFEU-Seg |
| CMUNeXt | 1.7448459e-11 | 3.4896918e-11 | MFEU-Seg | MFEU-Seg |
| FuseUNet | 6.248863e-71 | 5.6239767e-70 | MFEU-Seg | MFEU-Seg |
| AD-GBC | 3.4471804e-33 | 2.0683082e-32 | MFEU-Seg | MFEU-Seg |
| FocalTransNet | 1.8702708e-42 | 1.3091895e-41 | MFEU-Seg | MFEU-Seg |
| S3H-Net | 0.0056535628 | 0.0056535628 | MFEU-Seg | MFEU-Seg |
| SkinFormer | 3.7584952e-12 | 1.5033981e-11 | MFEU-Seg | MFEU-Seg |

### PH²

| Comparator | Raw p | Holm p | Observed rank direction | Holm outcome |
| --- | ---: | ---: | --- | --- |
| nnU-Net 2D | 0.55369956 | 1 | MFEU-Seg | Not significant |
| VM-UNet | 0.20159339 | 0.60478018 | MFEU-Seg | Not significant |
| U-Net 2D | 9.4465149e-05 | 0.00075572119 | MFEU-Seg | MFEU-Seg |
| MambaLiteUNet | 1.0404974e-05 | 0.00010404974 | MFEU-Seg | MFEU-Seg |
| CMUNeXt | 1.4300893e-05 | 0.00012870804 | MFEU-Seg | MFEU-Seg |
| FuseUNet | 0.12471638 | 0.49886554 | MFEU-Seg | Not significant |
| AD-GBC | 0.0040521098 | 0.024312659 | MFEU-Seg | MFEU-Seg |
| FocalTransNet | 0.0042444521 | 0.024312659 | MFEU-Seg | MFEU-Seg |
| S3H-Net | 0.80572698 | 1 | Comparator | Not significant |
| SkinFormer | 0.00028057558 | 0.001964029 | MFEU-Seg | MFEU-Seg |

## Reproduce the p-values

From this directory, with Python and NumPy installed:

```sh
python reproduce.py
```

The CSV stores the number of paired observations and nonzero differences, the positive and negative rank sums, and any tied rank blocks. A tie block of `start:length` gives the 1-based position and size of a block in the ordered nonzero absolute differences. A blank field means there were no tied ranks. These aggregates suffice to reproduce the normal-approximation and exact p-values, the four Holm adjustments, and all decision labels. For the exact calculations, the script sums the two symmetric tails of the null distribution of the rank sum. For the normal approximation, it uses the variance of the signed ranks, including the effects of midranks. The export does not include image identifiers, lesion identifiers, individual scores, or predictions.

To regenerate the aggregates from separate per-image result files, join the two models' Dice scores by test-image ID and subtract the matched scores. For HAM10000, first join the public metadata by image ID and perform the per-model lesion averaging above. When a result file stores only confusion counts, calculate per-image Dice as `2 * TP / (2 * TP + FP + FN)` under the original evaluation convention. Use the 256 × 256 confusion counts for FocalTransNet and the recorded counts or Dice scores for the other models. Remove zero differences before rank calculation and sum the midranks by sign.
