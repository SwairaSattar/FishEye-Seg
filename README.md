# FishEye-Seg

**Comparative Evaluation of Deep Learning Architectures for Fish Eye Segmentation with Proof-of-Concept Freshness Screening**

`License: MIT` | `Python 3.8+` | `PyTorch 1.10+` | `Task: Semantic Segmentation`

## Overview

**FishEye-Seg** provides the code and annotation-processing pipeline accompanying our study benchmarking five encoder–decoder semantic segmentation architectures (**U-Net**, **DeepLabV3**, **PSPNet**, **FPN**, and **LinkNet**) paired with **ResNet-34** and **ResNet-101** backbones (10 configurations total) for fish eye (corneal region) segmentation on 2,537 newly annotated images from the multi-species **DaFiF** dataset (Mackerel, Tilapia, and Tuna).

![Figure 1: Overall framework of the proposed fish eye segmentation-based freshness analysis system](framework.png)

*Figure 1. Overall framework of the proposed fish eye segmentation-based freshness analysis system, spanning data preparation, supervised semantic segmentation benchmarking, statistical validation, and downstream photometric freshness screening.*

### Key Components
- **LabelMe-to-Mask Conversion (`scripts/json_to_masks.py`):** Converts LabelMe v5.5.0 corneal polygon annotations into 8-bit binary PNG masks (0 = background, 255 = foreground).
- **10-Model Segmentation & Ablation Pipeline (`src/train.py`):** Unified training and evaluation for all 5 architectures × 2 backbones, plus controlled loss-function (BCE, Dice, BCE + Dice) and probability-threshold (τ = 0.50 vs. τ = 0.80) ablation.
- **Statistical Validation (`src/evaluate_stats.py`):** Per-image Dice and IoU evaluation on the stratified test split (n = 254), 95% bootstrap confidence intervals, Shapiro–Wilk normality tests, Friedman omnibus test, and full 45-pair Benjamini–Hochberg FDR-adjusted Wilcoxon signed-rank comparisons.
- **Proof-of-Concept Freshness Screening (`src/freshness_screening.py`):** Photometric feature extraction (Gray Mean, Local Contrast, CIE L* Mean, L* Std, and L* Range), Kruskal–Wallis effect-size (η²) analysis, and binary Random Forest freshness screening (Fresh vs. Non-Fresh).

## Summary of Main Results

### 10-Model Segmentation Benchmark (Test Set, n = 254, τ = 0.80)
| Metric | Best Configuration | Value |
| :--- | :--- | :--- |
| **Best Model** | **U-Net (ResNet-34)** | BCE loss, converged at Epoch 46 |
| **Mean Dice** | U-Net (ResNet-34) | **0.8475 ± 0.0921** (95% CI: 0.8361–0.8580) |
| **Mean IoU** | U-Net (ResNet-34) | **0.7449 ± 0.1202** (95% CI: 0.7303–0.7596) |
| **Statistical Significance** | 45-pair Wilcoxon + BH-FDR | Outperformed all 9 competing models (FDR-adjusted p < 0.05) |

### Controlled Loss & Threshold Ablation (U-Net ResNet-34, n = 254)
- At **τ = 0.50**, BCE and pure Dice achieve nearly identical overlap (ΔDice = −0.0021), while BCE yields better probability calibration (Brier score **0.0233** vs. **0.0248**).
- At **τ = 0.80**, BCE achieves the highest **Precision (98.4%)** and cuts the **False Positive Rate by more than half** compared with pure Dice (**0.97%** vs. **2.05%**), reducing background contamination during downstream photometric extraction.

### Proof-of-Concept Freshness Screening (Test Set, n = 254)
- Binary Random Forest classifier (75 Fresh vs. 179 Non-Fresh) using the 5 photometric features achieved **83.8% balanced accuracy** (Fresh recall: **87.7%**, Non-Fresh recall: **79.9%**).
- Grad-CAM visualizations are used as qualitative, illustrative checks of corneal focus rather than quantitative faithfulness proof.

## Repository Structure

```text
FishEye-Seg/
├── README.md
├── LICENSE
├── requirements.txt
├── framework.png                   # Overall framework diagram (Figure 1)
├── scripts/
│   └── json_to_masks.py          # LabelMe v5.5.0 JSON -> 8-bit binary PNG masks
└── src/
    ├── train.py                  # Train/evaluate any of the 10 models + loss/threshold ablation
    ├── evaluate_stats.py         # 10-model Friedman + 45-pair BH-FDR Wilcoxon + bootstrap CIs
    └── freshness_screening.py    # Photometric feature extraction + Kruskal-Wallis + Random Forest screening
```

## Dataset & Annotations

1. **Source Images:** Download the public **DaFiF** fish freshness dataset (2,537 images across Mackerel [859], Tilapia [840], and Tuna [838] stored at 0–2 °C over 11 days; organoleptic labels per SNI 2729-2013):
   > Prasetyo E, Suciati N, Sutramiani NP, Adiananda A and Dewi APWK, DaFiF: a complete dataset for fish's freshness problems. *Data Brief* **57**:111016 (2024). https://doi.org/10.1016/j.dib.2024.111016
2. **Binary Corneal Masks:** Place the cropped eye images and corresponding 8-bit binary PNG masks in:
   ```text
   data/
   ├── imgs/     # 2,537 cropped fish eye RGB images
   └── masks/    # 2,537 corresponding 8-bit binary PNG masks (0 / 255)
   ```
   *(Splitting is performed at the image level using 80% train [2,029], 10% validation [254], and 10% test [254] stratified by species and freshness class, because DaFiF does not provide persistent individual specimen IDs.)*

## Quick Start

### Installation
```bash
git clone https://github.com/SwairaSattar/FishEye-Seg.git
cd FishEye-Seg
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

### 1. Convert LabelMe JSON Annotations to Binary PNG Masks
```bash
python scripts/json_to_masks.py --json_dir ./annotations_json --output_dir ./data/masks
```

### 2. Train a Segmentation Model (e.g., U-Net with ResNet-34, BCE Loss)
```bash
python src/train.py \
  --arch Unet \
  --encoder resnet34 \
  --loss bce \
  --epochs 120 \
  --batch_size 4 \
  --lr 1e-4 \
  --threshold 0.80 \
  --imgs_dir ./data/imgs \
  --masks_dir ./data/masks \
  --output_dir ./checkpoints/unet_resnet34_bce
```

### 3. Run 10-Model Statistical Evaluation (Friedman + 45-Pair BH-FDR Wilcoxon)
```bash
python src/evaluate_stats.py \
  --imgs_dir ./data/imgs \
  --masks_dir ./data/masks \
  --checkpoints_dir ./checkpoints \
  --threshold 0.80 \
  --output_dir ./statistical_results
```

### 4. Run Photometric Feature Extraction & Proof-of-Concept Freshness Screening
```bash
python src/freshness_screening.py \
  --imgs_dir ./data/imgs \
  --masks_dir ./data/masks \
  --output_dir ./freshness_results
```

## Limitations

All images in DaFiF were acquired under standardized laboratory lighting and pre-cropped eye framing. Segmentation metrics are reported in aggregate across Mackerel, Tilapia, and Tuna; formal species-stratified, illumination-stratified, and unconstrained retail/wet-market evaluations remain for future external validation.

## License

This project is released under the [MIT License](LICENSE).

---

<p align="center">
  <em>Developed with ❤️ for Food Safety at <strong>Beijing University of Chemical Technology</strong></em>
</p>
