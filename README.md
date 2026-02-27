# 🐟 FishEye-Seg | Deep Learning-Based Fish Freshness Assessment

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10+-ee4c2c?logo=pytorch)](https://pytorch.org/)
[![Segmentation](https://img.shields.io/badge/task-semantic%20segmentation-orange)](https://github.com/topics/semantic-segmentation)

---

## 📋 Overview

**FishEye-Seg** is a robust deep learning framework for **automated fish freshness assessment** using **semantic segmentation** of fish eye regions. Unlike traditional classification approaches, our system provides **pixel-level precision** in localizing eye regions, enabling detailed morphological analysis of freshness indicators such as corneal opacity, lens clarity, and tissue discoloration.

Through comprehensive evaluation of **five encoder-decoder architectures** (U-Net, DeepLabV3, PSPNet, FPN, LinkNet), we identified **Feature Pyramid Network (FPN) with ResNet-101** as the optimal model, achieving **state-of-the-art segmentation performance** with rigorous statistical validation.

---
<img width="9756" height="4813" alt="Framework Overview" src="https://github.com/user-attachments/assets/58633941-44dc-4d5a-88fd-12bd02300527" />

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **🎯 Pixel-Level Precision** | Semantic segmentation provides exact eye boundary delineation (Dice: **0.8322**) |
| **📊 Statistical Rigor** | Validated with Wilcoxon signed-rank tests (p < 0.05) and 95% bootstrap confidence intervals |
| **🔍 Model Interpretability** | Grad-CAM visualizations confirm biologically meaningful attention patterns |
| **🌍 Multi-Species Support** | Validated across **3 commercial species** (Mackerel, Tilapia, Tuna) |
| **💡 Robust Performance** | Lowest variance among all models (Dice Std: **0.0762**) |
| **⚡ Efficient Architecture** | 224×224 input resolution suitable for real-time deployment |

---

## 🏆 Performance Highlights

| Metric | Value |
|--------|-------|
| **🏆 Best Model** | FPN (ResNet-101) |
| **📊 Dice Score** | 0.8322 ± 0.0762 |
| **🎯 IoU Score** | 0.7188 ± 0.0956 |
| **📈 95% CI (Dice)** | [0.8231, 0.8413] |
| **✅ Statistical Sig** | p < 0.05 |
| **📁 Dataset Size** | 2,537 images |
| **🐟 Species** | Mackerel, Tilapia, Tuna |

---

### Pipeline Components
```bash
Input Image (224×224) → FPN + ResNet-101 (Encoder) → Binary Mask (0.8 threshold) → Grad-CAM Heatmap (Interpretability)
```

### **Training Configuration**

| Parameter | Value |
|-----------|-------|
| **Loss Function** | Binary Cross-Entropy (BCE) |
| **Optimizer** | Adam (lr = 1×10⁻⁴) |
| **Epochs** | 120 |
| **Batch Size** | 4 |
| **Input Resolution** | 224 × 224 pixels |
| **Data Augmentation** | Flip, Rotation (±15°), Color Jitter |
| **GPU** | NVIDIA RTX 4060 (8GB) |


---

## 🚀 Quick Start

### **Installation**

```bash
# Clone the repository
git clone https://github.com/yourusername/FishEye-Seg.git
cd FishEye-Seg

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
### **Prerequisite Requirements**
```bash
Python 3.8+
PyTorch 1.10+
CUDA 11.0+ (for GPU acceleration)
8GB GPU memory (minimum)
```

### **📁 Dataset Structure**
```bash
data/
├── train/
│   ├── images/          
│   └── masks/           
├── val/
│   ├── images/         
│   └── masks/
```

### **Requuirements**
```bash
torch>=1.10.0
torchvision>=0.11.0
segmentation-models-pytorch>=0.3.0
opencv-python>=4.5.0
matplotlib>=3.5.0
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
scipy>=1.7.0
```

## Usage
### **Training**
```bash
python src/train.py \
    --model fpn \
    --backbone resnet101 \
    --epochs 120 \
    --batch_size 4 \
    --lr 1e-4 \
    --data_path ./data/
```
### **Evaluation**
```bash
python src/evaluate.py \
    --weights models/fpn_resnet101_best.pth \
    --data_path ./data/test/
```
### **Inference (with Grad-CAM)**
```bash
python src/inference.py \
    --image path/to/fish_eye.jpg \
    --weights models/fpn_resnet101_best.pth \
    --gradcam \
    --output ./results/
```
---
<div align="center">

Made with ❤️ for Food Safety & Reduced Waste @ Beijing University of Chemical Technology
</div>
