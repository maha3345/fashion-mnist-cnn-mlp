# Fashion-MNIST Image Classification: MLP vs CNN

Comparing a simple MLP baseline against a CNN on Fashion-MNIST — 70,000 grayscale images across 10 clothing categories. The core question: **how much does spatial awareness actually matter when images are only 28×28?**

---

## Overview

Two architectures trained and compared under identical conditions:

- **MLP (Baseline):** Flattens the 28×28 image to 784 pixels → 3 fully connected layers. No spatial awareness.
- **CNN:** 3 convolutional blocks (channels 1→32→64→128) with BatchNorm and MaxPool. Learns spatial features like edges and texture.

---

## Dataset

**Fashion-MNIST** — auto-downloaded via `torchvision`. 70,000 grayscale 28×28 images across 10 classes:

`T-shirt/top · Trouser · Pullover · Dress · Coat · Sandal · Shirt · Sneaker · Bag · Ankle boot`

| Split | Size |
|-------|------|
| Train | 50,000 |
| Validation | 10,000 (held out from training set) |
| Test | 10,000 |

---

## Model Architectures

### MLP Baseline
```
Flatten(784) → Linear(512) → ReLU → Dropout(0.3)
             → Linear(256) → ReLU → Dropout(0.3)
             → Linear(128) → ReLU → Dropout(0.3)
             → Linear(10)
```

### CNN
```
Conv2d(1→32, 3×3) → BN → ReLU → MaxPool(2×2)
Conv2d(32→64, 3×3) → BN → ReLU → MaxPool(2×2)
Conv2d(64→128, 3×3) → BN → ReLU
→ Flatten → Linear(1152→512) → ReLU → Dropout(0.5) → Linear(10)
```
Kaiming weight initialization. BatchNorm after every conv layer.

---

## Training Setup

| Setting | Value |
|---------|-------|
| Epochs | 20 |
| Batch size | 128 |
| Optimizer | Adam (lr=1e-3) |
| LR Scheduler | StepLR (step=7, γ=0.5) |
| Loss | CrossEntropyLoss |
| Augmentation | RandomHorizontalFlip(p=0.5), RandomCrop(28, pad=4) |
| Normalization | mean=0.2860, std=0.3530 |
| Seed | 42 |

---

## Results

| Metric | MLP | CNN |
|--------|-----|-----|
| Parameters | ~570K | ~800K |
| Test Accuracy | ~89% | ~92% |
| BatchNorm | No | Yes |
| Dropout | 0.3 | 0.5 |
| Spatial Awareness | No | Yes |

**CNN outperforms MLP by ~3%** despite similar parameter counts. Most confused pairs: Shirt↔T-shirt, Coat↔Pullover, Sneaker↔Ankle boot.

---

## What's in the Notebook

- Sample image grid (one per class)
- Training loss & validation accuracy curves (MLP vs CNN)
- CNN confusion matrix — raw counts and normalized (recall per class)
- Per-class F1 score comparison (MLP vs CNN)
- Misclassified examples with true and predicted labels
- Conv Layer 1 feature map visualization (first 15 of 32 filters)
- **Grad-CAM** — implemented from scratch with PyTorch hooks, no external library

---

## Requirements

```bash
pip install torch torchvision numpy matplotlib seaborn scikit-learn
```

GPU is used automatically if available, otherwise falls back to CPU (~30–40 min on CPU, ~5–10 min on GPU).

---

## Key Takeaways

- **BatchNorm** was the biggest stability win — without it, loss spiked randomly mid-training.
- **Spatial structure matters** even at 28×28: the CNN's accuracy gain comes entirely from detecting local patterns (edges, texture) that the MLP ignores.
- **Grad-CAM** confirmed the model focuses on actual garment shape, not background noise.
- The hardest class pairs (Shirt vs T-shirt) are genuinely ambiguous at this resolution.
