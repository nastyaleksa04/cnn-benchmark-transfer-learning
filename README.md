# Image Classification Benchmark & Transfer Learning Strategies

> Benchmarking popular CNN architectures on ImageNet-1k and applying Transfer Learning to a custom dataset (The Simpsons) using PyTorch Lightning and Weights & Biases.

---

## Overview

This project explores two closely related problems:

1. **Architecture Benchmarking** — comparing AlexNet, VGG19, Inception V3, ResNet50, and EfficientNet-B7 on ImageNet-1k validation set across Top-1/Top-5 accuracy and inference speed.
2. **Transfer Learning** — fine-tuning and feature extraction using pretrained ResNet50 on a 42-class image classification task (The Simpsons characters dataset).

---

## What's Inside

| Section | Description |
|---|---|
| 🔢 Model Loading | Loading pretrained ImageNet models via `torchvision.models` |
| 📊 Benchmarking | Validating Top-1 / Top-5 accuracy + inference time on ImageNet-1k |
| 🔁 Transfer Learning | Fine Tuning vs Feature Extractor strategies on Simpsons dataset |
| ⚡ PyTorch Lightning | Training loop, logging, and metrics via `LightningModule` |
| 📈 W&B Integration | Experiment tracking and training curve visualization via WandB runs |
| 🧬 Neural Descriptors | Extracting feature embeddings from the last layer (for FID, downstream models, etc.) |

---

## Key Results

- **ResNet50** offers the best accuracy-to-speed tradeoff among tested architectures
- **VGG19** and **EfficientNet-B7** have significantly longer inference times without proportional accuracy gains
- All models achieve **Top-5 accuracy > 79%** on ImageNet-1k validation
- **Fine Tuning** converges faster and achieves higher `val_accuracy` than Feature Extractor on the Simpsons dataset
- **Feature Extractor** trains only ~86K parameters (vs 23.5M frozen), making it viable for low-resource scenarios

---

## Transfer Learning Strategies

```
Fine Tuning          — unfreeze most layers, adapt to new domain
Feature Extractor    — freeze all backbone layers, train only the classifier head
Custom CNN           — train from scratch as a baseline (SimpleConvNet via Lightning)
```

Strategy selection depends on data size and domain similarity to ImageNet:

| Data | Similar to ImageNet | Recommended |
|---|---|---|
| Small (≤10k) | ✅ Yes | Feature Extractor |
| Small (≤10k) | ❌ No | Fine Tuning (early layers) |
| Large | ✅ Yes | Fine Tuning |
| Large | ❌ No | Fine Tuning or train from scratch |

---

## Stack

```
Python            3.x
PyTorch           torch, torchvision
PyTorch Lightning training loop abstraction
Weights & Biases  experiment tracking (wandb)
Seaborn / Matplotlib  visualization
scikit-learn      train/val split
Dataset           ImageNet-1k val (Kaggle), The Simpsons (Kaggle, 42 classes)
```

---

## How to Run

**1. Install dependencies**
```bash
pip install torch torchvision pytorch-lightning wandb seaborn matplotlib scikit-learn kaggle
```

**2. Download datasets**
```bash
# ImageNet-1k validation
kaggle datasets download -d titericz/imagenet1k-val

# The Simpsons
kaggle datasets download -d alexattia/the-simpsons-characters-dataset
```

**3. Set up WandB**
```bash
wandb login
```

**4. Run the notebook**
```bash
jupyter notebook benchmarking_clas_model_transfer_learning.ipynb
```

---

## Project Structure

```
.
├── benchmarking_clas_model_transfer_learning.ipynb   # main notebook
├── data/
│   ├── imagenet-val/        # ImageNet-1k validation set
│   └── simpsons/            # The Simpsons characters dataset
└── README.md
```

---

*Author: Anastasia Alexandrova · MIPT · September 2025*
