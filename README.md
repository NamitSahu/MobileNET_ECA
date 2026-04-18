# MobileNet with Efficient Channel Attention (ECA) on CIFAR-10

A complete implementation of MobileNetV2-style architecture with ECA (Efficient Channel Attention) blocks instead of traditional SE (Squeeze-Excitation) blocks. Trained and evaluated on CIFAR-10.

## 📋 Overview

This project implements:
- **MobileNetECA**: A lightweight CNN with inverted residual blocks
- **ECA Module**: Efficient Channel Attention with adaptive 1D convolutions
- **Full Training Pipeline**: Complete training, validation, testing, and evaluation
- **Comprehensive Visualizations**: Loss curves, accuracy curves, confusion matrix, per-class accuracy, sample predictions

### Key Features

✅ **Efficient Channel Attention (ECA)**
- Replaces SE blocks with 1D convolution
- Adaptive kernel size based on channel count
- Minimal parameter overhead (~0.1% of total)
- Better than SE for small models

✅ **Architecture Optimized for CIFAR-10**
- Stem stride = 1 (preserve 32×32 resolution)
- Width multiplier = 0.5 (lightweight model)
- ~1M total parameters

✅ **Advanced Training Techniques**
- Label smoothing (ε=0.1)
- Data augmentation (crop, flip, color jitter, rotation)
- OneCycleLR scheduler
- SGD with Nesterov momentum
- Best model checkpoint saving

✅ **Comprehensive Evaluation**
- Training/validation/test metrics
- Per-class accuracy analysis
- Confusion matrix
- Sample prediction visualization
- Metrics saved to JSON

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install torch torchvision matplotlib seaborn scikit-learn numpy
```

For GPU support (optional):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. Run Training

```bash
python mobilenet_eca_cifar10_full.py
```

The script will:
1. Automatically download CIFAR-10 (first run only)
2. Train for 150 epochs
3. Save results to `./results/` directory

### 3. View Results

After training completes, check the `./results/` directory:

```
results/
├── training_curves.png          # Loss and accuracy curves
├── confusion_matrix.png         # Normalized confusion matrix
├── per_class_accuracy.png       # Per-class accuracy bar chart
├── sample_predictions.png       # 16 sample predictions
├── history.json                 # Training metrics (JSON)
└── best_model.pth               # Best model checkpoint
```

## 📊 Expected Results

With the default configuration on CIFAR-10:
- **Test Accuracy**: ~88-92%
- **Training Time**: ~60-90 minutes (GPU), ~10-15 hours (CPU)
- **Best validation accuracy**: Usually achieved around epoch 100-130

## 🏗️ Architecture Details

### MobileNetECA Backbone

```
Input (32×32×3)
    ↓
Stem: Conv 3×3, stride=1 → 32 channels
    ↓
Inverted Residual Stages:
  Stage 1: (t=1,  c=16,  n=1, s=1) → expand
  Stage 2: (t=6,  c=24,  n=2, s=1) → expand, stride
  Stage 3: (t=6,  c=32,  n=3, s=2) → expand, stride
  Stage 4: (t=6,  c=64,  n=4, s=2) → expand, stride
  Stage 5: (t=6,  c=96,  n=3, s=1) → expand
  Stage 6: (t=6,  c=160, n=3, s=2) → expand, stride
  Stage 7: (t=6,  c=320, n=1, s=1) → expand
    ↓
Head: Conv 1×1 → 640 channels
    ↓
Global Average Pooling
    ↓
Classifier: Dropout + Linear → 10 classes
```

### Inverted Residual + ECA Block

```
Input (B, C_in, H, W)
    ↓
Pointwise Expansion: 1×1 Conv
  C_in → C_in × t channels
    ↓
Depthwise: 3×3 Conv (grouped)
  With stride s
    ↓
ECA Module: ⭐
  - Global Avg Pool
  - 1D Conv (adaptive kernel k)
  - Sigmoid activation
  - Channel-wise scaling
    ↓
Pointwise Projection: 1×1 Conv
  C_in × t → C_out channels
    ↓
Residual Connection (if stride=1 and C_in==C_out)
    ↓
Output (B, C_out, H', W')
```

### ECA Module

The ECA (Efficient Channel Attention) module:

1. **Global Average Pooling**: (B, C, H, W) → (B, C, 1, 1)
2. **Reshape**: (B, C, 1, 1) → (B, 1, C)
3. **1D Convolution**: 
   - Kernel size: k = odd(|log₂(C)/γ + b/γ|) with γ=2, b=1
   - Captures local cross-channel interactions
   - No dimensionality reduction
4. **Sigmoid**: Apply sigmoid to get attention weights
5. **Channel-wise Scaling**: (B, C, H, W) × (B, C, 1, 1)

**Adaptive Kernel Sizes**:
- C=16  → k=3
- C=24  → k=3
- C=32  → k=3
- C=64  → k=5
- C=96  → k=5
- C=160 → k=5
- C=320 → k=7

## ⚙️ Configuration

Edit the `CONFIG` dictionary in the script to customize:

```python
CONFIG = {
    "epochs": 150,              # Number of training epochs
    "batch_size": 128,          # Batch size
    "learning_rate": 0.1,       # Initial learning rate
    "momentum": 0.9,            # SGD momentum
    "weight_decay": 4e-5,       # L2 regularization
    "width_mult": 0.5,          # Model width multiplier
    "seed": 42,                 # Random seed
    "val_split": 0.1,           # Validation split ratio
    "num_workers": 4,           # Data loading workers
    "label_smoothing": 0.1,     # Label smoothing parameter
    "eca_gamma": 2,             # ECA kernel formula param
    "eca_b": 1,                 # ECA kernel formula param
    "output_dir": "./results",  # Output directory
}
```

## 📈 Training Details

### Learning Rate Schedule

Uses **OneCycleLR**:
- Warmup: 10% of epochs, from lr to 10×lr
- Annealing: 90% of epochs, from 10×lr to 0 (cosine)

### Optimizer

**SGD with Nesterov momentum**:
- Momentum: 0.9
- Weight decay: 4e-5
- Nesterov: True

### Loss Function

**CrossEntropyLoss** with label smoothing (ε=0.1)

### Data Augmentation

**Training**:
- Random crop (32×32, padding=4)
- Random horizontal flip (p=0.5)
- Random rotation (±10°)
- Color jitter (brightness, contrast, saturation ±20%)

**Validation/Test**:
- No augmentation
- Just normalization

### Normalization

CIFAR-10 statistics (ImageNet-style):
```python
mean = (0.4914, 0.4822, 0.4465)
std  = (0.2470, 0.2435, 0.2616)
```

## 📊 Output Metrics

### history.json

Contains:
- `train_loss`: List of training losses per epoch
- `val_loss`: List of validation losses per epoch
- `train_acc`: List of training accuracies per epoch
- `val_acc`: List of validation accuracies per epoch
- `lr`: List of learning rates per epoch
- `test_acc`: Final test accuracy
- `test_loss`: Final test loss
- `best_val_acc`: Best validation accuracy achieved
- `best_epoch`: Epoch with best validation accuracy
- `total_params`: Total trainable parameters
- `eca_params`: ECA-specific parameters

### Visualizations

1. **training_curves.png**: Loss and accuracy curves during training
2. **confusion_matrix.png**: Normalized confusion matrix (test set)
3. **per_class_accuracy.png**: Accuracy for each CIFAR-10 class
4. **sample_predictions.png**: 16 random test samples with predictions

## 🔍 Hyperparameter Tuning

To improve performance, try:

```python
# For better accuracy (slower training):
CONFIG["epochs"] = 200           # More epochs
CONFIG["batch_size"] = 64        # Smaller batches
CONFIG["learning_rate"] = 0.05   # Lower LR
CONFIG["width_mult"] = 1.0       # Full-width model

# For faster training (less accuracy):
CONFIG["epochs"] = 50            # Fewer epochs
CONFIG["batch_size"] = 256       # Larger batches
CONFIG["width_mult"] = 0.25      # Narrower model
```

## 🐛 Troubleshooting

### Out of Memory (OOM)

```python
CONFIG["batch_size"] = 64   # Reduce batch size
CONFIG["num_workers"] = 2   # Reduce data workers
```

### Slow training

```python
CONFIG["num_workers"] = 0   # Disable multiprocessing
# Or use GPU (CUDA)
```

### Dataset not found

The script automatically downloads CIFAR-10. Make sure you have:
- Stable internet connection
- ~200MB free disk space
- Permissions to create `./data/` directory

## 📚 References

### Papers

1. **ECA-Net**: Wang et al., "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks", CVPR 2020
   - https://arxiv.org/abs/1910.03151

2. **MobileNetV2**: Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018
   - https://arxiv.org/abs/1801.04381

3. **SE-Net**: Hu et al., "Squeeze-and-Excitation Networks", CVPR 2018
   - https://arxiv.org/abs/1709.01507

## 📝 License

This implementation is provided as-is for educational and research purposes.

## 🤝 Contributing

Feel free to modify and improve the code:
- Try different architectures
- Experiment with hyperparameters
- Combine with other attention mechanisms
- Test on other datasets

## 📧 Questions?

If you have questions about the implementation:
1. Check the docstrings in the code
2. Review the configuration section
3. Refer to the papers mentioned above

---

**Happy training! 🚀**
