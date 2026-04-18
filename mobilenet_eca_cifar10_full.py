"""
MobileNet with Efficient Channel Attention (ECA) on CIFAR-10
============================================================

This is a complete training pipeline that trains MobileNetV2-style architecture
with ECA (Efficient Channel Attention) blocks instead of SE (Squeeze-Excitation).

Features:
  - Full training loop with validation and testing
  - Learning rate scheduling with OneCycleLR
  - Checkpoint saving and best model recovery
  - Comprehensive metrics and visualizations
  - Per-class accuracy analysis
  - Confusion matrix and sample predictions
  - Training history saved to JSON

Dataset: CIFAR-10 (50k training, 10k test)
Model: MobileNetECA with width multiplier 0.5
Optimizer: SGD with Nesterov momentum
Scheduler: OneCycleLR
Loss: CrossEntropyLoss with label smoothing

Usage:
    python mobilenet_eca_cifar10_full.py
"""

import math
import time
import json
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torch.utils.data import DataLoader, random_split, Dataset
import torchvision
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix
import seaborn as sns
from typing import List, Tuple, Dict, Any

# ═══════════════════════════════════════════════════════════════════════════
# DEVICE & CONFIG
# ═══════════════════════════════════════════════════════════════════════════

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Using device: {DEVICE}")

# Hyperparameters
CONFIG = {
    "epochs": 150,
    "batch_size": 128,
    "learning_rate": 0.1,
    "momentum": 0.9,
    "weight_decay": 4e-5,
    "width_mult": 0.5,  # Model width multiplier for CIFAR-10
    "seed": 42,
    "val_split": 0.1,  # 10% validation
    "num_workers": 4,
    "label_smoothing": 0.1,
    "eca_gamma": 2,  # ECA kernel size formula parameter
    "eca_b": 1,      # ECA kernel size formula parameter
    "output_dir": "./results",
}

torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

os.makedirs(CONFIG["output_dir"], exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def get_data_loaders(
    batch_size: int,
    val_split: float,
    num_workers: int,
    data_root: str = "./data"
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Load CIFAR-10 with proper train/val/test splits.

    Args:
        batch_size: Batch size for loaders
        val_split: Fraction of training data to use as validation
        num_workers: Number of data loading workers
        data_root: Root directory to store/load dataset

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Training data transformations
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.RandomRotation(10),
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])

    # Test/validation data transformations (no augmentation)
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])

    # Load full training set
    full_train_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=train_transform
    )

    # Load test set
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True,
        transform=test_transform
    )

    # Split training into train and validation
    n_val = int(len(full_train_dataset) * val_split)
    n_train = len(full_train_dataset) - n_val

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(CONFIG["seed"])
    )

    # Create validation dataset with test transforms (no augmentation)
    val_dataset_no_aug = torchvision.datasets.CIFAR10(
        root=data_root,
        train=True,
        download=False,
        transform=test_transform
    )
    val_indices = val_dataset.indices
    val_dataset.dataset = val_dataset_no_aug

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"📊 Data loaded:")
    print(f"   Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Test: {len(test_dataset):,}")

    return train_loader, val_loader, test_loader


# ═══════════════════════════════════════════════════════════════════════════
# ECA (EFFICIENT CHANNEL ATTENTION) MODULE
# ═══════════════════════════════════════════════════════════════════════════

class ECA(nn.Module):
    """
    Efficient Channel Attention (ECA) module.

    Paper: "ECA-Net: Efficient Channel Attention for Deep Convolutional
           Neural Networks" (Wang et al., CVPR 2020)

    Instead of using FC layers with channel reduction (like SE), ECA captures
    local cross-channel interactions with a single 1D convolution whose kernel
    size k is chosen adaptively based on the number of channels:

        k = odd( |log2(C) / gamma + b / gamma| )

    This avoids the dimensionality-reduction bottleneck and uses minimal
    extra parameters (~k weights per channel).

    Args:
        channels: Number of input channels
        gamma: Parameter for adaptive kernel size formula (default: 2)
        b: Parameter for adaptive kernel size formula (default: 1)
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()

        # Compute adaptive kernel size: nearest odd integer
        t = int(abs(math.log2(channels) / gamma + b / gamma))
        k = t if t % 2 else t + 1  # Ensure k is odd
        k = max(k, 3)              # Minimum kernel size of 3

        self.gap = nn.AdaptiveAvgPool2d(1)  # Global average pooling

        # 1D convolution along the channel axis
        # Input shape: (B, 1, C)
        # Output shape: (B, 1, C) with same C due to padding
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k,
            padding=(k - 1) // 2,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: (B, C, H, W) feature map

        Returns:
            (B, C, H, W) channel-weighted feature map
        """
        # Global average pooling: (B, C, H, W) -> (B, C, 1, 1)
        y = self.gap(x)

        # Reshape for 1D conv: (B, C, 1, 1) -> (B, 1, C)
        y = y.squeeze(-1).transpose(-1, -2)

        # 1D convolution captures local cross-channel interactions
        y = self.conv(y)  # (B, 1, C)

        # Reshape back: (B, 1, C) -> (B, C, 1, 1)
        y = y.transpose(-1, -2).unsqueeze(-1)

        # Apply sigmoid to get channel attention weights
        y = self.sigmoid(y)

        # Channel-wise rescaling
        return x * y


# ═══════════════════════════════════════════════════════════════════════════
# INVERTED RESIDUAL BLOCK WITH ECA
# ═══════════════════════════════════════════════════════════════════════════

class InvertedResidualECA(nn.Module):
    """
    MobileNetV2 inverted residual block with ECA attention.

    Structure:
      1. Pointwise expansion (1×1 conv) to expand channels by factor t
      2. Depthwise convolution (3×3 grouped conv)
      3. ECA attention module
      4. Pointwise projection (1×1 conv) back to output channels
      5. Residual connection (if stride=1 and in_channels==out_channels)

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        stride: Spatial stride (1 or 2)
        expand_ratio: Channel expansion factor t (typically 6)
        eca_gamma: ECA kernel size formula parameter
        eca_b: ECA kernel size formula parameter
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 6,
        eca_gamma: int = 2,
        eca_b: int = 1,
    ) -> None:
        super().__init__()
        assert stride in (1, 2), "Stride must be 1 or 2"

        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_residual = (stride == 1) and (in_channels == out_channels)

        layers: List[nn.Module] = []

        # Pointwise expansion (skip if expand_ratio == 1)
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])

        # Depthwise convolution
        layers.extend([
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_dim,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])

        # ECA attention (replaces SE here)
        layers.append(ECA(hidden_dim, gamma=eca_gamma, b=eca_b))

        # Pointwise projection (linear, no activation)
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        if self.use_residual:
            out = out + x
        return out


# ═══════════════════════════════════════════════════════════════════════════
# MOBILENET WITH ECA BACKBONE
# ═══════════════════════════════════════════════════════════════════════════

class MobileNetECA(nn.Module):
    """
    MobileNetV2-style backbone with ECA channel attention.

    Architecture: Stem -> Inverted Residual Stages -> Head -> Classifier

    Stage configuration from MobileNetV2 Table 2:
    (expansion_factor, output_channels, num_blocks, stride)

    For CIFAR-10:
      - Stem uses stride=1 (preserve spatial resolution on 32×32 images)
      - First stage uses stride=1 instead of 2
      - Adjusted channel widths for smaller images

    Args:
        num_classes: Number of output classes (default: 10 for CIFAR-10)
        width_mult: Channel width multiplier α (default: 0.5 for small model)
        input_channels: Number of input channels (default: 3 for RGB)
        eca_gamma: ECA formula parameter γ
        eca_b: ECA formula parameter b
    """

    # MobileNetV2 configuration: (t, c, n, s)
    # t = expansion ratio
    # c = output channels
    # n = number of blocks
    # s = stride
    _STAGE_CONFIG = [
        (1,  16, 1, 1),
        (6,  24, 2, 1),  # stride 1 instead of 2 for CIFAR-10
        (6,  32, 3, 2),
        (6,  64, 4, 2),
        (6,  96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]

    def __init__(
        self,
        num_classes: int = 10,
        width_mult: float = 0.5,
        input_channels: int = 3,
        eca_gamma: int = 2,
        eca_b: int = 1,
    ) -> None:
        super().__init__()

        def _make_divisible(v: float, divisor: int = 8) -> int:
            """Ensure channel count is divisible by 8."""
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v

        # Stem: initial convolution layer
        first_channels = _make_divisible(32 * width_mult)
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels,
                first_channels,
                kernel_size=3,
                stride=1,  # stride 1 for CIFAR-10
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(first_channels),
            nn.ReLU6(inplace=True),
        )

        # Inverted residual stages
        blocks: List[nn.Module] = []
        in_ch = first_channels
        for t, c, n, s in self._STAGE_CONFIG:
            out_ch = _make_divisible(c * width_mult)
            for i in range(n):
                blocks.append(
                    InvertedResidualECA(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        stride=s if i == 0 else 1,
                        expand_ratio=t,
                        eca_gamma=eca_gamma,
                        eca_b=eca_b,
                    )
                )
                in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)

        # Head: final convolution layers
        last_channels = _make_divisible(1280 * max(1.0, width_mult))
        self.head_conv = nn.Sequential(
            nn.Conv2d(in_ch, last_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(last_channels),
            nn.ReLU6(inplace=True),
        )

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        if num_classes > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(last_channels, num_classes),
            )
        else:
            self.classifier = None

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Kaiming/Normal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the network.

        Args:
            x: (B, 3, 32, 32) CIFAR-10 image batch

        Returns:
            (B, num_classes) logits
        """
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        if self.classifier is not None:
            x = self.classifier(x)
        return x

    def get_features(self, x: Tensor) -> Tensor:
        """
        Get feature vector before classification head.

        Args:
            x: (B, 3, 32, 32) CIFAR-10 image batch

        Returns:
            (B, last_channels) feature vector
        """
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> Tuple[float, float]:
    """
    Train for one epoch.

    Args:
        model: Neural network model
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number

    Returns:
        Tuple of (average_loss, accuracy_percent)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)

        # Forward pass
        logits = model(images)
        loss = criterion(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Validate model on validation set.

    Args:
        model: Neural network model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to validate on

    Returns:
        Tuple of (average_loss, accuracy_percent)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


def test_and_predict(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    """
    Evaluate model on test set and collect predictions.

    Args:
        model: Neural network model
        test_loader: Test data loader
        device: Device to test on

    Returns:
        Tuple of (accuracy_percent, loss, predictions, labels)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return accuracy, avg_loss, all_preds, all_labels


# ═══════════════════════════════════════════════════════════════════════════
# VISUALIZATION UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def plot_training_curves(
    history: Dict[str, List[float]],
    output_dir: str,
) -> None:
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: Dictionary with keys ['train_loss', 'val_loss', 'train_acc', 'val_acc']
        output_dir: Directory to save plots
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("MobileNet-ECA Training on CIFAR-10", fontsize=16, fontweight="bold")

    # Loss curves
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2, color="#5B4FCF")
    ax.plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2, color="#E85D24", linestyle="--")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title("Loss Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Accuracy curves
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2, color="#5B4FCF")
    ax.plot(epochs, history["val_acc"], label="Validation Accuracy", linewidth=2, color="#E85D24", linestyle="--")
    if "test_acc" in history:
        ax.axhline(history["test_acc"], color="#1D9E75", linestyle=":", linewidth=2, label=f"Test: {history['test_acc']:.2f}%")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy Curves", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved training curves to {os.path.join(output_dir, 'training_curves.png')}")


def plot_confusion_matrix(
    all_preds: List[int],
    all_labels: List[int],
    output_dir: str,
) -> None:
    """
    Plot normalized confusion matrix.

    Args:
        all_preds: List of predictions
        all_labels: List of ground truth labels
        output_dir: Directory to save plot
    """
    cm = confusion_matrix(all_labels, all_preds)
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CIFAR10_CLASSES,
        yticklabels=CIFAR10_CLASSES,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved confusion matrix to {os.path.join(output_dir, 'confusion_matrix.png')}")


def plot_per_class_accuracy(
    all_preds: List[int],
    all_labels: List[int],
    test_acc: float,
    output_dir: str,
) -> None:
    """
    Plot per-class accuracy as a bar chart.

    Args:
        all_preds: List of predictions
        all_labels: List of ground truth labels
        test_acc: Overall test accuracy
        output_dir: Directory to save plot
    """
    per_class_correct = np.zeros(10)
    per_class_total = np.zeros(10)

    for pred, label in zip(all_preds, all_labels):
        per_class_total[label] += 1
        if pred == label:
            per_class_correct[label] += 1

    per_class_acc = 100.0 * per_class_correct / per_class_total

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#1D9E75" if acc >= test_acc else "#E85D24" for acc in per_class_acc]
    bars = ax.bar(CIFAR10_CLASSES, per_class_acc, color=colors, edgecolor="white", linewidth=1)

    # Add mean line
    ax.axhline(test_acc, color="#5B4FCF", linestyle="--", linewidth=2, label=f"Mean: {test_acc:.2f}%")

    # Add value labels on bars
    for bar, acc in zip(bars, per_class_acc):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title("Per-Class Accuracy", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "per_class_accuracy.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved per-class accuracy to {os.path.join(output_dir, 'per_class_accuracy.png')}")


def plot_sample_predictions(
    test_dataset: torchvision.datasets.CIFAR10,
    model: nn.Module,
    device: torch.device,
    num_samples: int = 16,
    output_dir: str = "./results",
) -> None:
    """
    Plot sample predictions from test set.

    Args:
        test_dataset: Test dataset
        model: Neural network model
        device: Device to run model on
        num_samples: Number of samples to display
        output_dir: Directory to save plot
    """
    model.eval()
    indices = np.random.choice(len(test_dataset), num_samples, replace=False)

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle("Sample Predictions (Green=Correct, Red=Incorrect)", fontsize=14, fontweight="bold")

    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])

    with torch.no_grad():
        for ax, idx in zip(axes.flat, indices):
            # Get raw image
            raw_img, true_label = test_dataset[idx]

            # Get normalized image for model
            normalized_img, _ = test_transform(raw_img), true_label

            # Predict
            pred = model(normalized_img.unsqueeze(0).to(device)).argmax(1).item()

            # Display raw image
            ax.imshow(raw_img)
            color = "#1D9E75" if pred == true_label else "#E85D24"
            ax.set_title(
                f"True: {CIFAR10_CLASSES[true_label]}\nPred: {CIFAR10_CLASSES[pred]}",
                fontsize=9,
                color=color,
                fontweight="bold",
            )
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sample_predictions.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved sample predictions to {os.path.join(output_dir, 'sample_predictions.png')}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN TRAINING SCRIPT
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Main training pipeline."""
    print("\n" + "="*80)
    print("🚀 MobileNet-ECA Training on CIFAR-10")
    print("="*80 + "\n")

    # Print config
    print("📋 Configuration:")
    for key, value in CONFIG.items():
        if key != "output_dir":
            print(f"   {key:20s}: {value}")
    print()

    # Create output directory
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # Load data
    print("📥 Loading CIFAR-10 dataset...")
    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size=CONFIG["batch_size"],
        val_split=CONFIG["val_split"],
        num_workers=CONFIG["num_workers"],
    )

    # Create model
    print("\n🏗️  Building MobileNet-ECA model...")
    model = MobileNetECA(
        num_classes=10,
        width_mult=CONFIG["width_mult"],
        eca_gamma=CONFIG["eca_gamma"],
        eca_b=CONFIG["eca_b"],
    ).to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    eca_params = sum(
        p.numel()
        for m in model.modules()
        if isinstance(m, ECA)
        for p in m.parameters()
    )

    print(f"   Total parameters     : {total_params:,}")
    print(f"   ECA parameters       : {eca_params:,} ({100*eca_params/total_params:.3f}%)")

    # Create loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smoothing"])
    optimizer = optim.SGD(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        momentum=CONFIG["momentum"],
        weight_decay=CONFIG["weight_decay"],
        nesterov=True,
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=CONFIG["learning_rate"] * 10,
        steps_per_epoch=len(train_loader),
        epochs=CONFIG["epochs"],
        pct_start=0.1,
        anneal_strategy="cos",
    )

    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_epoch = 0
    best_state = None

    # Training loop
    print("\n" + "="*80)
    print("🎓 Training...")
    print("="*80 + "\n")

    start_time = time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE, epoch
        )
        scheduler.step()

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        # Update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # Print progress
        elapsed = time.time() - start_time
        print(
            f"[{epoch:3d}/{CONFIG['epochs']}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}% | "
            f"LR: {optimizer.param_groups[0]['lr']:.5f} | "
            f"Time: {elapsed//60:.0f}m {elapsed%60:.0f}s"
        )

    print("\n" + "="*80)
    print("✅ Training complete!")
    print("="*80 + "\n")

    # Load best model and test
    print("🧪 Testing with best model...")
    model.load_state_dict(best_state)
    test_acc, test_loss, test_preds, test_labels = test_and_predict(
        model, test_loader, DEVICE
    )

    print(f"\n📊 Final Results:")
    print(f"   Best validation accuracy (epoch {best_epoch}): {best_val_acc:.2f}%")
    print(f"   Test accuracy: {test_acc:.2f}%")
    print(f"   Test loss: {test_loss:.4f}")

    # Save history
    history["test_acc"] = test_acc
    history["test_loss"] = test_loss
    history["best_val_acc"] = best_val_acc
    history["best_epoch"] = best_epoch
    history["total_params"] = total_params
    history["eca_params"] = eca_params

    history_path = os.path.join(CONFIG["output_dir"], "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n✅ Saved training history to {history_path}")

    # Save model
    model_path = os.path.join(CONFIG["output_dir"], "best_model.pth")
    torch.save(best_state, model_path)
    print(f"✅ Saved best model to {model_path}")

    # Generate visualizations
    print("\n📊 Generating visualizations...")
    plot_training_curves(history, CONFIG["output_dir"])
    plot_confusion_matrix(test_preds, test_labels, CONFIG["output_dir"])
    plot_per_class_accuracy(test_preds, test_labels, test_acc, CONFIG["output_dir"])

    # For sample predictions, we need raw images
    test_dataset_raw = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
    )
    plot_sample_predictions(test_dataset_raw, model, DEVICE, num_samples=16, output_dir=CONFIG["output_dir"])

    print("\n" + "="*80)
    print("🎉 All done! Check the results folder for outputs.")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
