"""
Inference and Model Utilities for MobileNet-ECA
===============================================

This module provides utilities for:
  - Loading trained models
  - Performing inference on images
  - Evaluating model performance
  - Extracting features
  - Batch prediction
"""

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
import numpy as np
from typing import List, Tuple, Dict, Union
from PIL import Image
import os
import json
import math


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# ═══════════════════════════════════════════════════════════════════════════
# ECA MODULE (copied from main script for inference)
# ═══════════════════════════════════════════════════════════════════════════

class ECA(nn.Module):
    """Efficient Channel Attention module."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs(math.log2(channels) / gamma + b / gamma))
        k = t if t % 2 else t + 1
        k = max(k, 3)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        y = self.gap(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


# ═══════════════════════════════════════════════════════════════════════════
# INVERTED RESIDUAL BLOCK (copied from main script for inference)
# ═══════════════════════════════════════════════════════════════════════════

class InvertedResidualECA(nn.Module):
    """MobileNetV2 inverted residual block with ECA attention."""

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
        assert stride in (1, 2)
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_residual = (stride == 1) and (in_channels == out_channels)
        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(
                hidden_dim, hidden_dim, kernel_size=3,
                stride=stride, padding=1, groups=hidden_dim, bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])
        layers.append(ECA(hidden_dim, gamma=eca_gamma, b=eca_b))
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        return out + x if self.use_residual else out


# ═══════════════════════════════════════════════════════════════════════════
# MOBILENET-ECA (copied from main script for inference)
# ═══════════════════════════════════════════════════════════════════════════

class MobileNetECA(nn.Module):
    """MobileNetV2-style backbone with ECA channel attention."""

    _STAGE_CONFIG = [
        (1,  16, 1, 1),
        (6,  24, 2, 1),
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
            new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
            if new_v < 0.9 * v:
                new_v += divisor
            return new_v

        first_channels = _make_divisible(32 * width_mult)
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, first_channels, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.BatchNorm2d(first_channels),
            nn.ReLU6(inplace=True),
        )

        blocks = []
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

        last_channels = _make_divisible(1280 * max(1.0, width_mult))
        self.head_conv = nn.Sequential(
            nn.Conv2d(in_ch, last_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(last_channels),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        if num_classes > 0:
            self.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(last_channels, num_classes),
            )
        else:
            self.classifier = None
        self._init_weights()

    def _init_weights(self) -> None:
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
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        if self.classifier is not None:
            x = self.classifier(x)
        return x

    def get_features(self, x: Tensor) -> Tensor:
        """Extract feature vector before classifier."""
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head_conv(x)
        x = self.pool(x)
        return torch.flatten(x, 1)


# ═══════════════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_model(
    checkpoint_path: str,
    num_classes: int = 10,
    width_mult: float = 0.5,
    device: str = "cpu",
) -> nn.Module:
    """
    Load a trained MobileNetECA model from checkpoint.

    Args:
        checkpoint_path: Path to .pth file
        num_classes: Number of output classes
        width_mult: Model width multiplier
        device: Device to load model on ('cpu' or 'cuda')

    Returns:
        Model in eval mode on specified device
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = MobileNetECA(
        num_classes=num_classes,
        width_mult=width_mult,
    )

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

class ImagePreprocessor:
    """Preprocess images for CIFAR-10 model."""

    def __init__(self, img_size: int = 32):
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616)
            ),
        ])

    def __call__(self, img: Union[Image.Image, str, np.ndarray]) -> Tensor:
        """
        Preprocess an image.

        Args:
            img: PIL Image, file path, or numpy array

        Returns:
            Preprocessed tensor (1, 3, 32, 32)
        """
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img.astype("uint8")).convert("RGB")

        return self.transform(img).unsqueeze(0)


def predict_single(
    model: nn.Module,
    img: Union[Image.Image, str, np.ndarray],
    device: str = "cpu",
) -> Dict[str, Union[str, float, List]]:
    """
    Get prediction for a single image.

    Args:
        model: Trained model
        img: Image (PIL, path, or numpy array)
        device: Device to run on

    Returns:
        Dict with 'class', 'confidence', 'scores' (per-class probabilities)
    """
    preprocessor = ImagePreprocessor()
    img_tensor = preprocessor(img).to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        pred_class = probs.argmax().item()
        confidence = probs[pred_class].item()

    return {
        "class": CIFAR10_CLASSES[pred_class],
        "class_id": pred_class,
        "confidence": float(confidence),
        "scores": {cls: float(probs[i].item())
                   for i, cls in enumerate(CIFAR10_CLASSES)}
    }


def predict_batch(
    model: nn.Module,
    images: List[Union[Image.Image, str, np.ndarray]],
    device: str = "cpu",
    batch_size: int = 32,
) -> List[Dict]:
    """
    Get predictions for multiple images.

    Args:
        model: Trained model
        images: List of images
        device: Device to run on
        batch_size: Batch size for inference

    Returns:
        List of prediction dicts
    """
    preprocessor = ImagePreprocessor()
    results = []

    for i in range(0, len(images), batch_size):
        batch_imgs = images[i:i + batch_size]
        tensors = torch.cat([preprocessor(img) for img in batch_imgs], dim=0)
        tensors = tensors.to(device)

        with torch.no_grad():
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1)

        for j in range(len(batch_imgs)):
            pred_class = probs[j].argmax().item()
            confidence = probs[j, pred_class].item()

            results.append({
                "class": CIFAR10_CLASSES[pred_class],
                "class_id": pred_class,
                "confidence": float(confidence),
                "scores": {cls: float(probs[j, k].item())
                           for k, cls in enumerate(CIFAR10_CLASSES)}
            })

    return results


def extract_features(
    model: nn.Module,
    images: List[Union[Image.Image, str, np.ndarray]],
    device: str = "cpu",
    batch_size: int = 32,
) -> np.ndarray:
    """
    Extract feature vectors from images.

    Args:
        model: Trained model (must have get_features method)
        images: List of images
        device: Device to run on
        batch_size: Batch size for inference

    Returns:
        Feature matrix (N, feature_dim)
    """
    preprocessor = ImagePreprocessor()
    features = []

    for i in range(0, len(images), batch_size):
        batch_imgs = images[i:i + batch_size]
        tensors = torch.cat([preprocessor(img) for img in batch_imgs], dim=0)
        tensors = tensors.to(device)

        with torch.no_grad():
            feat = model.get_features(tensors)
            features.append(feat.cpu().numpy())

    return np.vstack(features)


# ═══════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_on_cifar10(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Evaluate model on CIFAR-10 test set.

    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to evaluate on

    Returns:
        Dict with 'accuracy', 'loss', per-class accuracies
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0
    per_class_correct = np.zeros(10)
    per_class_total = np.zeros(10)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            for pred, label in zip(preds, labels):
                per_class_total[label.item()] += 1
                if pred == label:
                    per_class_correct[label.item()] += 1

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    per_class_acc = 100.0 * per_class_correct / per_class_total

    results = {
        "accuracy": float(accuracy),
        "loss": float(avg_loss),
        "per_class_accuracy": {
            cls: float(acc) for cls, acc in zip(CIFAR10_CLASSES, per_class_acc)
        }
    }

    return results


# ═══════════════════════════════════════════════════════════════════════════
# DEMO
# ═══════════════════════════════════════════════════════════════════════════

def demo_inference():
    """
    Demo: Load model and perform inference on a few CIFAR-10 samples.
    """
    print("="*80)
    print("MobileNet-ECA Inference Demo")
    print("="*80 + "\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Create model (can also load from checkpoint)
    print("Creating model...")
    model = MobileNetECA(num_classes=10, width_mult=0.5).to(device)
    model.eval()

    # Load CIFAR-10 test set
    print("Loading CIFAR-10 test set...")
    test_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        ),
    ])
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=test_transform
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=32, shuffle=False, num_workers=0
    )

    # Evaluate
    print("\nEvaluating on test set...")
    results = evaluate_on_cifar10(model, test_loader, device)

    print(f"\n📊 Results:")
    print(f"  Overall accuracy: {results['accuracy']:.2f}%")
    print(f"  Average loss: {results['loss']:.4f}")

    print(f"\n  Per-class accuracy:")
    for cls, acc in results["per_class_accuracy"].items():
        print(f"    {cls:15s}: {acc:6.2f}%")

    # Sample predictions
    print(f"\n📸 Sample predictions:")
    raw_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=False
    )

    indices = np.random.choice(len(raw_dataset), 5, replace=False)
    for idx in indices:
        raw_img, true_label = raw_dataset[idx]
        pred_result = predict_single(model, raw_img, device)
        true_name = CIFAR10_CLASSES[true_label]
        pred_name = pred_result["class"]
        confidence = pred_result["confidence"]
        match = "✅" if true_label == pred_result["class_id"] else "❌"
        print(f"  {match} True: {true_name:12s} | Pred: {pred_name:12s} ({confidence:.2%})")


if __name__ == "__main__":
    demo_inference()
