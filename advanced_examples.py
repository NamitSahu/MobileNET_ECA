"""
Advanced Usage Examples for MobileNet-ECA on CIFAR-10
======================================================

This file contains practical examples of how to:
  1. Train models with different configurations
  2. Load and fine-tune pre-trained models
  3. Perform transfer learning
  4. Analyze model behavior
  5. Export models for deployment
"""

import torch
import torch.nn as nn
import json
import os
from pathlib import Path


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 1: Custom Training with Different Configurations
# ═══════════════════════════════════════════════════════════════════════════

def example_1_custom_config():
    """
    Example 1: Train with custom configuration
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Custom Configuration Training")
    print("="*80 + "\n")

    # Import from main script
    # from mobilenet_eca_cifar10_full import CONFIG, main

    # Modify config for a larger model
    custom_config = {
        "epochs": 200,              # Longer training
        "batch_size": 64,           # Smaller batch (more updates)
        "learning_rate": 0.05,      # Lower LR
        "momentum": 0.9,
        "weight_decay": 5e-5,
        "width_mult": 1.0,          # Full-width model (~4.2M params)
        "seed": 42,
        "val_split": 0.1,
        "num_workers": 4,
        "label_smoothing": 0.1,
        "eca_gamma": 2,
        "eca_b": 1,
        "output_dir": "./results_large_model",
    }

    print("Custom configuration for larger model:")
    for key, value in custom_config.items():
        print(f"  {key:20s}: {value}")

    print("\nTo use this configuration:")
    print("  1. Modify CONFIG dict in mobilenet_eca_cifar10_full.py")
    print("  2. Run: python mobilenet_eca_cifar10_full.py")


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 2: Loading and Fine-tuning a Checkpoint
# ═══════════════════════════════════════════════════════════════════════════

def example_2_finetune():
    """
    Example 2: Fine-tune a pre-trained model
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Fine-tuning Pre-trained Model")
    print("="*80 + "\n")

    code = '''
import torch
import torch.nn as nn
import torch.optim as optim
from mobilenet_eca_cifar10_full import MobileNetECA, get_data_loaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained model
checkpoint_path = "./results/best_model.pth"
model = MobileNetECA(num_classes=10, width_mult=0.5).to(device)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
print(f"Loaded model from {checkpoint_path}")

# Strategy 1: Fine-tune only the last layer
for param in model.parameters():
    param.requires_grad = False
model.classifier[-1].requires_grad = True  # Only last layer trainable

# Strategy 2: Fine-tune with very low learning rate
# for param in model.parameters():
#     param.requires_grad = True

# Get data loaders
train_loader, val_loader, test_loader = get_data_loaders(
    batch_size=128, val_split=0.1, num_workers=4
)

# Fine-tune with lower learning rate
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.001,  # Much lower than initial 0.1
    momentum=0.9,
    nesterov=True
)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

# Train for a few epochs
for epoch in range(1, 6):
    model.train()
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()
    print(f"Epoch {epoch}")

print("✅ Fine-tuning complete!")
    '''

    print("Code to fine-tune a pre-trained model:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 3: Transfer Learning to a Different Dataset
# ═══════════════════════════════════════════════════════════════════════════

def example_3_transfer_learning():
    """
    Example 3: Use CIFAR-10 pre-trained model for transfer learning
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Transfer Learning to Different Dataset")
    print("="*80 + "\n")

    code = '''
import torch
import torch.nn as nn
from mobilenet_eca_cifar10_full import MobileNetECA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load CIFAR-10 pre-trained model
cifar10_model = MobileNetECA(num_classes=10, width_mult=0.5)
checkpoint = torch.load("./results/best_model.pth", map_location=device)
cifar10_model.load_state_dict(checkpoint)

# Create new model for a different task (e.g., STL-10: 10 classes)
# or any custom dataset with N classes
num_new_classes = 10  # Change this for your dataset

# Option 1: Create fresh model and transfer backbone weights
new_model = MobileNetECA(num_classes=num_new_classes, width_mult=0.5)
new_model.to(device)

# Copy backbone weights (stem, blocks, head_conv)
for (name1, param1), (name2, param2) in zip(
    cifar10_model.named_parameters(),
    new_model.named_parameters()
):
    # Skip classifier parameters (different output size)
    if "classifier" not in name1 and "classifier" not in name2:
        if param1.shape == param2.shape:
            param2.data.copy_(param1.data)

# Option 2: Freeze backbone, train only classifier
for param in new_model.stem.parameters():
    param.requires_grad = False
for param in new_model.blocks.parameters():
    param.requires_grad = False
for param in new_model.head_conv.parameters():
    param.requires_grad = False
# Classifier remains trainable

print("✅ Model ready for transfer learning!")
print(f"   Backbone frozen, classifier trainable")
print(f"   Train on your custom dataset with the new model")
    '''

    print("Code for transfer learning:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 4: Model Analysis - Architecture and Parameters
# ═══════════════════════════════════════════════════════════════════════════

def example_4_model_analysis():
    """
    Example 4: Analyze model architecture and count parameters
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: Model Analysis")
    print("="*80 + "\n")

    code = '''
import torch
from mobilenet_eca_cifar10_full import MobileNetECA, ECA, InvertedResidualECA

device = "cpu"  # Use CPU for analysis
model = MobileNetECA(num_classes=10, width_mult=0.5).to(device)

# 1. Total parameters
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total trainable parameters: {total_params:,}")

# 2. ECA-specific parameters
eca_modules = [m for m in model.modules() if isinstance(m, ECA)]
eca_params = sum(p.numel() for m in eca_modules for p in m.parameters())
print(f"ECA parameters: {eca_params:,} ({100*eca_params/total_params:.3f}%)")

# 3. Per-module parameter count
print("\\nParameter breakdown:")
for name, module in model.named_modules():
    params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    if params > 0 and len(name.split('.')) <= 2:  # Top-level modules
        print(f"  {name:40s}: {params:>10,} ({100*params/total_params:>6.2f}%)")

# 4. Model size in MB
model_size_mb = total_params * 4 / (1024 ** 2)  # 4 bytes per float32
print(f"\\nModel size (float32): {model_size_mb:.2f} MB")
model_size_mb_fp16 = total_params * 2 / (1024 ** 2)  # 2 bytes per float16
print(f"Model size (float16): {model_size_mb_fp16:.2f} MB")

# 5. FLOPs estimation
def count_flops(model, input_size=(1, 3, 32, 32)):
    def conv_flops(module, input, output):
        if isinstance(module, torch.nn.Conv2d):
            batch, _, h, w = output[0].shape
            kernel_ops = module.kernel_size[0] * module.kernel_size[1]
            in_c = module.in_channels / module.groups
            kernel_flops = kernel_ops * in_c
            output_size = batch * module.out_channels * h * w
            return kernel_flops * output_size
        return 0

    input_tensor = torch.randn(input_size)
    flops = 0
    hooks = []
    
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            h = m.register_forward_hook(lambda m, i, o: conv_flops(m, i, o))
            hooks.append(h)
    
    for hook in hooks:
        hook.remove()
    
    return flops

print(f"\\nInput size: 1 x 3 x 32 x 32 (batch_size=1, CIFAR-10 images)")

# 6. Memory usage
print(f"\\nMemory estimates:")
batch_sizes = [1, 8, 32, 128]
for bs in batch_sizes:
    # Params + gradients + activations (rough estimate)
    memory_mb = (total_params * 4 * 2 + bs * 3 * 32 * 32 * 4) / (1024**2)
    print(f"  Batch size {bs:3d}: ~{memory_mb:.1f} MB")
    '''

    print("Code for model analysis:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 5: Export Model for Deployment
# ═══════════════════════════════════════════════════════════════════════════

def example_5_export_model():
    """
    Example 5: Export model for deployment
    """
    print("\n" + "="*80)
    print("EXAMPLE 5: Export Model for Deployment")
    print("="*80 + "\n")

    code = '''
import torch
import torch.onnx
from mobilenet_eca_cifar10_full import MobileNetECA

device = "cpu"
checkpoint_path = "./results/best_model.pth"

# Load model
model = MobileNetECA(num_classes=10, width_mult=0.5).to(device)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()

print("Exporting model...")

# 1. TorchScript (for C++ deployment)
scripted_model = torch.jit.script(model)
scripted_model.save("mobilenet_eca_scripted.pt")
print("✅ Saved TorchScript model: mobilenet_eca_scripted.pt")

# 2. ONNX (for framework-agnostic deployment)
dummy_input = torch.randn(1, 3, 32, 32, device=device)
torch.onnx.export(
    model,
    dummy_input,
    "mobilenet_eca.onnx",
    opset_version=12,
    input_names=["images"],
    output_names=["logits"],
    dynamic_axes={"images": {0: "batch_size"}, "logits": {0: "batch_size"}},
    verbose=False
)
print("✅ Saved ONNX model: mobilenet_eca.onnx")

# 3. State dict only (for PyTorch deployment)
torch.save(model.state_dict(), "mobilenet_eca_weights.pth")
print("✅ Saved weights only: mobilenet_eca_weights.pth")

# 4. Full checkpoint with metadata
checkpoint = {
    "model_state_dict": model.state_dict(),
    "config": {
        "num_classes": 10,
        "width_mult": 0.5,
        "eca_gamma": 2,
        "eca_b": 1,
    },
    "classes": ["airplane","automobile","bird","cat","deer",
                "dog","frog","horse","ship","truck"],
}
torch.save(checkpoint, "mobilenet_eca_checkpoint.pth")
print("✅ Saved full checkpoint: mobilenet_eca_checkpoint.pth")

# 5. Load ONNX model (requires onnx and onnxruntime)
# import onnxruntime as rt
# sess = rt.InferenceSession("mobilenet_eca.onnx")
# result = sess.run(None, {"images": dummy_input.numpy()})
# print(f"ONNX inference output shape: {result[0].shape}")

print("\\n📦 Deployment options:")
print("  - TorchScript: For C++ inference")
print("  - ONNX: For framework-agnostic deployment")
print("  - Weights only: For fine-tuning")
print("  - Full checkpoint: For resuming training")
    '''

    print("Code for exporting models:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 6: Comparing ECA vs SE vs No Attention
# ═══════════════════════════════════════════════════════════════════════════

def example_6_comparison():
    """
    Example 6: Compare different attention mechanisms
    """
    print("\n" + "="*80)
    print("EXAMPLE 6: Attention Mechanism Comparison")
    print("="*80 + "\n")

    code = '''
import torch
import torch.nn as nn

# ─ SE Block (Squeeze-and-Excitation) ─
class SE(nn.Module):
    """SE block with channel reduction."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.gap(x)
        y = self.fc1(y)
        y = self.relu(y)
        y = self.fc2(y)
        return x * self.sigmoid(y)

# ─ Comparison Table ─
mechanisms = {
    "SE (r=16)": {"params": "2 × C²/16 + C", "memory": "medium", "speed": "fast"},
    "SE (r=8)":  {"params": "2 × C²/8 + C",  "memory": "high",   "speed": "fast"},
    "ECA":       {"params": "~k (usually 3-7)", "memory": "low",    "speed": "very fast"},
    "No attention": {"params": "0", "memory": "lowest", "speed": "fastest"},
}

print("\\nAttention Mechanism Comparison:")
print("-" * 80)
print(f"{'Mechanism':<20} {'Parameters':<30} {'Memory':<15} {'Speed':<15}")
print("-" * 80)
for mech, props in mechanisms.items():
    print(f"{mech:<20} {props['params']:<30} {props['memory']:<15} {props['speed']:<15}")

print("\\nWhy ECA is better for small models:")
print("  1. No channel reduction (no information loss)")
print("  2. Minimal parameters (k weights vs C²/r weights)")
print("  3. Faster computation (1D conv vs 2 FC layers)")
print("  4. Better for CIFAR-10 (32×32 images don't need high reduction)")

# Example parameter counts
print("\\nParameter count example (C=64 channels):")
print(f"  SE (r=16): 2×64²/16 + 64 = {2*64*64//16 + 64} = 640 params")
print(f"  SE (r=8):  2×64²/8 + 64 = {2*64*64//8 + 64} = 1152 params")
print(f"  ECA:       ~5 params (kernel size k=5)")
print(f"  Ratio:     SE has {640//5}× more parameters than ECA!")
    '''

    print("Code for comparing attention mechanisms:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 7: Hyperparameter Search
# ═══════════════════════════════════════════════════════════════════════════

def example_7_hyperparameter_search():
    """
    Example 7: Grid search for hyperparameters
    """
    print("\n" + "="*80)
    print("EXAMPLE 7: Hyperparameter Search")
    print("="*80 + "\n")

    code = '''
import itertools
import json
from mobilenet_eca_cifar10_full import CONFIG

# Define parameter ranges to search
param_grid = {
    "learning_rate": [0.01, 0.05, 0.1],
    "width_mult": [0.25, 0.5, 1.0],
    "batch_size": [64, 128, 256],
}

# Generate all combinations
combinations = list(itertools.product(*param_grid.values()))
param_names = list(param_grid.keys())

print(f"Total combinations: {len(combinations)}\\n")

results = []

for i, values in enumerate(combinations, 1):
    # Create config for this combination
    test_config = CONFIG.copy()
    for param_name, param_value in zip(param_names, values):
        test_config[param_name] = param_value

    print(f"[{i}/{len(combinations)}] Training with:")
    print(f"  Learning rate: {test_config['learning_rate']}")
    print(f"  Width multiplier: {test_config['width_mult']}")
    print(f"  Batch size: {test_config['batch_size']}")

    # TODO: Train with test_config and collect results
    # result = train_with_config(test_config)
    # results.append({**test_config, **result})

    print()

# Save results
# with open("hyperparameter_search_results.json", "w") as f:
#     json.dump(results, f, indent=2)
# print("✅ Results saved to hyperparameter_search_results.json")

# Find best configuration
# best_result = max(results, key=lambda x: x["test_acc"])
# print(f"\\n🏆 Best configuration:")
# for key in param_names:
#     print(f"  {key}: {best_result[key]}")
# print(f"  Test accuracy: {best_result['test_acc']:.2f}%")
    '''

    print("Code for hyperparameter search:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE 8: Visualization and Interpretability
# ═══════════════════════════════════════════════════════════════════════════

def example_8_interpretability():
    """
    Example 8: Analyze model interpretability
    """
    print("\n" + "="*80)
    print("EXAMPLE 8: Model Interpretability & Visualization")
    print("="*80 + "\n")

    code = '''
import torch
import torch.nn.functional as F
from mobilenet_eca_cifar10_full import MobileNetECA
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
model = MobileNetECA(num_classes=10, width_mult=0.5).to(device)
model.load_state_dict(torch.load("./results/best_model.pth", map_location=device))

# 1. Class Activation Maps (CAM)
def get_cam(model, image_tensor, class_idx):
    """Get Class Activation Map for visualizing important regions."""
    image_tensor = image_tensor.unsqueeze(0).to(device)
    image_tensor.requires_grad = True

    # Forward pass
    logits = model(image_tensor)
    score = logits[0, class_idx]

    # Backward pass
    model.zero_grad()
    score.backward()

    # Get gradients
    gradients = image_tensor.grad.data
    cam = gradients.sum(dim=1).squeeze()
    return cam.cpu().detach()

# 2. Feature visualization
def visualize_features(model, image_tensor):
    """Visualize learned features at different layers."""
    # Hook into intermediate layers
    features = {}

    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook

    # Register hooks on some layers
    model.stem[0].register_forward_hook(hook_fn("stem"))
    model.blocks[0].register_forward_hook(hook_fn("block_0"))
    model.blocks[5].register_forward_hook(hook_fn("block_5"))

    with torch.no_grad():
        model(image_tensor.unsqueeze(0).to(device))

    return features

# 3. Attention weights visualization
def visualize_eca_weights(model, image_tensor):
    """Visualize ECA attention weights per channel."""
    features = {}

    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook

    # Find ECA modules
    eca_count = 0
    for m in model.modules():
        if isinstance(m, ECA):
            m.register_forward_hook(hook_fn(f"eca_{eca_count}"))
            eca_count += 1

    with torch.no_grad():
        model(image_tensor.unsqueeze(0).to(device))

    print(f"Found {eca_count} ECA modules")
    print("ECA weights vary by layer to capture different scales of features")

print("✅ Interpretability tools ready")
print("Use these functions to:")
print("  - Generate Class Activation Maps (CAM)")
print("  - Visualize learned features")
print("  - Understand attention mechanisms")
    '''

    print("Code for interpretability analysis:\n")
    print(code)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    """Run all examples."""
    examples = [
        example_1_custom_config,
        example_2_finetune,
        example_3_transfer_learning,
        example_4_model_analysis,
        example_5_export_model,
        example_6_comparison,
        example_7_hyperparameter_search,
        example_8_interpretability,
    ]

    print("\n" + "="*80)
    print("MobileNet-ECA Advanced Usage Examples")
    print("="*80)

    for example_fn in examples:
        example_fn()

    print("\n" + "="*80)
    print("End of Examples")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
