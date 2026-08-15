"""
model.py — ResNet-18 Model Factory for Transfer Learning
=========================================================

Design decisions:
- Loads weights pretrained on ImageNet from torchvision (via the new
  ``weights`` API introduced in torchvision 0.13+, which is more explicit
  than the deprecated ``pretrained=True`` flag).
- Two fine-tuning modes are supported:
    "feature_extract" — freeze all backbone layers, train only the new
        classification head. Best when data is small (<5 k images) and the
        source domain (ImageNet) is close to the target domain.
    "full_finetune"   — unfreeze all layers, train end-to-end with a small
        learning rate.  Best when you have enough data and want to adapt
        the backbone features to domain-specific patterns.
  For PlantVillage (~54 k images) a common strategy is to start with
  feature_extract for a few warm-up epochs, then switch to full_finetune
  — the Day 2 training script will handle that schedule.
- The original FC layer (512 → 1000) is replaced with a new Linear layer
  (512 → num_classes) whose weights are randomly initialised. Only this new
  layer has require_grad=True in feature_extract mode.
"""

from typing import Literal

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


# ─── Fine-tuning mode type alias ─────────────────────────────────────────────
FineTuneMode = Literal["feature_extract", "full_finetune"]


def build_resnet18(
    num_classes: int,
    finetune_mode: FineTuneMode = "feature_extract",
    pretrained: bool = True,
) -> nn.Module:
    """
    Build a ResNet-18 model ready for fine-tuning on a custom dataset.

    Parameters
    ----------
    num_classes : int
        Number of target classes (e.g. 38 for PlantVillage).  Passed as a
        parameter so this function works for any dataset, not just
        PlantVillage.
    finetune_mode : {"feature_extract", "full_finetune"}
        Controls which layers are trainable:
        - "feature_extract" : freeze all backbone layers; only the new FC
          head is trained.  Fast and less prone to overfitting.
        - "full_finetune"   : all layers are trainable (though you should
          still use a lower LR for the backbone vs. the head).
    pretrained : bool
        Whether to load ImageNet-pretrained weights (default True).

    Returns
    -------
    model : nn.Module
        ResNet-18 with modified classification head, gradient flags set.
    """
    # --- Load pretrained weights --------------------------------------------
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    # --- Apply gradient freezing based on finetune_mode --------------------
    if finetune_mode == "feature_extract":
        # Freeze ALL parameters first; we will unfreeze only the new head.
        _set_requires_grad(model, requires_grad=False)
    elif finetune_mode == "full_finetune":
        # All layers remain trainable — nothing to freeze.
        _set_requires_grad(model, requires_grad=True)
    else:
        raise ValueError(
            f"Unknown finetune_mode: '{finetune_mode}'. "
            "Choose 'feature_extract' or 'full_finetune'."
        )

    # --- Replace the final classification layer ----------------------------
    # ResNet-18's original head: model.fc = Linear(512, 1000)
    # We replace it with Linear(512, num_classes).
    # The new layer's parameters have requires_grad=True by default,
    # which is what we want in both modes.
    in_features = model.fc.in_features       # 512 for ResNet-18
    model.fc = nn.Linear(in_features, num_classes)

    return model


# ─── Utility helpers ─────────────────────────────────────────────────────────

def _set_requires_grad(model: nn.Module, requires_grad: bool) -> None:
    """Set requires_grad for every parameter in the model."""
    for param in model.parameters():
        param.requires_grad = requires_grad


def count_trainable_params(model: nn.Module) -> int:
    """Return the number of trainable (gradient-enabled) parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    """Return the total number of parameters (trainable + frozen)."""
    return sum(p.numel() for p in model.parameters())


def print_model_summary(model: nn.Module, model_name: str = "ResNet-18") -> None:
    """Print a concise summary of the model's trainable parameter count."""
    trainable = count_trainable_params(model)
    total     = count_total_params(model)
    frozen    = total - trainable

    print(f"\n{'='*50}")
    print(f"  Model : {model_name}")
    print(f"{'='*50}")
    print(f"  Total parameters     : {total:,}")
    print(f"  Trainable parameters : {trainable:,}")
    print(f"  Frozen parameters    : {frozen:,}")
    print(f"  Trainable ratio      : {100 * trainable / total:.1f}%")
    print(f"{'='*50}\n")


# ─── Quick smoke-test ────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Sanity check: build model, run a dummy forward pass
    NUM_CLASSES = 38  # PlantVillage default

    print("--- Feature-extract mode ---")
    model_fe = build_resnet18(num_classes=NUM_CLASSES, finetune_mode="feature_extract")
    print_model_summary(model_fe, model_name="ResNet-18 (feature_extract)")

    print("--- Full fine-tune mode ---")
    model_ft = build_resnet18(num_classes=NUM_CLASSES, finetune_mode="full_finetune")
    print_model_summary(model_ft, model_name="ResNet-18 (full_finetune)")

    # Verify output shape with a dummy batch (batch=4, C=3, H=224, W=224)
    dummy_input = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        out = model_fe(dummy_input)
    print(f"Output shape: {out.shape}")  # Expected: torch.Size([4, 38])
    assert out.shape == (4, NUM_CLASSES), "Output shape mismatch!"
    print("Smoke test passed.")
