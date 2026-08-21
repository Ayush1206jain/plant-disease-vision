"""
model.py — Model Factories for Transfer Learning (ResNet-18 & EfficientNet-B0)
===============================================================================

Provides two drop-in model builders with an identical interface:
  build_resnet18()       — ResNet-18 backbone (Day 2 baseline)
  build_efficientnet_b0() — EfficientNet-B0 backbone (Day 3 comparison)

Design decisions shared by both builders:
- Loads weights pretrained on ImageNet via the torchvision ``weights`` API
  (torchvision 0.13+), which is more explicit than the deprecated
  ``pretrained=True`` flag.
- Two fine-tuning modes:
    "feature_extract" — freeze the entire backbone; only the new
        classification head trains.  Best for small datasets or when the
        source domain (ImageNet) is very close to the target domain.
    "full_finetune"   — all layers trainable; backbone uses a 10x lower LR
        than the head to avoid catastrophic forgetting.
  For PlantVillage (~54 k images) we start with feature_extract for a
  warm-up period then switch to full_finetune — run_training() handles this.
- The original classification head is replaced with Linear(in_features,
  num_classes) with requires_grad=True regardless of finetune_mode.

ResNet-18 vs EfficientNet-B0 at a glance:
  ResNet-18      : ~11.2 M params, residual blocks, simpler architecture.
  EfficientNet-B0: ~5.3 M params, compound-scaled, MBConv blocks — often
                   better accuracy/parameter ratio at the cost of slightly
                   slower inference due to depthwise separable convolutions.
"""

from typing import Literal

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights, EfficientNet_B0_Weights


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


def build_efficientnet_b0(
    num_classes: int,
    finetune_mode: FineTuneMode = "feature_extract",
    pretrained: bool = True,
) -> nn.Module:
    """
    Build an EfficientNet-B0 model ready for fine-tuning on a custom dataset.

    Mirrors build_resnet18() exactly so it is a drop-in replacement in any
    training script that calls build_resnet18().  The only structural
    difference is the head attribute name: EfficientNet uses
    ``model.classifier`` (a Sequential of [Dropout, Linear]) rather than
    ``model.fc`` (a single Linear layer in ResNet).

    Head replacement:
        Original : model.classifier = Sequential(Dropout(p=0.2), Linear(1280, 1000))
        Replaced : model.classifier = Sequential(Dropout(p=0.2), Linear(1280, num_classes))

    Why keep the Dropout?
        EfficientNet's original head already uses p=0.2 dropout before the
        linear layer.  Preserving it maintains the regularisation that was
        tuned alongside the architecture — removing it would require
        re-tuning weight decay to compensate.

    Why EfficientNet-B0 for comparison?
        - B0 is the smallest EfficientNet variant (~5.3 M params vs
          ResNet-18's ~11.2 M), making the comparison fair in terms of
          inference cost.
        - EfficientNet uses compound scaling (depth + width + resolution
          scaled jointly) vs ResNet's residual blocks — a fundamentally
          different architectural philosophy.
        - B0 on PlantVillage typically matches or exceeds ResNet-18
          accuracy with fewer parameters, which is the main story for
          the Day 3 model selection decision.

    Parameters
    ----------
    num_classes : int
        Number of target classes (e.g. 38 for PlantVillage).
    finetune_mode : {"feature_extract", "full_finetune"}
        Same semantics as build_resnet18().
    pretrained : bool
        Whether to load ImageNet-pretrained weights (default True).

    Returns
    -------
    model : nn.Module
        EfficientNet-B0 with modified classification head, gradient flags set.
    """
    # --- Load pretrained weights --------------------------------------------
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model   = models.efficientnet_b0(weights=weights)

    # --- Apply gradient freezing based on finetune_mode --------------------
    if finetune_mode == "feature_extract":
        # Freeze ALL parameters; only the new head will be trainable.
        _set_requires_grad(model, requires_grad=False)
    elif finetune_mode == "full_finetune":
        _set_requires_grad(model, requires_grad=True)
    else:
        raise ValueError(
            f"Unknown finetune_mode: '{finetune_mode}'. "
            "Choose 'feature_extract' or 'full_finetune'."
        )

    # --- Replace the final classification layer ----------------------------
    # EfficientNet-B0 head: model.classifier = Sequential(Dropout(0.2), Linear(1280, 1000))
    # We preserve the Dropout and only replace the Linear output dimension.
    in_features = model.classifier[1].in_features   # 1280 for EfficientNet-B0
    model.classifier[1] = nn.Linear(in_features, num_classes)
    # The new Linear's parameters have requires_grad=True by default —
    # correct for both feature_extract and full_finetune modes.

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
    # Sanity check: build both models and run dummy forward passes
    NUM_CLASSES = 38  # PlantVillage default
    dummy_input = torch.randn(4, 3, 224, 224)

    # ── ResNet-18 ─────────────────────────────────────────────────────────────
    print("--- ResNet-18: feature_extract ---")
    rn_fe = build_resnet18(num_classes=NUM_CLASSES, finetune_mode="feature_extract")
    print_model_summary(rn_fe, model_name="ResNet-18 (feature_extract)")

    print("--- ResNet-18: full_finetune ---")
    rn_ft = build_resnet18(num_classes=NUM_CLASSES, finetune_mode="full_finetune")
    print_model_summary(rn_ft, model_name="ResNet-18 (full_finetune)")

    with torch.no_grad():
        out_rn = rn_fe(dummy_input)
    assert out_rn.shape == (4, NUM_CLASSES), f"ResNet-18 shape mismatch: {out_rn.shape}"
    print(f"ResNet-18 output: {tuple(out_rn.shape)}  OK")

    # ── EfficientNet-B0 ───────────────────────────────────────────────────────
    print("\n--- EfficientNet-B0: feature_extract ---")
    en_fe = build_efficientnet_b0(num_classes=NUM_CLASSES, finetune_mode="feature_extract")
    print_model_summary(en_fe, model_name="EfficientNet-B0 (feature_extract)")

    print("--- EfficientNet-B0: full_finetune ---")
    en_ft = build_efficientnet_b0(num_classes=NUM_CLASSES, finetune_mode="full_finetune")
    print_model_summary(en_ft, model_name="EfficientNet-B0 (full_finetune)")

    with torch.no_grad():
        out_en = en_fe(dummy_input)
    assert out_en.shape == (4, NUM_CLASSES), f"EfficientNet-B0 shape mismatch: {out_en.shape}"
    print(f"EfficientNet-B0 output: {tuple(out_en.shape)}  OK")

    print("\nAll model smoke tests passed.")
