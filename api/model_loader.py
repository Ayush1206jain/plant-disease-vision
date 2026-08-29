"""
model_loader.py — Singleton Model Loader for VisionServe Inference
===================================================================

Loads the PyTorch model exactly once at application startup and exposes
it via module-level state so every request shares the same in-memory
model without redundant I/O or GPU allocation.

Configuration (environment variables or module constants):
  MODEL_ARCHITECTURE      : "resnet18" | "efficientnet_b0"
  MODEL_CHECKPOINT_PATH   : path to the .pth checkpoint file
  CLASS_NAMES_PATH        : path to a JSON file produced by
                            scripts/export_class_names.py — preferred source
                            for class names; does not require the dataset.
  DATA_ROOT               : fallback dataset root if CLASS_NAMES_PATH is not
                            set; requires the full training dataset on disk.

Design decisions:
  - Environment-variable driven config: swapping the active model requires
    only changing two env vars and restarting the server — no code change.
    This is the simplest possible model versioning scheme for a portfolio
    project and covers the Day 5 requirement explicitly.
  - class_names are loaded from CLASS_NAMES_PATH (a JSON array produced by
    scripts/export_class_names.py) when that env var is set.  This is the
    preferred production path: it requires only a small JSON file alongside
    the checkpoint, not the full training dataset.
  - DATA_ROOT scanning is kept as a fallback for development workflows where
    the dataset is already on disk.  A warning is logged so the fallback is
    never silent in production.
  - The model is moved to eval() mode and kept there permanently.  eval()
    disables Dropout and switches BatchNorm to use running statistics instead
    of batch statistics — both are required for deterministic, correct
    single-image inference.
  - device is auto-detected (CUDA > MPS > CPU) so the same code runs on a
    GPU cloud instance without modification.
  - load_checkpoint() from src/train.py is the canonical way to restore a
    checkpoint in this project (it reads the "model_state" key saved by
    _save_checkpoint).  Using it here keeps the save/load contract in one
    place and avoids duplicating key names.
"""

import json
import os
from typing import List, Tuple

import torch
import torch.nn as nn

# ── Project src imports ──────────────────────────────────────────────────────
# Add project root to sys.path so this module can be imported whether you run
# `uvicorn api.main:app` from the project root OR `python -m api.main`.
import sys
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.model import build_resnet18, build_efficientnet_b0
from src.train import load_checkpoint


# ─── Configuration ────────────────────────────────────────────────────────────
# To swap the active model, set these environment variables and restart the
# server — no code changes needed.
#
# Defaults point to the ResNet-18 38-class checkpoint trained on Day 4.
# When the EfficientNet-B0 38-class checkpoint is available, change
# MODEL_ARCHITECTURE to "efficientnet_b0" and MODEL_CHECKPOINT_PATH to the
# new checkpoint path.

MODEL_ARCHITECTURE: str = os.environ.get(
    "MODEL_ARCHITECTURE", "resnet18"
)
MODEL_CHECKPOINT_PATH: str = os.environ.get(
    "MODEL_CHECKPOINT_PATH", "models/resnet18_38class_balanced.pth"
)
# Preferred: a JSON array file produced by scripts/export_class_names.py.
# Does not require the training dataset to be present at inference time.
CLASS_NAMES_PATH: str = os.environ.get(
    "CLASS_NAMES_PATH", "models/class_names_38.json"
)
# Fallback: scan this directory for class subfolders (requires full dataset).
DATA_ROOT: str = os.environ.get(
    "DATA_ROOT", "dataset/archive/PlantVillage/PlantVillage"
)

# API version string — bump this when the API contract changes.
API_VERSION: str = "1.0.0"


# ─── Device auto-detection ───────────────────────────────────────────────────

def _get_device() -> torch.device:
    """Auto-detect the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─── Class name derivation ────────────────────────────────────────────────────

def _get_class_names(data_root: str) -> List[str]:
    """
    Derive class names from the ImageFolder-compatible dataset directory.

    Returns the alphabetically sorted list of subdirectory names, which
    exactly matches the class ordering that torchvision.datasets.ImageFolder
    assigns when building class_to_idx during training.  This one-to-one
    correspondence means model output index i maps to class_names[i].

    Parameters
    ----------
    data_root : str
        Path to the dataset root containing one subdirectory per class.

    Returns
    -------
    class_names : List[str]
        Alphabetically sorted class name strings.

    Raises
    ------
    FileNotFoundError
        If data_root does not exist or contains no subdirectories.
    """
    if not os.path.isdir(data_root):
        raise FileNotFoundError(
            f"DATA_ROOT not found: '{data_root}'\n"
            "Set the DATA_ROOT environment variable to the PlantVillage "
            "class-folder directory used during training."
        )

    class_names = sorted(
        entry.name
        for entry in os.scandir(data_root)
        if entry.is_dir()
    )

    if not class_names:
        raise FileNotFoundError(
            f"No class subdirectories found in DATA_ROOT: '{data_root}'"
        )

    return class_names


# ─── Model factory ───────────────────────────────────────────────────────────

def _load_class_names_from_json(path: str) -> List[str]:
    """
    Load class names from a JSON file produced by scripts/export_class_names.py.

    Parameters
    ----------
    path : str
        Path to the JSON file (absolute or relative to project root).

    Returns
    -------
    class_names : List[str]

    Raises
    ------
    FileNotFoundError
        If the JSON file does not exist at the resolved path.
    ValueError
        If the file does not contain a non-empty JSON array of strings.
    """
    if not os.path.isabs(path):
        path = os.path.join(_PROJECT_ROOT, path)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"CLASS_NAMES_PATH not found: '{path}'\n"
            "Run: python scripts/export_class_names.py --data_root <DATA_ROOT> "
            "--output models/class_names_38.json"
        )

    with open(path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list) or not class_names:
        raise ValueError(
            f"CLASS_NAMES_PATH '{path}' must contain a non-empty JSON array."
        )

    return class_names


def build_model_for_inference() -> Tuple[nn.Module, List[str], torch.device]:
    """
    Build and return the inference-ready model, class names, and device.

    Steps:
      1. Auto-detect device.
      2. Load class names — from CLASS_NAMES_PATH (JSON file) if set and exists,
         otherwise fall back to scanning DATA_ROOT (requires dataset on disk).
      3. Instantiate the architecture with the correct num_classes.
         finetune_mode="full_finetune" is used here so ALL parameters are
         loaded from the checkpoint (no layers are frozen for inference).
         pretrained=False skips the redundant ImageNet weight download —
         the checkpoint already contains the final fine-tuned weights.
      4. Load the checkpoint via src/train.load_checkpoint().
      5. Set model.eval() and move to device.

    Why pretrained=False during inference?
    ---------------------------------------
    The model builders (build_resnet18, build_efficientnet_b0) load
    ImageNet weights when pretrained=True.  Those weights are immediately
    overwritten by load_checkpoint(), so downloading them is pure waste.
    Passing pretrained=False skips the download and keeps startup fast.

    Why finetune_mode="full_finetune"?
    ------------------------------------
    finetune_mode controls requires_grad, not which weights are loaded.
    Using "feature_extract" would freeze the backbone parameters, which
    has no effect on inference (frozen params still participate in the
    forward pass) — but using "full_finetune" is clearer: it signals that
    we want ALL layers to be part of the computation graph if needed
    (e.g., for future Grad-CAM calls through the API).

    Returns
    -------
    model       : nn.Module     — eval-mode model on ``device``
    class_names : List[str]     — alphabetically sorted class labels
    device      : torch.device  — device the model lives on
    """
    device = _get_device()
    print(f"[model_loader] Device: {device}")

    # ── Load class names ──────────────────────────────────────────────────────
    # Preferred: CLASS_NAMES_PATH points to the small JSON file produced by
    # scripts/export_class_names.py (defaults to models/class_names_38.json).
    # Fallback: scan DATA_ROOT live if neither default nor custom JSON exists.
    resolved_json_path = CLASS_NAMES_PATH
    if resolved_json_path and not os.path.isabs(resolved_json_path):
        resolved_json_path = os.path.join(_PROJECT_ROOT, resolved_json_path)

    if resolved_json_path and os.path.isfile(resolved_json_path):
        class_names = _load_class_names_from_json(resolved_json_path)
        num_classes = len(class_names)
        print(
            f"[model_loader] CLASS_NAMES_PATH: '{CLASS_NAMES_PATH}' | "
            f"{num_classes} classes"
        )
    else:
        print(
            f"[model_loader] WARNING: Class names JSON not found at '{CLASS_NAMES_PATH}'. "
            "Falling back to DATA_ROOT directory scan. "
            "This requires the full training dataset to be present — "
            "not suitable for production containers. "
            "Run scripts/export_class_names.py to generate a portable JSON file."
        )
        class_names = _get_class_names(DATA_ROOT)
        num_classes = len(class_names)
        print(
            f"[model_loader] DATA_ROOT: '{DATA_ROOT}' | "
            f"{num_classes} classes"
        )

    # ── Instantiate architecture ──────────────────────────────────────────────
    arch = MODEL_ARCHITECTURE.lower().strip()
    if arch == "resnet18":
        model = build_resnet18(
            num_classes=num_classes,
            finetune_mode="full_finetune",
            pretrained=False,           # weights come from checkpoint, not ImageNet
        )
    elif arch == "efficientnet_b0":
        model = build_efficientnet_b0(
            num_classes=num_classes,
            finetune_mode="full_finetune",
            pretrained=False,
        )
    else:
        raise ValueError(
            f"Unknown MODEL_ARCHITECTURE: '{MODEL_ARCHITECTURE}'. "
            "Supported values: 'resnet18', 'efficientnet_b0'."
        )

    # ── Resolve checkpoint path (support relative paths) ─────────────────────
    ckpt_path = MODEL_CHECKPOINT_PATH
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(_PROJECT_ROOT, ckpt_path)

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: '{ckpt_path}'\n"
            "Set MODEL_CHECKPOINT_PATH to the .pth file path."
        )

    # ── Load weights ──────────────────────────────────────────────────────────
    model, epoch, val_acc = load_checkpoint(model, ckpt_path, device=device)
    print(
        f"[model_loader] Loaded checkpoint '{ckpt_path}' | "
        f"epoch={epoch} | val_acc={val_acc*100:.2f}%"
    )

    # ── Eval mode + move to device ────────────────────────────────────────────
    model.eval()
    model = model.to(device)
    print(
        f"[model_loader] Model ready: arch={arch} | "
        f"classes={num_classes} | device={device}"
    )

    return model, class_names, device
