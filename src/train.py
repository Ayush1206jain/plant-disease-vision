"""
train.py – Training & Evaluation Loop for VisionServe
======================================================

Implements a configurable, device-agnostic training loop compatible with
any torchvision-style model (ResNet-18, EfficientNet-B0, etc.).

Key design choices:

- **Two-phase fine-tuning**: warm-up epochs train only the classification
  head; subsequent epochs unfreeze the full backbone at a 10x lower LR.
  Prevents catastrophic forgetting of pretrained ImageNet features.

- **Generic head detection**: Phase 2 detects whether the model uses
  ``.fc`` (ResNet family) or ``.classifier`` (EfficientNet family) so the
  same training loop works for both architectures without modification.

- **Checkpoint on val accuracy**: directly optimises the deployment metric.
  Val loss can decrease while accuracy plateaus (logit magnitude adjustment),
  so accuracy gives a cleaner early-stopping signal.

- **Early stopping**: halts if val accuracy does not improve for `patience`
  consecutive epochs.

- **Device-agnostic**: auto-detects CUDA > MPS > CPU; no hardcoded device.

- **AdamW + CosineAnnealingLR**: correct decoupled weight decay; smooth LR
  decay avoids step-decay cliffs.

- **evaluate_test_set()** (Day 3): full held-out test evaluation with
  accuracy, macro precision/recall/F1, and per-class breakdown via sklearn.

- **get_model_size_mb()** (Day 4): file size of a saved checkpoint.

- **benchmark_inference_latency()** (Day 4): CPU latency benchmark with
  warm-up passes and percentile statistics.

- **save_classification_report_csv()** (Day 4): per-class P/R/F1 CSV
  generated from evaluate_test_set() results via pandas.

Usage (CLI):
    python src/train.py --data_root data/plantvillage --epochs 15 --device cuda
    python src/train.py --data_root data/plantvillage --smoke_test

Usage (import):
    from src.train import (
        run_training, evaluate_test_set,
        get_model_size_mb, benchmark_inference_latency,
        save_classification_report_csv,
    )
    history = run_training(model, train_loader, val_loader, ...)
    results = evaluate_test_set(model, test_loader, device)
"""""

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm


# ─── Core training helpers ───────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run one full pass over the training set.

    Returns
    -------
    avg_loss : float  — mean cross-entropy loss over all batches
    accuracy : float  — fraction of correct predictions in [0, 1]
    """
    model.train()
    running_loss = 0.0
    correct      = 0
    total        = 0

    for images, labels in tqdm(loader, desc="  Train", leave=False, dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds         = logits.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate the model on a validation or test loader.

    Decorated with @torch.no_grad() — no gradient graph is built, saving
    memory and roughly halving forward-pass time during evaluation.

    Returns
    -------
    avg_loss : float
    accuracy : float
    """
    model.eval()
    running_loss = 0.0
    correct      = 0
    total        = 0

    for images, labels in tqdm(loader, desc="  Val  ", leave=False, dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss   = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds         = logits.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ─── Main training orchestrator ──────────────────────────────────────────────

def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int = 15,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
    warmup_epochs: int = 3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    checkpoint_path: str = "models/resnet18_baseline.pth",
    device: Optional[torch.device] = None,
) -> Dict[str, List[float]]:
    """
    Train the model with a two-phase strategy and early stopping.

    Phase 1 — Warm-up (epochs 1 … warmup_epochs):
        Only the classification head is trained (backbone is frozen).
        Uses lr_head with AdamW.  Goal: drive the random head's loss down
        quickly without corrupting the backbone's pretrained weights.

    Phase 2 — Full fine-tuning (epochs warmup_epochs+1 … epochs):
        All layers are unfrozen.  Backbone trains at lr_backbone (10x lower
        than head) to nudge features gently; head continues at lr_head.
        Implemented via separate param groups in the optimizer.

    Parameters
    ----------
    model : nn.Module
        Should be built by build_resnet18(..., finetune_mode='feature_extract')
        before calling this function (Phase 1 needs frozen backbone).
    train_loader, val_loader : DataLoader
        Loaders returned by build_dataloaders().
    epochs : int
        Maximum number of training epochs (default 15).
    lr_head : float
        Learning rate for the classification head (default 1e-3).
    lr_backbone : float
        Learning rate for the backbone during full fine-tune (default 1e-4).
        10x smaller than lr_head to preserve pretrained features.
    warmup_epochs : int
        Number of epochs to train only the head (default 3).
    weight_decay : float
        L2 regularisation via AdamW (default 1e-4).
    patience : int
        Early stopping patience in epochs (default 5).
    checkpoint_path : str
        Where to save the best model weights.
    device : torch.device, optional
        Target device.  Auto-detected if None.

    Returns
    -------
    history : dict
        Keys: 'train_loss', 'train_acc', 'val_loss', 'val_acc'
        Each maps to a list of floats, one per completed epoch.
    """
    # ── Device setup ──────────────────────────────────────────────────────────
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    print(f"\n{'='*62}")
    print(f"  VisionServe — ResNet-18 Baseline Training")
    print(f"{'='*62}")
    print(f"  Device        : {device}")
    print(f"  Epochs        : {epochs}  (warm-up: {warmup_epochs})")
    print(f"  LR (head)     : {lr_head}")
    print(f"  LR (backbone) : {lr_backbone}")
    print(f"  Weight decay  : {weight_decay}")
    print(f"  Patience      : {patience}")
    print(f"  Checkpoint    : {checkpoint_path}")
    print(f"{'='*62}\n")

    model = model.to(device)

    # ── Loss function ─────────────────────────────────────────────────────────
    # Standard cross-entropy for multi-class classification.
    # If class imbalance is detected (Day 3), swap in weighted version here.
    criterion = nn.CrossEntropyLoss()

    # ── Phase-1 optimizer (head only) ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_head,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    # ── Checkpoint directory ──────────────────────────────────────────────────
    ckpt_dir = os.path.dirname(checkpoint_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    # ── Training state ────────────────────────────────────────────────────────
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc":  [],
        "val_loss":   [],
        "val_acc":    [],
    }

    best_val_acc       = 0.0
    epochs_no_improve  = 0
    total_training_sec = 0.0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # ── Phase transition: unfreeze backbone after warm-up ─────────────────
        if epoch == warmup_epochs + 1:
            print(
                f"\n[Phase 2] Unfreezing full backbone — "
                f"fine-tuning all layers from epoch {epoch}\n"
            )
            for param in model.parameters():
                param.requires_grad = True

            # ── Generic head detection (Day 3 fix) ─────────────────────────
            # ResNet family: head is model.fc (single Linear).
            # EfficientNet family: head is model.classifier (Sequential).
            # Hardcoding "fc" caused AttributeError on EfficientNet-B0.
            if hasattr(model, "fc"):
                head_attr   = "fc"
                head_params = list(model.fc.parameters())
            elif hasattr(model, "classifier"):
                head_attr   = "classifier"
                head_params = list(model.classifier.parameters())
            else:
                raise AttributeError(
                    "Cannot locate model head: expected 'fc' (ResNet) or "
                    "'classifier' (EfficientNet). "
                    f"Available top-level attrs: "
                    f"{[n for n, _ in model.named_children()]}"
                )

            # Two param groups: lower LR for backbone, higher for head
            backbone_params = [
                p for name, p in model.named_parameters()
                if not name.startswith(head_attr)
            ]

            print(
                f"  [Phase 2] Head attribute: '{head_attr}' | "
                f"backbone params: {len(backbone_params)} tensors | "
                f"head params: {len(head_params)} tensors"
            )

            optimizer = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": lr_backbone},
                    {"params": head_params,     "lr": lr_head},
                ],
                weight_decay=weight_decay,
            )
            remaining = epochs - warmup_epochs
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining, eta_min=1e-6)

        # ── Train + Evaluate ──────────────────────────────────────────────────
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate_one_epoch(
            model, val_loader, criterion, device
        )
        scheduler.step()

        epoch_sec           = time.time() - epoch_start
        total_training_sec += epoch_sec

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # ── Per-epoch console summary ─────────────────────────────────────────
        phase_tag = "WARM-UP " if epoch <= warmup_epochs else "FINETUNE"
        improved  = "  <-- best" if val_acc > best_val_acc else ""
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] ({phase_tag}) "
            f"| Train Loss: {train_loss:.4f}  Acc: {train_acc*100:.2f}% "
            f"| Val Loss: {val_loss:.4f}  Acc: {val_acc*100:.2f}% "
            f"| {epoch_sec:.1f}s{improved}"
        )

        # ── Checkpoint on val accuracy improvement ────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc      = val_acc
            epochs_no_improve = 0
            _save_checkpoint(model, optimizer, epoch, val_acc, checkpoint_path)
        else:
            epochs_no_improve += 1

        # ── Early stopping ────────────────────────────────────────────────────
        if epochs_no_improve >= patience:
            print(
                f"\n[Early Stopping] No val accuracy improvement for "
                f"{patience} epochs. Stopping at epoch {epoch}."
            )
            break

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  Training Complete")
    print(f"{'='*62}")
    print(f"  Best Val Accuracy : {best_val_acc*100:.2f}%")
    print(f"  Total Wall Time   : {total_training_sec/60:.1f} min")
    print(f"  Checkpoint saved  : {checkpoint_path}")
    print(f"{'='*62}\n")

    return history


# ─── Checkpoint helpers ───────────────────────────────────────────────────────

def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    path: str,
) -> None:
    """Persist model + optimizer state, epoch, and best val_acc."""
    torch.save(
        {
            "epoch":           epoch,
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_acc":         val_acc,
        },
        path,
    )
    print(f"  [Checkpoint] Saved (val_acc={val_acc*100:.2f}%) -> {path}")


def load_checkpoint(
    model: nn.Module,
    path: str,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, int, float]:
    """
    Load a saved checkpoint into `model`.

    Parameters
    ----------
    model  : nn.Module      — must have the same architecture as was saved.
    path   : str            — path to the .pth file.
    device : torch.device   — target device for map_location.

    Returns
    -------
    model, epoch, val_acc
    """
    if device is None:
        device = torch.device("cpu")

    ckpt    = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    epoch   = ckpt.get("epoch",   0)
    val_acc = ckpt.get("val_acc", 0.0)
    print(
        f"[Checkpoint] Loaded '{path}' | "
        f"epoch={epoch} | val_acc={val_acc*100:.2f}%"
    )
    return model, epoch, val_acc


# ─── Test-set evaluation (Day 3) ──────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """
    Run full evaluation on the held-out test set and compute classification
    metrics using sklearn.metrics.

    Why a separate function from evaluate_one_epoch()?
    --------------------------------------------------
    evaluate_one_epoch() is designed for use *inside* the training loop:
    it returns only (loss, accuracy) quickly.  evaluate_test_set() is run
    *once* after training on the final held-out split and computes the full
    suite of metrics needed for the Day 3 comparison report:
      - Overall accuracy
      - Macro precision / recall / F1  (unweighted average over all classes)
      - Per-class precision, recall, F1, support
    Macro averaging treats all classes equally regardless of size — the
    right choice for a multi-class problem where we care about performance
    on every disease category, not just the most common ones.

    Why NOT use val accuracy from training for the final number?
    -----------------------------------------------------------
    The validation set was used during training to drive early stopping and
    checkpoint selection.  Using it for the final reported accuracy would be
    optimistically biased — the checkpoint was explicitly chosen to maximise
    val accuracy.  The held-out test set was *never* seen during training or
    model selection, so it gives an unbiased estimate of production accuracy.

    Parameters
    ----------
    model       : nn.Module   — loaded from the best checkpoint.
    test_loader : DataLoader  — the test split (shuffle=False, no augmentation).
    device      : torch.device
    class_names : List[str], optional
        Human-readable class labels for the per-class report.
        If None, integer indices are used as labels.

    Returns
    -------
    results : dict with keys:
        'accuracy'          : float   — overall top-1 accuracy in [0, 1]
        'macro_precision'   : float
        'macro_recall'      : float
        'macro_f1'          : float
        'per_class_report'  : str    — sklearn classification_report string
        'all_preds'         : List[int]  — all predicted class indices
        'all_labels'        : List[int]  — all ground-truth class indices
    """
    try:
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            classification_report,
        )
    except ImportError as exc:
        raise ImportError(
            "sklearn is required for evaluate_test_set(). "
            "Install it with: pip install scikit-learn"
        ) from exc

    model.eval()
    model = model.to(device)

    all_preds:  List[int] = []
    all_labels: List[int] = []

    for images, labels in tqdm(
        test_loader, desc="  Test ", leave=False, dynamic_ncols=True
    ):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds  = logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.tolist())

    # ── Compute metrics ─────────────────────────────────────────────────────
    accuracy   = accuracy_score(all_labels, all_preds)
    macro_prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_rec  = recall_score(all_labels,   all_preds, average="macro", zero_division=0)
    macro_f1   = f1_score(all_labels,       all_preds, average="macro", zero_division=0)

    target_names = class_names if class_names else None
    report = classification_report(
        all_labels, all_preds,
        target_names=target_names,
        zero_division=0,
    )

    # ── Print summary ────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  Test Set Evaluation")
    print(f"{'='*62}")
    print(f"  Samples           : {len(all_labels):,}")
    print(f"  Accuracy          : {accuracy*100:.2f}%")
    print(f"  Macro Precision   : {macro_prec*100:.2f}%")
    print(f"  Macro Recall      : {macro_rec*100:.2f}%")
    print(f"  Macro F1-score    : {macro_f1*100:.2f}%")
    print(f"{'='*62}")
    print(f"\nPer-class report:\n")
    print(report)

    return {
        "accuracy":         accuracy,
        "macro_precision":  macro_prec,
        "macro_recall":     macro_rec,
        "macro_f1":         macro_f1,
        "per_class_report": report,
        "all_preds":        all_preds,
        "all_labels":       all_labels,
    }


# ─── Day 4: Model size + latency benchmarking ────────────────────────────────

def get_model_size_mb(checkpoint_path: str) -> float:
    """
    Return the file size of a saved checkpoint in megabytes.

    Used in the Day 4 model comparison table to compare ResNet-18 (~44 MB)
    vs EfficientNet-B0 (~20 MB) on-disk footprint.  A smaller checkpoint
    means a smaller Docker image and faster cold-start on the inference
    server.

    Parameters
    ----------
    checkpoint_path : str
        Path to the .pth file saved by ``_save_checkpoint()``.

    Returns
    -------
    size_mb : float
        File size in megabytes (1 MB = 1,048,576 bytes).
    """
    size_bytes = os.path.getsize(checkpoint_path)
    size_mb    = size_bytes / (1024 ** 2)
    print(f"[size] {checkpoint_path}: {size_mb:.1f} MB")
    return size_mb


def benchmark_inference_latency(
    model: nn.Module,
    input_size: Tuple[int, ...] = (1, 3, 224, 224),
    device: str = "cpu",
    num_warmup: int = 10,
    num_runs: int = 100,
) -> Dict[str, float]:
    """
    Benchmark single-image CPU inference latency for a trained model.

    Why measure on CPU?
    -------------------
    The FastAPI inference service runs on CPU in the initial free-tier
    deployment (no GPU inference server).  Benchmarking GPU latency would
    be irrelevant for comparing models on the deployment target.

    Why warm-up passes?
    -------------------
    PyTorch can perform lazy initialisation of CUDA kernels, memory
    allocators, or JIT compilation on the first forward pass.  Warm-up
    passes absorb this one-time cost so that ``num_runs`` timed passes
    measure steady-state latency only.

    Parameters
    ----------
    model : nn.Module
        Loaded and eval()-mode model.  Must already be on ``device``
        (call ``model.to(device)`` before this function).
    input_size : tuple
        Shape of the input tensor including batch dimension.
        Default (1, 3, 224, 224) = one 224×224 RGB image.
    device : str
        Inference device.  Default 'cpu' matches deployment target.
    num_warmup : int
        Number of untimed forward passes to run first (default 10).
    num_runs : int
        Number of timed forward passes (default 100).

    Returns
    -------
    stats : dict with keys:
        'mean_ms'   : float  – mean latency in milliseconds
        'median_ms' : float  – median latency
        'std_ms'    : float  – standard deviation
        'p95_ms'    : float  – 95th-percentile latency
        'num_runs'  : int    – number of timed runs
        'device'    : str    – device used
    """
    import numpy as _np

    _device  = torch.device(device)
    model    = model.to(_device)
    model.eval()
    dummy    = torch.randn(*input_size).to(_device)

    # ── Warm-up (untimed) ────────────────────────────────────────────────────
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy)

    # ── Timed runs ───────────────────────────────────────────────────────────
    latencies_ms: List[float] = []
    with torch.no_grad():
        for _ in range(num_runs):
            t0 = time.perf_counter()
            _  = model(dummy)
            latencies_ms.append((time.perf_counter() - t0) * 1000)

    lat = _np.array(latencies_ms)
    stats = {
        "mean_ms":   float(_np.mean(lat)),
        "median_ms": float(_np.median(lat)),
        "std_ms":    float(_np.std(lat)),
        "p95_ms":    float(_np.percentile(lat, 95)),
        "num_runs":  num_runs,
        "device":    device,
    }

    print(
        f"[latency] {num_runs} runs on {device} | "
        f"mean={stats['mean_ms']:.1f}ms  "
        f"median={stats['median_ms']:.1f}ms  "
        f"p95={stats['p95_ms']:.1f}ms  "
        f"std={stats['std_ms']:.1f}ms"
    )
    return stats


# ─── Day 4: Classification report CSV export ─────────────────────────────────

def save_classification_report_csv(
    test_results: Dict[str, object],
    class_names: List[str],
    save_path: str,
) -> None:
    """
    Export a per-class precision/recall/F1 table to CSV from test results.

    Takes the dict returned by ``evaluate_test_set()`` (which contains
    ``all_preds`` and ``all_labels`` lists) and regenerates the per-class
    metrics using ``sklearn.metrics.classification_report(output_dict=True)``
    so that numeric class indices are mapped back to human-readable class
    names.  The resulting DataFrame is saved as a CSV via pandas.

    Why not parse the text report?
    --------------------------------
    The text ``classification_report`` string requires fragile string parsing
    to extract numeric values.  Using ``output_dict=True`` returns a clean
    dict that maps directly to a DataFrame — no parsing errors, no alignment
    issues with long class names.

    Parameters
    ----------
    test_results : dict
        Dict returned by ``evaluate_test_set()``.  Must contain keys:
        ``'all_preds'`` (List[int]) and ``'all_labels'`` (List[int]).
    class_names : List[str]
        Human-readable class labels in label-index order (i.e.
        ``class_names[i]`` is the name for integer label ``i``).
        Typically obtained via ``ImageFolder.classes``.
    save_path : str
        Destination CSV path.  Parent directory is created if absent.

    Output columns
    --------------
    class_name, precision, recall, f1-score, support
    """
    try:
        import pandas as pd
        from sklearn.metrics import classification_report as _clf_report
    except ImportError as exc:
        raise ImportError(
            "pandas and scikit-learn are required for "
            "save_classification_report_csv(). "
            "Install with: pip install pandas scikit-learn"
        ) from exc

    all_preds:  List[int] = test_results["all_preds"]   # type: ignore[assignment]
    all_labels: List[int] = test_results["all_labels"]  # type: ignore[assignment]

    report_dict = _clf_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # Build per-class rows only (exclude 'accuracy', 'macro avg', 'weighted avg')
    rows = []
    for cls_name in class_names:
        if cls_name in report_dict:
            row = report_dict[cls_name]
            rows.append({
                "class_name": cls_name,
                "precision":  round(row["precision"],  4),
                "recall":     round(row["recall"],     4),
                "f1-score":   round(row["f1-score"],   4),
                "support":    int(row["support"]),
            })

    df = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"[report] Classification report saved → {save_path} ({len(df)} classes)")


# ─── Smoke-test DataLoader builder ───────────────────────────────────────────

def build_smoke_test_loaders(
    root: str,
    n_samples: int = 200,
    batch_size: int = 16,
    seed: int = 42,
):
    """
    Build tiny train/val DataLoaders for a quick smoke test.

    Randomly draws `n_samples` from the full dataset (no stratification —
    speed matters here, not split quality) and splits 80/20.

    The smoke test verifies the full pipeline — data loading, model forward
    pass, loss computation, backward pass, optimizer step, and checkpoint
    saving — in under a minute.  Running this before a multi-hour full run
    catches import errors, shape mismatches, and path issues cheaply.

    Parameters
    ----------
    root      : str  — dataset root directory
    n_samples : int  — total images to use (default 200)
    batch_size: int  — default 16 (CPU-friendly)
    seed      : int  — RNG seed

    Returns
    -------
    train_loader, val_loader, num_classes
    """
    import random
    from torch.utils.data import Subset
    from torchvision import datasets

    # Allow running as __main__ or as module
    _src_dir = os.path.dirname(os.path.abspath(__file__))
    if _src_dir not in sys.path:
        sys.path.insert(0, os.path.dirname(_src_dir))

    from src.dataset import get_train_transforms, get_eval_transforms

    torch.manual_seed(seed)
    random.seed(seed)

    full_ds  = datasets.ImageFolder(root=root)
    all_idx  = list(range(len(full_ds)))
    random.shuffle(all_idx)
    subset   = all_idx[:n_samples]
    split    = int(0.8 * n_samples)
    train_idx, val_idx = subset[:split], subset[split:]

    train_base = datasets.ImageFolder(root=root, transform=get_train_transforms())
    eval_base  = datasets.ImageFolder(root=root, transform=get_eval_transforms())

    train_loader = DataLoader(
        Subset(train_base, train_idx),
        batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        Subset(eval_base, val_idx),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    num_classes = len(full_ds.classes)
    print(
        f"[Smoke] {len(train_idx)} train / {len(val_idx)} val | "
        f"{num_classes} classes | batch_size={batch_size}"
    )
    return train_loader, val_loader, num_classes


# ─── CLI entry point ─────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        description="Train ResNet-18 baseline on PlantVillage",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_root",   type=str,   required=True,
                   help="Path to PlantVillage root (folder with class subfolders)")
    p.add_argument("--epochs",      type=int,   default=15)
    p.add_argument("--warmup",      type=int,   default=3,
                   help="Warm-up epochs (head-only training)")
    p.add_argument("--lr_head",     type=float, default=1e-3)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--patience",    type=int,   default=5)
    p.add_argument("--checkpoint",  type=str,   default="models/resnet18_baseline.pth")
    p.add_argument("--device",      type=str,   default=None,
                   help="'cpu' | 'cuda' | 'mps' | None (auto-detect)")
    p.add_argument("--smoke_test",  action="store_true",
                   help="Run 1-epoch smoke test on tiny subset before full training")
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


if __name__ == "__main__":
    # Allow `python src/train.py` to resolve sibling modules
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)

    from src.dataset import build_splits, build_dataloaders
    from src.model   import build_resnet18, print_model_summary
    from src.utils   import set_seed, plot_training_curves
    from torchvision import datasets as _tvds

    args   = _parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else None

    # ── 1. Optional smoke test ────────────────────────────────────────────────
    if args.smoke_test:
        print("\n" + "="*62)
        print("  SMOKE TEST — 1 epoch, 200-sample subset")
        print("="*62)

        smoke_train, smoke_val, n_cls = build_smoke_test_loaders(
            root=args.data_root, n_samples=200, batch_size=16, seed=args.seed
        )
        smoke_model = build_resnet18(num_classes=n_cls, finetune_mode="feature_extract")
        run_training(
            smoke_model, smoke_train, smoke_val,
            epochs=1, warmup_epochs=1, patience=1,
            checkpoint_path="models/smoke_test.pth",
            device=device,
        )
        print("[Smoke Test PASSED] Pipeline is end-to-end functional.\n")

    # ── 2. Full training run ──────────────────────────────────────────────────
    print("\n" + "="*62)
    print("  FULL TRAINING — ResNet-18 Baseline")
    print("="*62)

    train_ds, val_ds, _ = build_splits(
        root=args.data_root,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
    )
    train_loader, val_loader, _ = build_dataloaders(
        train_ds, val_ds,
        _tvds.ImageFolder(root=args.data_root),   # dummy for test_ds slot
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    num_classes = len(_tvds.ImageFolder(root=args.data_root).classes)
    print(f"[Info] Number of classes: {num_classes}")

    model = build_resnet18(num_classes=num_classes, finetune_mode="feature_extract")
    print_model_summary(model, "ResNet-18 (feature_extract -> full_finetune)")

    history = run_training(
        model, train_loader, val_loader,
        epochs=args.epochs,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        warmup_epochs=args.warmup,
        weight_decay=1e-4,
        patience=args.patience,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    # ── 3. Save training curves ───────────────────────────────────────────────
    os.makedirs("reports", exist_ok=True)
    plot_training_curves(
        history=history,
        save_path="reports/training_curves.png",
        title="ResNet-18 Baseline — Training Curves",
    )
