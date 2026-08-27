"""
utils.py — Shared Utilities for VisionServe
============================================

Provides:
- set_seed()               : global reproducibility helper
- inspect_dataset()        : class distribution analysis + imbalance detection
- check_class_imbalance()  : focused imbalance check returning (counts, ratio) (Day 3)
- plot_class_distribution(): bar chart of class distribution
- show_sample_images()     : grid display of random samples per class
- plot_training_curves()   : loss + accuracy vs epoch curves (Day 2)
- verify_dataloader()      : shape/dtype sanity check on a DataLoader
- plot_confusion_matrix()  : confusion matrix heatmap from test predictions (Day 4)
"""

import random
import os
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, Subset
from torchvision import datasets


# ─── Reproducibility ─────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for Python, NumPy, and PyTorch (CPU + CUDA) to ensure
    that experiments are reproducible across runs.

    Why this matters:
    - Python's ``random`` module is used by some transforms (e.g., random
      crop, random flip).
    - NumPy seeds affect sklearn's train_test_split ordering.
    - PyTorch seeds affect weight initialisation and dropout masks.
    - CUDA seeds are set separately because GPU ops can have their own RNG.

    Note: Full determinism on GPU also requires setting
    ``torch.backends.cudnn.deterministic = True``, which can slow training.
    We leave that opt-in for the user.

    Parameters
    ----------
    seed : int
        Random seed value (default 42 — used consistently across the project).
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)   # For multi-GPU setups
    print(f"[seed] Global seed set to {seed}")


# ─── Dataset inspection ──────────────────────────────────────────────────────

def inspect_dataset(
    root: str,
    imbalance_threshold: float = 3.0,
) -> Dict[str, int]:
    """
    Count images per class and flag potential class imbalance.

    Parameters
    ----------
    root : str
        Dataset root directory (the folder containing class subfolders).
    imbalance_threshold : float
        If the ratio max_count / min_count exceeds this value, a warning is
        printed. Default is 3.0 — a commonly used rule of thumb in practice.

    Returns
    -------
    class_counts : Dict[str, int]
        {class_name: image_count} sorted by count (descending).
    """
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset root not found: {root}")

    # Use ImageFolder to discover classes and their samples
    dataset = datasets.ImageFolder(root=root)
    labels  = [label for _, label in dataset.samples]
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    # Count per class
    counter = Counter(labels)
    class_counts = {
        idx_to_class[idx]: count
        for idx, count in sorted(counter.items(), key=lambda x: -x[1])
    }

    # Summary statistics
    total   = sum(class_counts.values())
    n_cls   = len(class_counts)
    counts  = list(class_counts.values())
    max_cnt = max(counts)
    min_cnt = min(counts)
    ratio   = max_cnt / max(min_cnt, 1)

    print(f"\n{'='*55}")
    print(f"  Dataset Summary")
    print(f"{'='*55}")
    print(f"  Root         : {root}")
    print(f"  Total images : {total:,}")
    print(f"  Classes      : {n_cls}")
    print(f"  Max count    : {max_cnt:,}   ({100*max_cnt/total:.1f}%)")
    print(f"  Min count    : {min_cnt:,}   ({100*min_cnt/total:.1f}%)")
    print(f"  Max/Min ratio: {ratio:.2f}x")
    print(f"{'='*55}")

    # Per-class breakdown
    print(f"\n{'Rank':<5} {'Class':<45} {'Count':>7} {'%':>6}")
    print("-" * 65)
    for rank, (cls_name, cnt) in enumerate(class_counts.items(), start=1):
        print(f"{rank:<5} {cls_name:<45} {cnt:>7,} {100*cnt/total:>5.1f}%")

    # Imbalance warning
    if ratio > imbalance_threshold:
        print(
            f"\n[WARNING] Imbalance ratio {ratio:.1f}x exceeds threshold "
            f"{imbalance_threshold}x.\n"
            f"  Consider: WeightedRandomSampler or "
            f"class-weighted CrossEntropyLoss in training."
        )
    else:
        print(
            f"\n[OK] Imbalance ratio {ratio:.1f}x is within acceptable range "
            f"(threshold: {imbalance_threshold}x)."
        )

    return class_counts


# ─── Class-imbalance focused check ────────────────────────────────────────────────────

def check_class_imbalance(
    root: str,
    imbalance_threshold: float = 3.0,
) -> Tuple[Dict[str, int], float]:
    """
    Count images per class folder and assess class imbalance.

    Purpose
    -------
    A focused function for Day 3's imbalance decision gate:
    call it once before training EfficientNet-B0 to decide whether
    to add WeightedRandomSampler or class-weighted CrossEntropyLoss.

    Unlike inspect_dataset() (which is a broad dataset explorer),
    this function is designed to be called programmatically:
        counts, ratio = check_class_imbalance(root)
        if ratio > 3.0:
            # build WeightedRandomSampler ...

    Parameters
    ----------
    root : str
        Dataset root directory (folder containing one subfolder per class).
    imbalance_threshold : float
        If max_count / min_count exceeds this value, a recommendation to
        use WeightedRandomSampler is printed.  Default 3.0 is a widely-used
        rule of thumb; a 3x ratio means the rarest class appears 3x less
        often, which is enough to bias a model trained with uniform sampling.

    Returns
    -------
    class_counts : Dict[str, int]
        {class_name: image_count} sorted descending by count.
    ratio : float
        max_count / min_count across all classes.

    Why WeightedRandomSampler over class-weighted loss?
    ---------------------------------------------------
    Both approaches address imbalance, but they differ in mechanism:
    - WeightedRandomSampler re-balances at the *data level*: it oversamples
      rare classes so each mini-batch has a roughly uniform class distribution.
      The loss function stays standard CrossEntropyLoss.
    - Class-weighted CrossEntropyLoss re-balances at the *loss level*: rare
      classes get higher loss weights so the gradient signal is proportionally
      larger.  The data distribution in each batch is unchanged.

    For PlantVillage specifically:
    - The dataset has mild imbalance (ratio ~1.4x) — well below the 3x
      threshold, so neither technique is typically needed.
    - If you use a custom subset with higher imbalance, WeightedRandomSampler
      is generally preferred because it prevents the model from ever seeing
      a batch dominated by the majority class.
    """
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset root not found: {root}")

    # ── Count images per class using ImageFolder discovery ────────────────────
    full_ds      = datasets.ImageFolder(root=root)
    idx_to_class = {v: k for k, v in full_ds.class_to_idx.items()}
    counter      = Counter(label for _, label in full_ds.samples)

    class_counts: Dict[str, int] = {
        idx_to_class[idx]: count
        for idx, count in sorted(counter.items(), key=lambda x: -x[1])
    }

    counts  = list(class_counts.values())
    total   = sum(counts)
    n_cls   = len(counts)
    max_cnt = max(counts)
    min_cnt = min(counts)
    ratio   = max_cnt / max(min_cnt, 1)

    # ── Print sorted table ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Class Imbalance Check")
    print(f"{'='*60}")
    print(f"  Root           : {root}")
    print(f"  Total images   : {total:,}")
    print(f"  Classes        : {n_cls}")
    print(f"  Max count      : {max_cnt:,}  ({100*max_cnt/total:.1f}%)")
    print(f"  Min count      : {min_cnt:,}  ({100*min_cnt/total:.1f}%)")
    print(f"  Max/Min ratio  : {ratio:.2f}x  (threshold: {imbalance_threshold}x)")
    print(f"{'='*60}")
    print(f"\n{'Rank':<5} {'Class':<45} {'Count':>7} {'%':>6}")
    print("-" * 65)
    for rank, (cls_name, cnt) in enumerate(class_counts.items(), start=1):
        print(f"{rank:<5} {cls_name:<45} {cnt:>7,} {100*cnt/total:>5.1f}%")

    # ── Imbalance verdict ───────────────────────────────────────────────────
    print()
    if ratio > imbalance_threshold:
        print(
            f"[WARNING] Imbalance ratio {ratio:.2f}x exceeds threshold {imbalance_threshold}x."
        )
        print("  Recommendation: use WeightedRandomSampler in the training DataLoader.")
        print("  Example:")
        print("    from torch.utils.data import WeightedRandomSampler")
        print("    counts_list = [class_counts[c] for c in dataset.classes]")
        print("    weights     = 1.0 / torch.tensor(counts_list, dtype=torch.float)")
        print("    sample_wts  = weights[[label for _, label in dataset.samples]]")
        print("    sampler     = WeightedRandomSampler(sample_wts, len(sample_wts))")
        print("    # Pass sampler= to DataLoader, remove shuffle=True")
    else:
        print(
            f"[OK] Imbalance ratio {ratio:.2f}x is within acceptable range "
            f"(threshold: {imbalance_threshold}x)."
        )
        print("  Standard uniform DataLoader sampling is fine. No action needed.")

    return class_counts, ratio


# ─── Visualisation helpers ───────────────────────────────────────────────────

def plot_class_distribution(
    class_counts: Dict[str, int],
    title: str = "PlantVillage — Class Distribution",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6),
) -> None:
    """
    Render a horizontal bar chart of class image counts.

    Parameters
    ----------
    class_counts : Dict[str, int]
        Output from ``inspect_dataset``.
    title : str
        Chart title.
    save_path : str, optional
        If given, save the figure to this path instead of (or in addition to)
        displaying it.
    figsize : Tuple[int, int]
        Matplotlib figure size.
    """
    classes = list(class_counts.keys())
    counts  = list(class_counts.values())
    total   = sum(counts)

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.barh(
        range(len(classes)),
        counts,
        color=plt.cm.viridis(np.linspace(0.15, 0.85, len(classes))),
        edgecolor="white",
        height=0.7,
    )

    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=8)
    ax.invert_yaxis()  # Highest count at top
    ax.set_xlabel("Image count", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    # Annotate bars with count and percentage
    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_width() + total * 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({100*cnt/total:.1f}%)",
            va="center",
            fontsize=7,
        )

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[plot] Saved class distribution chart → {save_path}")

    plt.show()


def show_sample_images(
    root: str,
    n_classes: int = 6,
    n_images_per_class: int = 3,
    seed: int = 42,
    figsize: Tuple[int, int] = (12, 8),
) -> None:
    """
    Display a grid of sample images — one row per class.

    Parameters
    ----------
    root : str
        Dataset root.
    n_classes : int
        Number of classes to visualise (default 6).
    n_images_per_class : int
        Number of samples to show per class (default 3).
    seed : int
        RNG seed for reproducible sampling.
    figsize : Tuple[int, int]
        Figure size.
    """
    random.seed(seed)
    dataset = datasets.ImageFolder(root=root)
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    # Group sample indices by class
    class_indices: Dict[int, List[int]] = {}
    for idx, (_, label) in enumerate(dataset.samples):
        class_indices.setdefault(label, []).append(idx)

    # Pick n_classes (first n alphabetically, which ImageFolder uses)
    selected_classes = sorted(class_indices.keys())[:n_classes]

    fig, axes = plt.subplots(
        n_classes, n_images_per_class, figsize=figsize
    )
    if n_classes == 1:
        axes = [axes]

    for row, class_idx in enumerate(selected_classes):
        sample_idxs = random.sample(
            class_indices[class_idx],
            min(n_images_per_class, len(class_indices[class_idx])),
        )
        for col, sample_idx in enumerate(sample_idxs):
            img_path, _ = dataset.samples[sample_idx]
            img = plt.imread(img_path)
            ax = axes[row][col]
            ax.imshow(img)
            ax.axis("off")
            if col == 0:
                class_name = idx_to_class[class_idx]
                # Truncate long class names for readability
                display_name = class_name if len(class_name) <= 30 else class_name[:28] + "…"
                ax.set_ylabel(display_name, fontsize=7, rotation=0, labelpad=120, va="center")

    fig.suptitle("Sample Images per Class", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ─── DataLoader shape verifier ───────────────────────────────────────────────

def verify_dataloader(
    loader,
    split_name: str = "train",
    n_batches: int = 1,
) -> None:
    """
    Pull n_batches from a DataLoader and print tensor shapes + label range.

    Useful for confirming the end-to-end pipeline is producing the expected
    tensor dimensions before starting a training run.

    Parameters
    ----------
    loader : DataLoader
        Any of the three loaders returned by ``build_dataloaders``.
    split_name : str
        Label for print output (e.g. "train", "val", "test").
    n_batches : int
        Number of batches to pull and inspect.
    """
    print(f"\n[verify] Checking '{split_name}' DataLoader …")
    for i, (images, labels) in enumerate(loader):
        if i >= n_batches:
            break
        print(
            f"  Batch {i+1}/{n_batches}: "
            f"images shape = {tuple(images.shape)}, "
            f"labels shape = {tuple(labels.shape)}, "
            f"dtype = {images.dtype}, "
            f"label range = [{labels.min().item()}, {labels.max().item()}]"
        )
        # Check normalisation roughly: pixel values should be roughly in [-3, 3]
        pixel_min = images.min().item()
        pixel_max = images.max().item()
        print(
            f"  Pixel value range after normalisation: "
            f"[{pixel_min:.3f}, {pixel_max:.3f}]  "
            f"(expected roughly [-3, 3])"
        )
    print(f"[verify] '{split_name}' DataLoader OK.\n")


# ─── Training curve plotter ───────────────────────────────────────────────────

def plot_training_curves(
    history: dict,
    save_path: str = "reports/training_curves.png",
    title: str = "Training Curves",
    figsize: Tuple[int, int] = (13, 5),
    show: bool = False,
) -> None:
    """
    Plot and save training loss + accuracy curves from a history dict.

    Parameters
    ----------
    history : dict
        Must contain keys: 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
        Each value is a list of floats, one entry per epoch.
        This is the dict returned directly by ``run_training()``.
    save_path : str
        Where to write the PNG (default 'reports/training_curves.png').
        Parent directory is created if it does not exist.
    title : str
        Overall figure title.
    figsize : Tuple[int, int]
        Matplotlib figure size in inches.
    show : bool
        Whether to call plt.show() after saving.  Set True for notebooks,
        False for headless training runs.

    Why two panels?
    ---------------
    Loss and accuracy tell complementary stories:
    - Loss is differentiable and what the optimizer actually minimises;
      its shape reveals learning rate issues (spikes) or saturation (flat).
    - Accuracy is what we care about for deployment and is easier to
      communicate to non-ML stakeholders.
    Showing both lets you spot cases where loss keeps dropping but accuracy
    plateaus — a sign the model is calibrating logit magnitudes rather than
    learning new discriminative features.

    The train/val gap on both panels is the primary overfitting diagnostic:
    - Gap widens early -> high variance, need more regularisation.
    - Both curves flat and high -> underfitting, need more capacity or LR.
    - Curves track each other closely -> well-regularised, healthy training.
    """
    matplotlib.use("Agg")  # Non-interactive backend; safe for scripts/servers

    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    # ── Left panel: Loss ──────────────────────────────────────────────────────
    ax_loss.plot(epochs, history["train_loss"], "o-", color="#2196F3",
                 linewidth=2, markersize=4, label="Train loss")
    ax_loss.plot(epochs, history["val_loss"],   "s--", color="#FF5722",
                 linewidth=2, markersize=4, label="Val loss")
    ax_loss.set_xlabel("Epoch", fontsize=11)
    ax_loss.set_ylabel("Cross-Entropy Loss", fontsize=11)
    ax_loss.set_title("Loss", fontsize=12, fontweight="semibold")
    ax_loss.legend(fontsize=10)
    ax_loss.grid(True, alpha=0.3)
    ax_loss.set_xlim(left=1)

    # Annotate best val loss
    best_val_loss_ep = int(np.argmin(history["val_loss"])) + 1
    best_val_loss    = min(history["val_loss"])
    ax_loss.axvline(x=best_val_loss_ep, color="#FF5722", linestyle=":", alpha=0.5)
    ax_loss.annotate(
        f"best\n{best_val_loss:.4f}",
        xy=(best_val_loss_ep, best_val_loss),
        xytext=(best_val_loss_ep + 0.5, best_val_loss + 0.05),
        fontsize=8, color="#FF5722",
    )

    # ── Right panel: Accuracy ─────────────────────────────────────────────────
    train_acc_pct = [a * 100 for a in history["train_acc"]]
    val_acc_pct   = [a * 100 for a in history["val_acc"]]

    ax_acc.plot(epochs, train_acc_pct, "o-", color="#2196F3",
                linewidth=2, markersize=4, label="Train acc")
    ax_acc.plot(epochs, val_acc_pct,   "s--", color="#FF5722",
                linewidth=2, markersize=4, label="Val acc")
    ax_acc.set_xlabel("Epoch", fontsize=11)
    ax_acc.set_ylabel("Accuracy (%)", fontsize=11)
    ax_acc.set_title("Accuracy", fontsize=12, fontweight="semibold")
    ax_acc.legend(fontsize=10)
    ax_acc.grid(True, alpha=0.3)
    ax_acc.set_xlim(left=1)
    ax_acc.set_ylim(0, 105)

    # Annotate best val accuracy
    best_val_acc_ep = int(np.argmax(history["val_acc"])) + 1
    best_val_acc    = max(val_acc_pct)
    ax_acc.axvline(x=best_val_acc_ep, color="#FF5722", linestyle=":", alpha=0.5)
    ax_acc.annotate(
        f"best\n{best_val_acc:.1f}%",
        xy=(best_val_acc_ep, best_val_acc),
        xytext=(best_val_acc_ep + 0.4, best_val_acc - 8),
        fontsize=8, color="#FF5722",
    )

    plt.tight_layout()

    # Save
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Training curves saved -> {save_path}")

    if show:
        plt.show()
    plt.close(fig)


# ─── Confusion matrix plotter (Day 4) ────────────────────────────────────────

def plot_confusion_matrix(
    all_labels: List[int],
    all_preds: List[int],
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """
    Build and save a confusion matrix heatmap from raw prediction lists.

    Accepts ``all_labels`` and ``all_preds`` directly from the dict returned
    by ``evaluate_test_set()`` — no re-running inference required.

    Design choices
    --------------
    - **Matplotlib Agg backend**: set before any figure creation so this
      function is safe to call from headless training scripts, Colab cells,
      and FastAPI workers alike — no display connection required.
    - **Figure scaling**: figure size scales with the number of classes so
      that class labels remain readable at both 15-class (small dataset)
      and 38-class (full PlantVillage) scale.
    - **90-degree x-axis labels**: long PlantVillage class names (e.g.
      ``Tomato_Spider_mites_Two_spotted_spider_mite``) would overlap
      horizontally; rotating 90° keeps them legible.
    - **150 DPI**: high enough for reports and README embedding without
      producing excessively large files.
    - Uses ``sklearn.metrics.ConfusionMatrixDisplay`` which handles the
      normalisation, colour mapping, and annotation internally — no manual
      ``imshow`` wiring needed.

    Parameters
    ----------
    all_labels : List[int]
        Ground-truth class indices (``test_results['all_labels']``).
    all_preds : List[int]
        Predicted class indices (``test_results['all_preds']``).
    class_names : List[str]
        Human-readable label strings in index order (``ImageFolder.classes``).
    save_path : str
        Output file path (PNG).  Parent directory is created if absent.
    title : str
        Figure title shown above the matrix.
    """
    matplotlib.use("Agg")  # Non-interactive backend; safe for headless runs

    try:
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for plot_confusion_matrix(). "
            "Install with: pip install scikit-learn"
        ) from exc

    num_classes = len(class_names)

    # Figure size scales with class count: gives ~0.6 in per class,
    # floored at 10 in so small datasets still look clean.
    fig_dim = max(10, num_classes * 0.6)

    cm  = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(fig_dim, fig_dim))
    disp.plot(
        ax=ax,
        xticks_rotation=90,      # Rotate x-axis labels for long class names
        colorbar=True,
        cmap="Blues",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[plot] Confusion matrix saved → {save_path}")
    plt.close(fig)
