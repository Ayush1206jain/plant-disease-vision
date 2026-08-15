"""
utils.py — Shared Utilities for VisionServe
============================================

Provides:
- set_seed()          : global reproducibility helper
- inspect_dataset()   : class distribution analysis + imbalance detection
- plot_class_dist()   : bar chart of class distribution
- show_sample_images(): grid display of random samples per class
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
