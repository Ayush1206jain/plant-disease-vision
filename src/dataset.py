"""
dataset.py — PlantVillage Dataset, Splits, Transforms & DataLoader
==================================================================

Design decisions:
- Uses torchvision.datasets.ImageFolder as the backbone; PlantVillage is
  already organised as  <root>/<class_name>/<image.jpg>, which is exactly
  the folder convention ImageFolder expects.
- Splits are performed on indices, not by moving files, so the raw dataset
  remains untouched and reproducible with a fixed seed.
- Augmentation is applied ONLY to the training split to prevent data
  leakage into validation / test evaluation.
- 224×224 resize matches the spatial resolution that ResNet/EfficientNet
  were pre-trained on; using a different size would shift the learned
  feature statistics.
- ImageNet normalisation (mean / std) is used because the pretrained
  weights were optimised for those statistics; applying it here keeps
  activations in the same range the backbone expects.
- WeightedRandomSampler (Day 3+) is optionally applied to the training
  loader when class imbalance exceeds the 3x threshold.  val/test loaders
  are always left unweighted so evaluation reflects the true distribution.
"""

import os
from typing import Tuple, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


# ─── Image statistics ───────────────────────────────────────────────────────
# These are the channel-wise mean and std computed over the full ImageNet
# training set (1.28 M images).  Using them is correct here because our
# ResNet backbone was pre-trained on ImageNet; feeding it inputs normalised
# to the same distribution keeps the learned representations valid.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Target spatial resolution expected by ResNet-18 / EfficientNet-B0
INPUT_SIZE = 224


# ─── Transform factories ─────────────────────────────────────────────────────

def get_train_transforms() -> transforms.Compose:
    """
    Augmentation + normalisation pipeline for the **training** split.

    Augmentations chosen:
    - RandomHorizontalFlip: leaves are symmetric, so flipping is label-
      preserving and free diversity.
    - RandomVerticalFlip:   not always domain-appropriate, but PlantVillage
      images were photographed from various angles so it helps.
    - RandomRotation(±15°): small rotations mimic natural leaf variation
      without distorting disease patterns.
    - ColorJitter: simulates different lighting / camera conditions and
      makes the model less sensitive to exact color values.
    - ToTensor + Normalize: convert HWC uint8 → CHW float32 in [0,1], then
      shift/scale to match ImageNet statistics.
    """
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms() -> transforms.Compose:
    """
    Deterministic pipeline for the **validation and test** splits.

    No augmentation — the exact same preprocessing as inference time so
    that validation/test numbers reflect real-world performance.
    """
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ─── Dataset wrapper ─────────────────────────────────────────────────────────

class PlantVillageDataset(Dataset):
    """
    Thin wrapper around torchvision.datasets.ImageFolder.

    PlantVillage on disk:
        <data_root>/
            Apple___Apple_scab/
                image001.jpg
                ...
            Apple___Black_rot/
                ...
            ...

    This class exposes the same interface as any PyTorch Dataset
    (``__len__`` + ``__getitem__``) and adds a ``class_to_idx`` mapping.

    Parameters
    ----------
    root : str
        Path to the dataset root (the folder containing class subfolders).
    transform : transforms.Compose, optional
        Torchvision transform pipeline applied to each image.
    """

    def __init__(
        self,
        root: str,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        if not os.path.isdir(root):
            raise FileNotFoundError(
                f"Dataset root not found: {root}\n"
                "Download PlantVillage from Kaggle and point --data_root here."
            )

        # ImageFolder recursively collects (path, class_idx) pairs from the
        # subfolder structure.  class_to_idx is built automatically from the
        # alphabetically sorted subfolder names.
        self._base = datasets.ImageFolder(root=root, transform=transform)

        self.class_to_idx: dict = self._base.class_to_idx
        self.idx_to_class: dict = {v: k for k, v in self.class_to_idx.items()}
        self.classes: List[str] = self._base.classes
        self.num_classes: int = len(self.classes)

        # List of (image_path, label) pairs
        self.samples: List[Tuple[str, int]] = self._base.samples

    # ------------------------------------------------------------------
    # PyTorch Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        """Return (image_tensor, class_index) for one sample."""
        return self._base[index]


# ─── Weighted sampler factory ────────────────────────────────────────────────

def build_weighted_sampler(
    train_subset: Subset,
    class_counts: dict,
) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that inversely weights each training sample
    by its class frequency, so minority classes are oversampled during
    training (with replacement) to roughly match majority class exposure per
    epoch.

    Each sample's weight = 1 / count_of_its_class.  All samples in the same
    class receive the same weight, so on average every class contributes
    equally to each mini-batch regardless of how many raw images it has.

    Why replacement=True?
    ---------------------
    Minority classes have fewer unique images than majority classes.  To give
    them equal batch representation they must be drawn more times than they
    have distinct images — i.e., with replacement.  Without replacement the
    sampler would exhaust minority-class indices after a handful of draws and
    could not continue filling an epoch's worth of samples.

    Why not class-weighted CrossEntropyLoss instead?
    -------------------------------------------------
    Both approaches correct for imbalance but via different mechanisms:
    - WeightedRandomSampler rebalances at the *data level*: each mini-batch
      has a roughly uniform class distribution, so the model sees rare
      classes as frequently as common ones throughout training.
    - Class-weighted loss rebalances at the *gradient level*: rare classes
      receive a larger loss multiplier, but the model still processes
      imbalanced batches — majority-class images dominate the forward pass
      and BatchNorm running statistics.
    For severe imbalance (>10x ratio), oversampling is generally more
    effective because it shapes what the model *sees*, not just how hard
    it is penalised for mistakes on minority classes.

    Parameters
    ----------
    train_subset : torch.utils.data.Subset
        The training split returned by ``build_splits()``.  Must expose
        ``.dataset`` (the underlying dataset with ``.samples`` and
        ``.class_to_idx``) and ``.indices`` (the indices belonging to this
        split).  Both raw ``ImageFolder`` and ``PlantVillageDataset``
        wrappers (which expose ``._base``) are handled automatically.
    class_counts : dict
        {class_name: image_count} as returned by ``check_class_imbalance()``
        or ``inspect_dataset()`` in utils.py.

    Returns
    -------
    sampler : WeightedRandomSampler
        Drop-in replacement for ``shuffle=True`` in the training DataLoader.
        Pass as ``sampler=sampler`` and omit ``shuffle=True``.
    """
    # ── Resolve .samples and .class_to_idx from the underlying dataset ────────
    # build_splits() wraps a raw ImageFolder in a Subset, so .dataset is the
    # ImageFolder itself.  If the user instead wrapped PlantVillageDataset
    # (which stores the ImageFolder as ._base), we unwrap one level further.
    base_dataset = train_subset.dataset
    if hasattr(base_dataset, "_base"):          # PlantVillageDataset wrapper
        samples      = base_dataset._base.samples
        class_to_idx = base_dataset._base.class_to_idx
    else:                                       # raw ImageFolder
        samples      = base_dataset.samples
        class_to_idx = base_dataset.class_to_idx

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes  = len(class_to_idx)

    # ── Assign each training sample its inverse-frequency weight ──────────────
    # Only samples whose global index is in train_subset.indices are included.
    train_labels   = [samples[i][1] for i in train_subset.indices]
    sample_weights = [
        1.0 / class_counts[idx_to_class[label]]
        for label in train_labels
    ]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,   # Required: minority classes need repeated sampling
    )

    print(
        f"[sampler] WeightedRandomSampler built — "
        f"{len(sample_weights):,} training samples across {num_classes} classes."
    )
    return sampler


# ─── Train / Val / Test splitter ─────────────────────────────────────────────

def build_splits(
    root: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Create stratified train / val / test Subset objects from a dataset root.

    Strategy
    --------
    1. Load the *full* dataset once with ImageFolder (no transform yet) just
       to collect all sample indices and their class labels.
    2. Use sklearn's ``train_test_split`` with ``stratify`` to preserve the
       class distribution in every split — important because PlantVillage is
       not perfectly balanced.
    3. Build three ``Subset`` objects that share the underlying data but
       apply *different* transforms at getitem time.

    Parameters
    ----------
    root : str
        Dataset root (same as ``PlantVillageDataset``).
    val_ratio : float
        Fraction of the full dataset reserved for validation (default 0.15).
    test_ratio : float
        Fraction of the full dataset reserved for testing (default 0.15).
    seed : int
        Random seed for reproducibility (default 42 — used consistently
        throughout the project; set once here so splits are stable across
        runs).

    Returns
    -------
    train_dataset, val_dataset, test_dataset : Tuple[Dataset, Dataset, Dataset]
        Each is a ``torch.utils.data.Subset`` with the correct transform
        already attached to the underlying dataset.
    """
    train_ratio = 1.0 - val_ratio - test_ratio
    assert 0 < train_ratio < 1, "val_ratio + test_ratio must sum to less than 1"

    # --- Step 1: Collect indices and labels for stratification --------------
    # Load with no transform; we only need the labels here.
    full_dataset = datasets.ImageFolder(root=root)
    all_indices = list(range(len(full_dataset)))
    all_labels  = [label for _, label in full_dataset.samples]

    # --- Step 2: First carve out the test set -------------------------------
    # test_ratio expressed as a fraction of the *full* set.
    train_val_indices, test_indices = train_test_split(
        all_indices,
        test_size=test_ratio,
        stratify=[all_labels[i] for i in all_indices],
        random_state=seed,
    )

    # --- Step 3: Split the remaining into train + val -----------------------
    # val_ratio as a fraction of the train+val pool:
    #   e.g. if total=100, test=15, train+val=85 → val = 15/85 ≈ 0.176
    val_ratio_adjusted = val_ratio / (1.0 - test_ratio)
    train_indices, val_indices = train_test_split(
        train_val_indices,
        test_size=val_ratio_adjusted,
        stratify=[all_labels[i] for i in train_val_indices],
        random_state=seed,
    )

    # --- Step 4: Build three datasets with the right transforms -------------
    train_dataset_base = datasets.ImageFolder(
        root=root, transform=get_train_transforms()
    )
    eval_dataset_base = datasets.ImageFolder(
        root=root, transform=get_eval_transforms()
    )

    train_dataset = Subset(train_dataset_base, train_indices)
    val_dataset   = Subset(eval_dataset_base,  val_indices)
    test_dataset  = Subset(eval_dataset_base,  test_indices)

    print(
        f"[Splits] Total: {len(full_dataset)} | "
        f"Train: {len(train_dataset)} | "
        f"Val: {len(val_dataset)} | "
        f"Test: {len(test_dataset)}"
    )

    return train_dataset, val_dataset, test_dataset


# ─── DataLoader factory ──────────────────────────────────────────────────────

def build_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    use_weighted_sampler: bool = False,
    class_counts: Optional[dict] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Wrap Subset datasets in DataLoaders.

    Parameters
    ----------
    train_dataset, val_dataset, test_dataset : Dataset
        Splits returned by ``build_splits``.
    batch_size : int
        Number of samples per batch (default 32).  32–64 is a common sweet
        spot for ResNet fine-tuning on a GPU with ~8 GB VRAM.
    num_workers : int
        Parallel data-loading workers (default 4).  Set to 0 on Windows if
        you hit multiprocessing issues.
    pin_memory : bool
        If True, DataLoader copies tensors to pinned (page-locked) CUDA
        memory before returning them, which speeds up host→GPU transfers.
        Automatically ignored when no GPU is available.
    use_weighted_sampler : bool
        If True, build a WeightedRandomSampler from ``class_counts`` and
        attach it to the training DataLoader so minority classes are
        oversampled.  Default False (uniform sampling).
        NOTE: sampler and shuffle=True are mutually exclusive in PyTorch —
        when use_weighted_sampler=True, shuffle is automatically disabled
        for the train loader.  val/test loaders are never affected.
    class_counts : dict, optional
        {class_name: image_count} from ``check_class_imbalance()`` or
        ``inspect_dataset()``.  Required when use_weighted_sampler=True.

    Returns
    -------
    train_loader, val_loader, test_loader : Tuple[DataLoader, ...]
    """
    # Detect whether CUDA is available; only pin memory when using GPU
    use_pin_memory = pin_memory and torch.cuda.is_available()

    # ── Training DataLoader ───────────────────────────────────────────────────
    if use_weighted_sampler:
        if class_counts is None:
            raise ValueError(
                "class_counts must be provided when use_weighted_sampler=True. "
                "Call check_class_imbalance() or inspect_dataset() first and "
                "pass the returned dict here."
            )
        sampler = build_weighted_sampler(train_dataset, class_counts)
        # sampler and shuffle=True are mutually exclusive in PyTorch;
        # the sampler already handles ordering — do NOT pass shuffle=True.
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,       # WeightedRandomSampler (replaces shuffle)
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            drop_last=True,        # Drop the last incomplete batch for stable BN stats
        )
        print("[dataloaders] Train loader: WeightedRandomSampler active (shuffle disabled).")
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,          # Shuffle training data every epoch
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            drop_last=True,        # Drop the last incomplete batch for stable BN stats
        )
        print("[dataloaders] Train loader: uniform shuffle (no sampler).")

    # ── Val / Test DataLoaders ────────────────────────────────────────────────
    # Always unweighted and unshuffled: we evaluate on the true, natural class
    # distribution so metrics reflect real-world deployment conditions.
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # No shuffle — deterministic evaluation
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    return train_loader, val_loader, test_loader
