"""
explore_dataset.py
==================
Day 1 — End-to-end dataset exploration script for VisionServe.

Run this script AFTER placing the PlantVillage dataset under data/:

    data/
    └── PlantVillage/
        ├── Apple___Apple_scab/
        ├── Apple___Black_rot/
        └── ...

Usage:
    python notebooks/explore_dataset.py --data_root data/PlantVillage

What this script does:
1.  Sets a global random seed for reproducibility.
2.  Inspects the raw dataset — class count, image count per class,
    imbalance ratio — and plots the distribution.
3.  Displays a sample image grid from the first few classes.
4.  Builds train / val / test splits and DataLoaders.
5.  Pulls one batch from each DataLoader and verifies tensor shapes,
    dtype, and normalised pixel range.
6.  Instantiates the ResNet-18 model and prints the parameter summary.
"""

import argparse
import sys
import os

# Allow imports from src/ when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.utils import (
    set_seed,
    inspect_dataset,
    plot_class_distribution,
    show_sample_images,
    verify_dataloader,
)
from src.dataset import build_splits, build_dataloaders
from src.model import build_resnet18, print_model_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionServe Day 1 — Dataset exploration & pipeline smoke-test."
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="dataset/PlantVillage",
        help="Path to the PlantVillage dataset root (default: dataset/PlantVillage)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for DataLoader smoke-test (default: 32)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers — use 0 on Windows to avoid multiprocessing issues (default: 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global random seed (default: 42)",
    )
    parser.add_argument(
        "--n_sample_classes",
        type=int,
        default=6,
        help="Number of classes to show in the sample image grid (default: 6)",
    )
    parser.add_argument(
        "--skip_plots",
        action="store_true",
        help="Skip matplotlib visualisation (useful in headless environments)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ─── 1. Reproducibility ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 1 — Set global random seed")
    print("="*60)
    set_seed(args.seed)

    # ─── 2. Dataset inspection ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 2 — Inspect raw dataset")
    print("="*60)
    try:
        class_counts = inspect_dataset(args.data_root)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        print(
            "\nTo run this script you need the PlantVillage dataset.\n"
            "Download it from Kaggle:\n"
            "  https://www.kaggle.com/datasets/emmarex/plantdisease\n"
            "Then extract it to: data/PlantVillage/\n"
        )
        sys.exit(1)

    # ─── 3. Class distribution plot ──────────────────────────────────────────
    if not args.skip_plots:
        print("\n" + "="*60)
        print("  STEP 3 — Plot class distribution")
        print("="*60)
        plot_class_distribution(
            class_counts,
            save_path="reports/class_distribution.png",
        )
    else:
        print("\n[skip] Plots disabled via --skip_plots.")

    # ─── 4. Sample image grid ────────────────────────────────────────────────
    if not args.skip_plots:
        print("\n" + "="*60)
        print("  STEP 4 — Display sample images per class")
        print("="*60)
        show_sample_images(
            root=args.data_root,
            n_classes=args.n_sample_classes,
            n_images_per_class=3,
            seed=args.seed,
        )

    # ─── 5. Build splits & DataLoaders ───────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 5 — Build train / val / test splits")
    print("="*60)
    train_ds, val_ds, test_ds = build_splits(
        root=args.data_root,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
    )

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # ─── 6. Verify DataLoader output shapes ──────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 6 — Verify DataLoader tensor shapes")
    print("="*60)
    verify_dataloader(train_loader, split_name="train", n_batches=1)
    verify_dataloader(val_loader,   split_name="val",   n_batches=1)
    verify_dataloader(test_loader,  split_name="test",  n_batches=1)

    # ─── 7. Model instantiation smoke-test ───────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 7 — Instantiate ResNet-18 model")
    print("="*60)

    # Determine num_classes from dataset (don't hardcode!)
    # We can get it from the ImageFolder inside the Subset's dataset attribute
    inner_dataset = train_ds.dataset  # the underlying ImageFolder
    num_classes = len(inner_dataset.classes)
    print(f"Detected {num_classes} classes in the dataset.")

    model = build_resnet18(num_classes=num_classes, finetune_mode="feature_extract")
    print_model_summary(model, model_name="ResNet-18 (feature_extract)")

    # Quick forward pass with one batch
    print("Running a forward pass with a dummy batch …")
    dummy_batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(dummy_batch)
    print(f"  Input shape  : {tuple(dummy_batch.shape)}")
    print(f"  Output shape : {tuple(out.shape)}")
    assert out.shape[1] == num_classes, (
        f"Output classes {out.shape[1]} != expected {num_classes}"
    )

    # ─── Summary ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  DAY 1 PIPELINE VERIFICATION COMPLETE")
    print("="*60)
    print(f"  Dataset root  : {args.data_root}")
    print(f"  Classes       : {num_classes}")
    print(f"  Train size    : {len(train_ds)}")
    print(f"  Val size      : {len(val_ds)}")
    print(f"  Test size     : {len(test_ds)}")
    print(f"  Batch size    : {args.batch_size}")
    print(f"  Device        : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print("\n  Everything looks good. Ready for Day 2 — training loop!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
