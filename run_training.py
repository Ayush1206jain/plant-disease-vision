"""
run_training.py — End-to-end ResNet-18 Baseline Training Script
================================================================

HOW TO USE
----------
Step 1 — Smoke test (always run this first!):
    python run_training.py --data_root data/plantvillage --smoke_only

Step 2 — Full training run (GPU recommended, 15 epochs):
    python run_training.py --data_root data/plantvillage

Step 3 — Colab / CPU-only run with fewer epochs:
    python run_training.py --data_root data/plantvillage --epochs 10 --device cpu

ARGUMENTS
---------
--data_root   : path to the PlantVillage folder (required)
--epochs      : max training epochs (default 15)
--warmup      : warm-up epochs in feature_extract mode (default 3)
--lr_head     : learning rate for FC head (default 1e-3)
--lr_backbone : backbone LR during full fine-tune (default 1e-4)
--batch_size  : images per batch (default 32)
--num_workers : DataLoader workers (default 4; use 0 on Windows if issues)
--patience    : early-stopping patience (default 5 epochs)
--device      : 'cpu' | 'cuda' | 'mps' | None (auto-detect, default)
--smoke_only  : run smoke test and exit, do NOT run full training
--seed        : global random seed (default 42)

DESIGN RATIONALE
----------------
Smoke test first, full run second:
  Smoke tests cost < 60 seconds on CPU.  They catch import errors, shape
  mismatches, path issues, and OOM errors before you commit to a multi-hour
  full run.  Skipping this step is a false economy.

Why 15 epochs?
  With a pretrained backbone:
  - Epochs 1-3   (warm-up):   head converges rapidly from random init.
  - Epochs 4-10  (fine-tune): backbone features adapt; val acc climbs.
  - Epochs 11-15 (tail):      diminishing returns; early stopping usually
                              triggers here if the model has converged.
  15 epochs is a sweet spot — enough for ResNet-18 on PlantVillage to reach
  ~90-95% val accuracy without requiring a day of compute.

Why patience=5?
  A patience of 5 epochs tolerates short plateaus (LR scheduler warmup,
  small batch-to-batch variance) without letting clearly stalled runs waste
  GPU hours.  If you want to be more aggressive, set to 3.
"""

import argparse
import os
import sys
import time

import torch

# ─── Make sure src/ is importable whether this script is run from the project
# root (python run_training.py) or from inside src/ (python ../run_training.py)
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from src.dataset import build_splits, build_dataloaders
from src.model   import build_resnet18, print_model_summary
from src.train   import run_training, build_smoke_test_loaders
from src.utils   import set_seed, plot_training_curves
from torchvision import datasets as _tvds


def parse_args():
    p = argparse.ArgumentParser(
        description="VisionServe — ResNet-18 Baseline Training Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_root",   type=str,   required=True)
    p.add_argument("--epochs",      type=int,   default=15)
    p.add_argument("--warmup",      type=int,   default=3)
    p.add_argument("--lr_head",     type=float, default=1e-3)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--patience",    type=int,   default=5)
    p.add_argument("--checkpoint",  type=str,   default="models/resnet18_baseline.pth")
    p.add_argument("--device",      type=str,   default=None)
    p.add_argument("--smoke_only",  action="store_true",
                   help="Run smoke test and exit without full training")
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device) if args.device else None

    # =========================================================================
    # STEP 1 — SMOKE TEST
    # =========================================================================
    # Always run this before a full training job.
    # It validates the full pipeline (data → forward → loss → backward →
    # checkpoint) in < 60 seconds on CPU using only 200 images.
    #
    # What the smoke test confirms:
    #   [x] Dataset root is reachable and ImageFolder parses it correctly
    #   [x] Transforms produce the expected tensor shape (3, 224, 224)
    #   [x] Model forward pass runs without shape errors
    #   [x] Loss.backward() completes (no in-place op errors, no NaN)
    #   [x] Optimizer.step() runs without errors
    #   [x] Checkpoint saving creates the .pth file
    #   [x] Evaluate loop runs in no-grad mode
    # =========================================================================
    print("\n" + "="*64)
    print("  STEP 1: SMOKE TEST (1 epoch, 200 images)")
    print("="*64)
    t0 = time.time()

    smoke_train, smoke_val, n_cls = build_smoke_test_loaders(
        root=args.data_root, n_samples=200, batch_size=16, seed=args.seed
    )
    smoke_model = build_resnet18(num_classes=n_cls, finetune_mode="feature_extract")
    smoke_history = run_training(
        smoke_model,
        smoke_train,
        smoke_val,
        epochs=1,
        warmup_epochs=1,   # 1-epoch smoke: stays in warm-up phase
        patience=1,
        lr_head=args.lr_head,
        checkpoint_path="models/smoke_test.pth",
        device=device,
    )

    smoke_sec = time.time() - t0
    print(
        f"\n[SMOKE TEST PASSED] "
        f"train_loss={smoke_history['train_loss'][0]:.4f} | "
        f"val_acc={smoke_history['val_acc'][0]*100:.2f}% | "
        f"time={smoke_sec:.1f}s\n"
    )

    if args.smoke_only:
        print("[smoke_only=True] Exiting after smoke test. Full run not started.")
        return

    # =========================================================================
    # STEP 2 — FULL BASELINE TRAINING
    # =========================================================================
    # Suggested configuration:
    #   - epochs=15, warmup=3, patience=5
    #   - lr_head=1e-3, lr_backbone=1e-4
    #   - batch_size=32 (GPU) or 16 (CPU)
    #
    # Expected timeline (rough estimates):
    #   - GPU (T4/V100 Colab): ~4-6 min/epoch → ~60-90 min total
    #   - CPU (8-core laptop) : ~25-40 min/epoch → full run not recommended
    #     → use --epochs 3 --batch_size 16 for a CPU validation run
    # =========================================================================
    print("\n" + "="*64)
    print("  STEP 2: FULL BASELINE TRAINING — ResNet-18")
    print(f"  epochs={args.epochs}  warmup={args.warmup}  patience={args.patience}")
    print(f"  lr_head={args.lr_head}  lr_backbone={args.lr_backbone}")
    print("="*64)

    train_ds, val_ds, test_ds = build_splits(
        root=args.data_root,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=args.seed,
    )
    train_loader, val_loader, _test_loader = build_dataloaders(
        train_ds, val_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Infer class count from the underlying ImageFolder
    num_classes = len(_tvds.ImageFolder(root=args.data_root).classes)
    print(f"[Info] Classes detected: {num_classes}")

    model = build_resnet18(num_classes=num_classes, finetune_mode="feature_extract")
    print_model_summary(model, "ResNet-18 (feature_extract -> full_finetune)")

    history = run_training(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        warmup_epochs=args.warmup,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        weight_decay=1e-4,
        patience=args.patience,
        checkpoint_path=args.checkpoint,
        device=device,
    )

    # =========================================================================
    # STEP 3 — SAVE TRAINING CURVES
    # =========================================================================
    os.makedirs("reports", exist_ok=True)
    curves_path = "reports/training_curves.png"
    plot_training_curves(
        history=history,
        save_path=curves_path,
        title="ResNet-18 Baseline — Training Curves (PlantVillage)",
        show=False,
    )
    print(f"\nTraining curves saved -> {curves_path}")
    print("Day 2 complete.  Best model checkpoint at:", args.checkpoint)


if __name__ == "__main__":
    main()
