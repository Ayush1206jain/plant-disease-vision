"""
export_class_names.py — Export ImageFolder Class Names to JSON
==============================================================

Run this script ONCE after training to snapshot the class name list into a
small JSON file that can be bundled with the model checkpoint.  The API will
then load class names from this file instead of requiring the full dataset
directory to be present at inference time.

Why this exists
---------------
api/model_loader.py originally derived class names by scanning DATA_ROOT at
every server startup.  That approach is correct on the training machine, but
impractical in production containers:
  - A Docker image for inference should not contain 650 MB of training images.
  - Mounting a dataset volume just to read folder names is fragile and wasteful.
  - A 38-line JSON file ships trivially alongside the checkpoint.

The output JSON preserves the alphabetically sorted order that
torchvision.datasets.ImageFolder assigns to class_to_idx during training.
This order is the contract between the model's output indices and human-
readable class names: class_names[i] must equal the class whose label was i
during training.

Usage
-----
    python scripts/export_class_names.py \\
        --data_root dataset/archive/PlantVillage/PlantVillage \\
        --output    models/class_names_38.json

    # Verify
    python -c "import json; d=json.load(open('models/class_names_38.json')); print(len(d), d[:3])"
"""

import argparse
import json
import os
import sys


def export_class_names(data_root: str, output_path: str) -> None:
    """
    Scan data_root for class subdirectories, sort them alphabetically (exactly
    as ImageFolder does), and write the result to output_path as a JSON array.

    Parameters
    ----------
    data_root : str
        Path to the ImageFolder-compatible dataset root.  Each immediate
        subdirectory is treated as one class.
    output_path : str
        Destination path for the JSON file (e.g. models/class_names_38.json).
        Parent directories are created if they do not exist.
    """
    if not os.path.isdir(data_root):
        print(f"[ERROR] data_root not found: '{data_root}'", file=sys.stderr)
        sys.exit(1)

    # Replicate ImageFolder's exact sort — alphabetical directory names only.
    class_names = sorted(
        entry.name
        for entry in os.scandir(data_root)
        if entry.is_dir()
    )

    if not class_names:
        print(
            f"[ERROR] No subdirectories found in '{data_root}'. "
            "Expected one folder per class.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2, ensure_ascii=False)

    print(f"[export] {len(class_names)} classes written → {output_path}")
    print(f"[export] First 3: {class_names[:3]}")
    print(f"[export] Last  3: {class_names[-3:]}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export ImageFolder class names to a JSON file for use by the "
            "VisionServe inference API (CLASS_NAMES_PATH env var)."
        )
    )
    parser.add_argument(
        "--data_root",
        required=True,
        help="Path to the ImageFolder-compatible dataset root (one subfolder per class).",
    )
    parser.add_argument(
        "--output",
        default="models/class_names_38.json",
        help="Output JSON file path (default: models/class_names_38.json).",
    )
    args = parser.parse_args()
    export_class_names(args.data_root, args.output)


if __name__ == "__main__":
    main()
