"""
create_groundtruth.py — Interactive Ground Truth Annotator
-----------------------------------------------------------
Opens each image in your system viewer, then prompts you to enter:
  - objects   : comma-separated list of all relevant objects in the scene
  - hazard     : the single main hazard (or leave blank if none)

Saves incrementally to dataset_test/groundtruth.json so you can quit
and resume — already-annotated images are skipped.

Usage:
    python create_groundtruth.py
    python create_groundtruth.py --dataset dataset_test --gt dataset_test/groundtruth.json
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def open_image(path: str):
    """Open image in the default system viewer (non-blocking)."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", path])
    elif sys.platform.startswith("linux"):
        subprocess.Popen(["xdg-open", path])
    else:
        os.startfile(path)


def load_gt(gt_path: str) -> dict:
    if os.path.exists(gt_path):
        with open(gt_path) as f:
            return json.load(f)
    return {}


def save_gt(gt: dict, gt_path: str):
    with open(gt_path, "w") as f:
        json.dump(gt, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset_test")
    parser.add_argument("--gt", default="dataset_test/groundtruth.json")
    parser.add_argument("--edit", action="store_true",
                        help="Re-annotate already-done images (press Enter to keep existing value).")
    args = parser.parse_args()

    images = sorted(
        p for p in Path(args.dataset).iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        print(f"No images found in {args.dataset}/")
        return

    gt = load_gt(args.gt)
    already_done = set(gt.keys())

    todo = [p for p in images if p.name not in already_done]
    print(f"\n{len(already_done)} already annotated, {len(todo)} remaining.")
    print("Pass --edit to re-annotate already-done images too.\n")

    if not todo and not args.edit:
        print("All images annotated. Run  python evaluate.py  to score.")
        return

    work_list = images if args.edit else todo
    print("Instructions:")
    print("  objects  — comma-separated: all hazard-relevant objects visible (e.g. barrel, spill, smoke)")
    print("  hazard   — the single main hazard label (e.g. chemical spill). Leave blank if no hazard.")
    print("  Press Enter to keep existing value.  Type 'skip' to defer, 'quit' to save and exit.\n")

    for i, img_path in enumerate(work_list, 1):
        open_image(str(img_path))

        existing = gt.get(img_path.name, {})
        existing_objects = ", ".join(existing.get("objects", []))
        existing_hazard  = existing.get("hazard", "")

        print(f"[{i}/{len(work_list)}] {img_path.name}")
        if existing:
            print(f"  current  : objects='{existing_objects}'  hazard='{existing_hazard}'")

        raw_objects = input("  objects  : ").strip()
        if raw_objects.lower() == "quit":
            break
        if raw_objects.lower() == "skip":
            print("  → skipped\n")
            continue
        if raw_objects == "" and existing:
            raw_objects = existing_objects  # keep existing

        raw_hazard = input("  hazard   : ").strip()
        if raw_hazard.lower() == "quit":
            break
        if raw_hazard == "" and existing:
            raw_hazard = existing_hazard  # keep existing

        objects = [o.strip() for o in raw_objects.split(",") if o.strip()]
        hazard  = raw_hazard.strip()

        gt[img_path.name] = {"objects": objects, "hazard": hazard}
        save_gt(gt, args.gt)
        print(f"  → saved ({len(objects)} objects, hazard='{hazard}')\n")

    save_gt(gt, args.gt)
    total = len([v for v in gt.values() if v.get("objects") is not None])
    print(f"\nDone. {total} images annotated → {args.gt}")
    print("Run  python evaluate.py  to score the pipeline.")


if __name__ == "__main__":
    main()
