"""
evaluate.py — Pipeline Evaluation Against Ground Truth
--------------------------------------------------------
Compares saved pipeline outputs (outputs/*.json) against human-annotated
ground truth (dataset_test/groundtruth.json) and reports:

  Detector metrics (per image + overall):
    - Precision  : of the objects the model detected, how many were correct?
    - Recall     : of the ground-truth objects, how many did the model find?
    - F1 score   : harmonic mean of precision and recall

  Reasoner metrics (per image + overall):
    - Hazard match: did the predicted hazard overlap with the ground-truth hazard?
                    Uses partial string match (case-insensitive) so "chemical spill"
                    matches "spill" or "chemical leak".

  Failure cases:
    - Images with empty ground truth (objects=[]) are treated as failure /
      unannotatable cases and reported separately.

Matching strategy for detector labels:
  A predicted label is counted as a TRUE POSITIVE if any ground-truth object
  string is a substring of the predicted label OR vice-versa (case-insensitive).
  e.g. GT "smoke" matches predicted "grey smoke" or "smoke plume".

Usage:
    python evaluate.py
    python evaluate.py --gt dataset_test/groundtruth.json --results outputs/
"""

import argparse
import json
import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Matching helpers
# ---------------------------------------------------------------------------

def label_match(predicted: str, ground_truth: str) -> bool:
    """
    Soft label match: true if either string is a substring of the other.
    Case-insensitive. Handles multi-word GDINO labels like 'grey smoke'
    matching GT 'smoke'.
    """
    p = predicted.lower().strip()
    g = ground_truth.lower().strip()
    return g in p or p in g


def any_label_match(predicted: str, gt_objects: list[str]) -> bool:
    """Return True if predicted label matches any ground-truth object."""
    return any(label_match(predicted, g) for g in gt_objects)


def hazard_match(predicted: str, gt_hazard: str) -> bool:
    """Soft hazard match — same substring logic as label_match."""
    if not predicted or not gt_hazard:
        return False
    return label_match(predicted, gt_hazard)


# ---------------------------------------------------------------------------
# Per-image evaluation
# ---------------------------------------------------------------------------

def evaluate_image(result: dict, gt: dict) -> dict:
    """
    Compute detection and hazard metrics for one image.

    Returns a dict with:
      tp, fp, fn         — detection counts
      precision, recall, f1
      hazard_match       — bool
      predicted_labels   — list of predicted label strings
      gt_objects         — list of ground-truth object strings
    """
    gt_objects    = gt.get("objects", [])
    gt_hazard     = gt.get("hazard", "")
    # Current output format: hazards_detected + objects_present are flat string lists
    pred_labels   = (
        result.get("hazards_detected", []) + result.get("objects_present", [])
    )
    pred_hazard   = result.get("possible_hazard", "")

    # --- Detection metrics ---
    tp = sum(1 for p in pred_labels if any_label_match(p, gt_objects))
    fp = len(pred_labels) - tp
    fn = sum(1 for g in gt_objects if not any(label_match(p, g) for p in pred_labels))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 3),
        "recall":    round(recall, 3),
        "f1":        round(f1, 3),
        "hazard_match":    hazard_match(pred_hazard, gt_hazard),
        "predicted_labels": pred_labels,
        "gt_objects":       gt_objects,
        "predicted_hazard": pred_hazard,
        "gt_hazard":        gt_hazard,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate hazard pipeline outputs against ground truth."
    )
    parser.add_argument("--gt",      type=str, default="dataset_test/groundtruth.json",
                        help="Path to ground truth JSON file.")
    parser.add_argument("--results", type=str, default="outputs",
                        help="Directory containing pipeline JSON outputs.")
    args = parser.parse_args()

    # Load ground truth
    with open(args.gt) as f:
        ground_truth = json.load(f)

    # Separate annotated images from failure / unannotatable ones
    annotated = {k: v for k, v in ground_truth.items() if v.get("objects")}
    failures  = {k: v for k, v in ground_truth.items() if not v.get("objects")}

    print(f"\nGround truth loaded: {len(annotated)} annotated, "
          f"{len(failures)} unannotatable (failure cases)")

    # ---------------------------------------------------------------------------
    # Evaluate annotated images
    # ---------------------------------------------------------------------------
    metrics_per_image = {}
    missing_results   = []

    for image_name, gt in annotated.items():
        stem        = Path(image_name).stem
        result_path = os.path.join(args.results, f"{stem}.json")

        if not os.path.exists(result_path):
            missing_results.append(image_name)
            continue

        with open(result_path) as f:
            result = json.load(f)

        metrics_per_image[image_name] = evaluate_image(result, gt)

    # ---------------------------------------------------------------------------
    # Per-image results table
    # ---------------------------------------------------------------------------
    print(f"\n{'='*72}")
    print(f"{'Image':<12} {'GT Objects':<30} {'Predicted':<25} {'P':>5} {'R':>5} {'F1':>5} {'Hazard':>7}")
    print(f"{'-'*72}")

    for img, m in sorted(metrics_per_image.items(), key=lambda x: Path(x[0]).stem.zfill(10)):
        gt_str   = ", ".join(m["gt_objects"])[:28]
        pred_str = ", ".join(m["predicted_labels"])[:23]
        hazard_ok = "✓" if m["hazard_match"] else "✗"
        print(
            f"{img:<12} {gt_str:<30} {pred_str:<25} "
            f"{m['precision']:>5.2f} {m['recall']:>5.2f} {m['f1']:>5.2f} {hazard_ok:>7}"
        )

    # ---------------------------------------------------------------------------
    # Overall metrics
    # ---------------------------------------------------------------------------
    if metrics_per_image:
        n = len(metrics_per_image)
        avg_p  = sum(m["precision"]    for m in metrics_per_image.values()) / n
        avg_r  = sum(m["recall"]       for m in metrics_per_image.values()) / n
        avg_f1 = sum(m["f1"]           for m in metrics_per_image.values()) / n
        hazard_acc = sum(1 for m in metrics_per_image.values() if m["hazard_match"]) / n

        print(f"{'-'*72}")
        print(f"{'OVERALL':<12} {'':30} {'':25} "
              f"{avg_p:>5.2f} {avg_r:>5.2f} {avg_f1:>5.2f} {hazard_acc:>6.0%}")
        print(f"\nDetector  — Avg Precision: {avg_p:.3f} | Avg Recall: {avg_r:.3f} | Avg F1: {avg_f1:.3f}")
        print(f"Reasoner  — Hazard Accuracy: {hazard_acc:.1%}  ({sum(1 for m in metrics_per_image.values() if m['hazard_match'])}/{n} correct)")

    # ---------------------------------------------------------------------------
    # Failure / unannotatable cases
    # ---------------------------------------------------------------------------
    if failures:
        print(f"\n{'='*72}")
        print(f"FAILURE / UNANNOTATABLE CASES ({len(failures)} images)")
        print(f"{'-'*72}")
        for img in failures:
            stem        = Path(img).stem
            result_path = os.path.join(args.results, f"{stem}.json")
            note = ""
            if os.path.exists(result_path):
                with open(result_path) as f:
                    r = json.load(f)
                note = f"Model predicted: '{r.get('possible_hazard', 'N/A')}'"
            print(f"  {img:<12}  {note}")
        print("\n  → These images are documented as failure cases in the report.")

    # ---------------------------------------------------------------------------
    # Missing pipeline outputs
    # ---------------------------------------------------------------------------
    if missing_results:
        print(f"\nNo pipeline output found for: {', '.join(missing_results)}")
        print("Run  python main.py --dataset dataset_test  first.")

    print(f"\n{'='*72}\n")


if __name__ == "__main__":
    main()
