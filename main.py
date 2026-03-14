"""
main.py — Hazardous Scene Analysis Pipeline
---------------------------------------------
Entry point for two pipeline modes:

  MODE A — 2-stage pipeline (default):
    Stage 1 — Object Detection  (detector.py / Grounding DINO Base, or alternatives)
        Takes an image and returns labelled bounding boxes with confidence scores.
    Stage 2 — LLM Reasoning     (reasoner.py / Qwen2.5-1.5B-Instruct)
        Takes the detected objects and returns a structured hazard assessment.

  MODE B — Single-model VLM pipeline (--pipeline phi35 | llava):
    A single multimodal VLM handles both detection and reasoning in one forward pass.
    The model sees the image directly and produces detections + full hazard assessment.
    Use this mode with Phi-3.5-Vision or LLaVA-1.5-7B (see pipeline_vlm.py).

Final JSON output per image (2-stage):
  {
    "image": "filename.jpg",
    "objects_detected": [
      {"label": "chemical drum", "bounding_box": [x1,y1,x2,y2], "confidence": 0.85}
    ],
    "possible_hazard":    "chemical spill",
    "scene_summary":      "...",
    "explanation":        "...",
    "confidence_score":   0.65,
    "clarifying_question": "Is the container labelled hazardous?"  // only if confidence low
    "stage1_latency_s":   0.42,
    "stage2_latency_s":   3.11,
    "detector_size_mb":   341.0,
    "reasoner_size_mb":   1540.0
  }

Final JSON output per image (single-model VLM):
  {
    "image": "filename.jpg",
    "objects_detected": [...],
    "possible_hazard":    "chemical spill",
    "scene_summary":      "...",
    "explanation":        "...",
    "confidence_score":   0.72,
    "pipeline_latency_s": 4.83,   // single end-to-end latency (no per-stage split)
    "model_size_mb":      4300.0
  }

Usage:
  # Run on a single image (default detector: Grounding DINO):
  python main.py --image dataset_test/1.png

  # Run on all images in a directory:
  python main.py --dataset dataset_test

  # Use the VLM detector (Qwen2.5-VL-3B) instead of Grounding DINO:
  python main.py --dataset dataset_test --detector qwenvl

  # Use Phi-3.5-Vision as a single end-to-end pipeline (replaces both stages):
  python main.py --dataset dataset_test --pipeline phi35

  # Use LLaVA-1.5-7B as a single end-to-end pipeline:
  python main.py --dataset dataset_test --pipeline llava

  # Change output directory (default: outputs/):
  python main.py --dataset dataset_test --output_dir outputs
"""

import argparse
import json
import os
from pathlib import Path

from reasoner import SceneReasoner
from visualize import visualize_result

# Image file extensions to scan when processing a whole directory
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_image(image_path: str, detector, reasoner: SceneReasoner) -> dict:
    """
    Run the full 2-stage pipeline on a single image and return a combined result dict.

    Args:
        image_path: Path to the input image.
        detector:   Loaded detector instance — HazardDetector (gdino) or VLMDetector (qwenvl).
        reasoner:   Loaded SceneReasoner instance (Stage 2).

    Returns:
        A dict merging detection results, LLM assessment, and timing/size metadata.
    """
    W = 60
    print(f"\n{'─'*W}")
    print(f"  Image : {os.path.basename(image_path)}")
    print(f"{'─'*W}")

    # ------------------------------------------------------------------
    # Stage 1: Object Detection
    # ------------------------------------------------------------------
    print("  [Stage 1] Detecting objects ...")
    detections, stage1_latency = detector.detect(image_path)
    print(f"  [Stage 1] {len(detections)} detection(s) in {stage1_latency:.2f}s")
    for d in detections:
        print(f"            · {d['label']:<22} conf={d['confidence']:.2f}")

    # ------------------------------------------------------------------
    # Structure detections: split hazards vs context, deduplicate context
    # This same split is used for (a) the LLM prompt and (b) the JSON output.
    # ------------------------------------------------------------------
    from utils import DIRECT_HAZARD_LABELS, _spatial_relation
    from PIL import Image as _Image
    _img = _Image.open(image_path)
    img_w, img_h = _img.size

    hazard_dets  = []
    context_map  = {}   # label → list of dets
    for d in detections:
        if any(h in d["label"].lower() for h in DIRECT_HAZARD_LABELS):
            hazard_dets.append(d)
        else:
            context_map.setdefault(d["label"], []).append(d)

    # Deduplicated label-only lists for the saved JSON
    hazards_out = list(dict.fromkeys(d["label"] for d in hazard_dets))
    context_out = list(context_map.keys())

    # Spatial relationships
    relations_out = []
    for h in hazard_dets:
        for c_label, c_dets in context_map.items():
            best_c = max(c_dets, key=lambda d: d["confidence"])
            rel = _spatial_relation(h["bounding_box"], best_c["bounding_box"], img_w, img_h)
            if rel:
                relations_out.append(f"{h['label']} is {rel} {c_label}")

    # Detection confidence: max score among direct hazard detections only
    detection_confidence = round(max((d["confidence"] for d in hazard_dets), default=0.0), 3)

    # ------------------------------------------------------------------
    # Stage 2: LLM Reasoning
    # ------------------------------------------------------------------
    print("  [Stage 2] Running LLM reasoning ...")
    llm_result, stage2_latency = reasoner.reason(detections, img_w=img_w, img_h=img_h)
    reasoning_confidence = round(float(llm_result.get("confidence_score", 0.0)), 3)

    # Combined confidence: equal-weighted average of both signals.
    # Neither alone is sufficient — detector can miss hazards (false negatives)
    # and LLM can be overconfident without strong detection support.
    combined_confidence = round((detection_confidence + reasoning_confidence) / 2, 3)

    print(f"  [Stage 2] Done in {stage2_latency:.2f}s")
    print(f"            · Hazard              : {llm_result.get('possible_hazard', 'N/A')}")
    print(f"            · Detection confidence: {detection_confidence:.2f}")
    print(f"            · Reasoning confidence: {reasoning_confidence:.2f}")
    print(f"            · Combined confidence : {combined_confidence:.2f}")

    # ------------------------------------------------------------------
    # Assemble final output dict
    # detections_full retains raw bboxes for visualisation only (not saved).
    # The saved JSON is clean and operator-readable.
    # ------------------------------------------------------------------
    output = {
        "image":                  os.path.basename(image_path),
        "detections_full":        detections,           # visualisation only, not saved
        # Structured detection output — no bbox coordinates, no duplicates
        "hazards_detected":       hazards_out,
        "objects_present":        context_out,
        "spatial_relationships":  relations_out,
        # LLM assessment
        "possible_hazard":        llm_result.get("possible_hazard", "unknown"),
        "explanation":            llm_result.get("explanation", ""),
        # Confidence breakdown
        "detection_confidence":   detection_confidence,
        "reasoning_confidence":   reasoning_confidence,
        "confidence":             combined_confidence,
        # Internal metadata for summary table — excluded from saved JSON
        "_stage1_latency_s":      round(stage1_latency, 3),
        "_stage2_latency_s":      round(stage2_latency, 3),
        "_detector_size_mb":      round(detector.model_size_mb, 1),
        "_reasoner_size_mb":      round(reasoner.model_size_mb, 1),
    }
    if "clarifying_question" in llm_result:
        output["clarifying_question"] = llm_result["clarifying_question"]

    return output


def save_result(result: dict, output_dir: str) -> str:
    """
    Save a single result dict as a JSON file in output_dir.
    Bounding box data (detections_full) is excluded from the saved file.
    Filename mirrors the input image name (e.g. '1.png' → '1.json').
    Returns the path of the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(result["image"]).stem
    out_path = os.path.join(output_dir, f"{stem}.json")
    # Exclude internal visualisation data from the saved output
    save_data = {k: v for k, v in result.items()
                 if k != "detections_full" and not k.startswith("_")}
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2)
    return out_path


def collect_images(dataset_dir: str) -> list[str]:
    """Return sorted list of supported image paths in dataset_dir."""
    paths = [
        str(p) for p in sorted(Path(dataset_dir).iterdir())
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Hazardous Scene Analysis Pipeline (Grounding DINO + Qwen2.5)"
    )
    # Mutually exclusive: process one image OR a whole directory
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--image", type=str,
        help="Path to a single input image."
    )
    group.add_argument(
        "--dataset", type=str,
        help="Path to a directory of images to process in batch."
    )
    parser.add_argument(
        "--detector", type=str, default="gdino",
        choices=["gdino", "owlv2"],
        help=(
            "'gdino' = Grounding DINO Base (default, prompt-based)  |  "
            "'owlv2' = OWLv2 Base (prompt-based)"
        )
    )

    parser.add_argument(
        "--output_dir", type=str, default="outputs",
        help="Directory where JSON results are saved (default: outputs/)."
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Render and save annotated visualisations after each image is processed."
    )
    parser.add_argument(
        "--no_show", action="store_true",
        help="With --visualize: save PNGs without opening a display window."
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load models once — reused across all images in batch mode
    # ------------------------------------------------------------------
    W = 60
    print("\n" + "=" * W)
    print("  HAZARDOUS SCENE ANALYSIS PIPELINE")
    print("=" * W)

    DETECTOR_NAMES = {"gdino": "Grounding DINO Base", "owlv2": "OWLv2 Base"}
    print(f"  Mode      : 2-stage pipeline")
    print(f"  Detector  : {DETECTOR_NAMES.get(args.detector, args.detector)}")
    print(f"  Reasoner  : Qwen2.5-1.5B-Instruct")
    print("-" * W)

    if args.detector == "owlv2":
        from detector_owlv2 import OWLv2Detector
        detector = OWLv2Detector()
    else:
        from detector import HazardDetector
        detector = HazardDetector()
    reasoner = SceneReasoner()

    print(f"\n  Models loaded successfully.")
    print("=" * W + "\n")

    # ------------------------------------------------------------------
    # Collect images to process
    # ------------------------------------------------------------------
    if args.image:
        image_paths = [args.image]
    else:
        image_paths = collect_images(args.dataset)
        print(f"  Found {len(image_paths)} image(s) in '{args.dataset}'\n")

    if not image_paths:
        print("No images found. Exiting.")
        return

    # ------------------------------------------------------------------
    # Process each image and save results
    # ------------------------------------------------------------------
    all_results = []
    for img_path in image_paths:
        result = process_image(img_path, detector, reasoner)

        saved_path = save_result(result, args.output_dir)
        print(f"  [Saved] {saved_path}")

        # Optional: render annotated image + reasoning panel
        # Pass detections_full so visualise_result has bounding boxes to draw
        if args.visualize:
            visualize_result(
                result, img_path,
                output_dir=args.output_dir,
                show=not args.no_show
            )
        result.pop("detections_full", None)  # drop after visualisation is done

        all_results.append(result)

    # ------------------------------------------------------------------
    # Print a summary table across all images
    # ------------------------------------------------------------------
    W = 60
    print(f"\n{'='*W}")
    print(f"  SUMMARY — {len(all_results)} image(s) processed")
    print(f"{'='*W}")

    print(f"  {'Image':<18} {'Hazard':<22} {'Conf':>5}  {'S1(s)':>6}  {'S2(s)':>6}")
    print(f"  {'-'*56}")
    for r in all_results:
        print(
            f"  {r['image']:<18} "
            f"{str(r.get('possible_hazard','?')):<22} "
            f"{r.get('confidence', 0):>5.2f}  "
            f"{r.get('_stage1_latency_s', 0):>6.2f}  "
            f"{r.get('_stage2_latency_s', 0):>6.2f}"
        )
    avg_s1 = sum(r.get('_stage1_latency_s', 0) for r in all_results) / len(all_results)
    avg_s2 = sum(r.get('_stage2_latency_s', 0) for r in all_results) / len(all_results)
    print(f"\n  Avg Stage 1   : {avg_s1:.2f}s / image")
    print(f"  Avg Stage 2   : {avg_s2:.2f}s / image")
    print(f"  Avg total     : {avg_s1 + avg_s2:.2f}s / image")
    print(f"  Detector size : {all_results[0].get('_detector_size_mb', '?')} MB")
    print(f"  Reasoner size : {all_results[0].get('_reasoner_size_mb', '?')} MB")

    print(f"\n  Results saved to : {args.output_dir}/")
    print("=" * W + "\n")


if __name__ == "__main__":
    main()
