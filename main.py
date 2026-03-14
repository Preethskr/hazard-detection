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
    print(f"\n{'='*60}")
    print(f"Processing: {image_path}")
    print(f"{'='*60}")

    # ------------------------------------------------------------------
    # Stage 1: Object Detection
    # ------------------------------------------------------------------
    print("[Stage 1] Running object detection...")
    detections, stage1_latency = detector.detect(image_path)
    print(f"[Stage 1] Found {len(detections)} object(s) in {stage1_latency:.2f}s")
    for d in detections:
        print(f"          {d['label']:20s}  conf={d['confidence']:.2f}  box={d['bounding_box']}")

    # ------------------------------------------------------------------
    # Stage 2: LLM Reasoning
    # ------------------------------------------------------------------
    print("[Stage 2] Running LLM reasoning...")
    llm_result, stage2_latency = reasoner.reason(detections)
    print(f"[Stage 2] Done in {stage2_latency:.2f}s")
    print(f"          Hazard: {llm_result.get('possible_hazard', 'N/A')}")
    print(f"          Confidence: {llm_result.get('confidence_score', 'N/A')}")

    # ------------------------------------------------------------------
    # Assemble final output dict
    # ------------------------------------------------------------------
    output = {
        "image": os.path.basename(image_path),
        "objects_detected": detections,
        **llm_result,   # inlines possible_hazard, scene_summary, explanation,
                        # confidence_score, and (optionally) clarifying_question
        # Timing and size metadata (useful for the report)
        "stage1_latency_s": round(stage1_latency, 3),
        "stage2_latency_s": round(stage2_latency, 3),
        "detector_size_mb": round(detector.model_size_mb, 1),
        "reasoner_size_mb": round(reasoner.model_size_mb, 1),
    }

    return output


def save_result(result: dict, output_dir: str) -> str:
    """
    Save a single result dict as a JSON file in output_dir.
    Filename mirrors the input image name (e.g. '1.png' → '1.json').
    Returns the path of the saved file.
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(result["image"]).stem
    out_path = os.path.join(output_dir, f"{stem}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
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
        choices=["gdino", "owlv2", "florence", "kosmos2", "qwenvl", "phi35", "llava"],
        help=(
            "'gdino'    = Grounding DINO Base   (~341 MB,  prompt-based)  |  "
            "'owlv2'    = OWLv2                 (~340 MB,  prompt-based)  |  "
            "'florence' = Florence-2            (~232 MB,  task-token)    |  "
            "'kosmos2'  = Kosmos-2              (~1.6 GB,  generative)    |  "
            "'qwenvl'   = Qwen2.5-VL-3B         (~3.6 GB,  VLM)          |  "
            "'phi35'    = Phi-3.5-Vision        (~4.2 GB,  VLM)          |  "
            "'llava'    = LLaVA-1.5-7B          (~7 GB,    VLM)"
        )
    )
    parser.add_argument(
        "--pipeline", type=str, default=None,
        choices=["phi35", "llava"],
        help=(
            "Run a single VLM as the full pipeline, replacing both Stage 1 and Stage 2. "
            "'phi35' = Phi-3.5-Vision (~4.2 GB fp16) | "
            "'llava'  = LLaVA-1.5-7B (~7 GB fp16). "
            "When set, --detector is ignored."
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
    print("\n--- Loading models ---")

    # Single-model VLM pipeline (Phi-3.5 or LLaVA replacing both stages)
    if args.pipeline:
        from pipeline_vlm import VLMPipeline
        vlm_pipeline = VLMPipeline(args.pipeline)
        detector = None
        reasoner = None
    else:
        vlm_pipeline = None
        if args.detector == "owlv2":
            from detector_owlv2 import OWLv2Detector
            detector = OWLv2Detector()
        elif args.detector == "florence":
            from detector_florence import FlorenceDetector
            detector = FlorenceDetector()
        elif args.detector == "kosmos2":
            from detector_kosmos import Kosmos2Detector
            detector = Kosmos2Detector()
        elif args.detector == "qwenvl":
            from detector_vl import VLMDetector
            detector = VLMDetector()
        elif args.detector == "phi35":
            from detector_phi import PhiDetector
            detector = PhiDetector()
        elif args.detector == "llava":
            from detector_llava import LLaVADetector
            detector = LLaVADetector()
        else:
            from detector import HazardDetector
            detector = HazardDetector()
        reasoner = SceneReasoner()

    print("--- Models loaded ---\n")

    # ------------------------------------------------------------------
    # Collect images to process
    # ------------------------------------------------------------------
    if args.image:
        image_paths = [args.image]
    else:
        image_paths = collect_images(args.dataset)
        print(f"Found {len(image_paths)} image(s) in '{args.dataset}'")

    if not image_paths:
        print("No images found. Exiting.")
        return

    # ------------------------------------------------------------------
    # Process each image and save results
    # ------------------------------------------------------------------
    all_results = []
    for img_path in image_paths:
        if vlm_pipeline:
            # Single-model mode: one forward pass covers detection + reasoning
            print(f"\n{'='*60}")
            print(f"Processing: {img_path}")
            print(f"{'='*60}")
            result = vlm_pipeline.run(img_path)
        else:
            result = process_image(img_path, detector, reasoner)

        saved_path = save_result(result, args.output_dir)
        print(f"[Saved] {saved_path}")

        # Optional: render annotated image + reasoning panel
        if args.visualize:
            visualize_result(
                result, img_path,
                output_dir=args.output_dir,
                show=not args.no_show
            )

        all_results.append(result)

    # ------------------------------------------------------------------
    # Print a summary table across all images
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"SUMMARY — {len(all_results)} image(s) processed")
    print(f"{'='*60}")

    if vlm_pipeline:
        # Single-model pipeline summary
        print(f"{'Image':<15} {'Hazard':<25} {'Conf':>5}  {'Total(s)':>8}")
        print(f"{'-'*60}")
        for r in all_results:
            print(
                f"{r['image']:<15} "
                f"{str(r.get('possible_hazard','?')):<25} "
                f"{r.get('confidence_score', 0):>5.2f}  "
                f"{r.get('pipeline_latency_s', 0):>8.2f}"
            )
        print(f"\nModel size : {all_results[0]['model_size_mb']:.1f} MB")
    else:
        # 2-stage pipeline summary
        print(f"{'Image':<15} {'Hazard':<25} {'Conf':>5}  {'S1(s)':>6}  {'S2(s)':>6}")
        print(f"{'-'*60}")
        for r in all_results:
            print(
                f"{r['image']:<15} "
                f"{str(r.get('possible_hazard','?')):<25} "
                f"{r.get('confidence_score', 0):>5.2f}  "
                f"{r['stage1_latency_s']:>6.2f}  "
                f"{r['stage2_latency_s']:>6.2f}"
            )
        print(f"\nDetector size : {all_results[0]['detector_size_mb']:.1f} MB")
        print(f"Reasoner size : {all_results[0]['reasoner_size_mb']:.1f} MB")

    print(f"\nAll JSON results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
