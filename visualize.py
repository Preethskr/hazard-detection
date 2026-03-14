"""
visualize.py — Result Visualisation
--------------------------------------
Renders the output of the 2-stage pipeline as an annotated image with a
side-by-side reasoning panel.

Left panel  — original image with Stage 1 bounding boxes, object labels,
              and per-detection confidence scores drawn on top.
Right panel — Stage 2 LLM output: hazard, scene summary, explanation,
              confidence score, and clarifying question (if present).

Can be used in two ways:
  1. Standalone: load a saved JSON result from outputs/ and the original image.
  2. Programmatic: call visualize_result(result, image_path) from main.py.

Annotated images are saved alongside the JSON in output_dir as <stem>_viz.png.

Usage:
    # Visualise one result from saved JSON
    python visualize.py --json outputs/1.json --image dataset_test/1.png

    # Visualise all saved results in outputs/
    python visualize.py --output_dir outputs --dataset dataset_test
"""

import argparse
import json
import os
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
from PIL import Image

# ---------------------------------------------------------------------------
# Colour palette — one colour per unique detected label (cycles if > 10 labels)
# ---------------------------------------------------------------------------
BOX_COLOURS = [
    "#FF4C4C",  # red
    "#FFA500",  # orange
    "#FFD700",  # gold
    "#4CFF4C",  # lime
    "#4CC8FF",  # sky blue
    "#BF7FFF",  # purple
    "#FF80BF",  # pink
    "#00FFCC",  # teal
    "#FF8000",  # deep orange
    "#AAAAAA",  # grey
]

# Confidence threshold below which the confidence bar turns red (matches reasoner.py)
LOW_CONFIDENCE_THRESHOLD = 0.6


def _assign_colours(detections: list[dict]) -> dict[str, str]:
    """Map each unique label to a colour from the palette."""
    unique_labels = list(dict.fromkeys(d["label"] for d in detections))
    return {
        label: BOX_COLOURS[i % len(BOX_COLOURS)]
        for i, label in enumerate(unique_labels)
    }


def _wrap(text: str, width: int = 42) -> str:
    """Wrap long strings so they fit inside the text panel."""
    if not text:
        return ""
    return "\n".join(textwrap.wrap(str(text), width=width))


def visualize_result(result: dict, image_path: str, output_dir: str = "outputs",
                     show: bool = True) -> str:
    """
    Render and save an annotated visualisation for a single pipeline result.

    Args:
        result:     The combined output dict from main.py (loaded from JSON or
                    returned directly by process_image()).
        image_path: Path to the original input image.
        output_dir: Directory where the annotated PNG is saved.
        show:       If True, display the figure in a window (set False in batch mode).

    Returns:
        Path to the saved visualisation PNG.
    """
    image = Image.open(image_path).convert("RGB")
    # detections_full contains bounding boxes for drawing; objects_detected is labels-only
    detections = result.get("detections_full") or result.get("objects_detected", [])
    # If loaded from saved JSON, objects_detected is a list of strings — no boxes to draw
    detections = [d for d in detections if isinstance(d, dict)]
    label_colours = _assign_colours(detections)

    # ------------------------------------------------------------------
    # Figure layout: image (left) + text panel (right)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor("#1E1E2E")   # dark background for the whole figure

    ax_img  = fig.add_axes([0.01, 0.02, 0.58, 0.96])   # image panel
    ax_text = fig.add_axes([0.61, 0.02, 0.37, 0.96])   # reasoning panel

    # ------------------------------------------------------------------
    # Left panel: image + bounding boxes
    # ------------------------------------------------------------------
    ax_img.imshow(image)
    ax_img.axis("off")
    ax_img.set_title(
        f"Stage 1 — Object Detection   ({len(detections)} object(s) found)",
        color="white", fontsize=11, pad=8, loc="left"
    )

    for det in detections:
        x1, y1, x2, y2 = det["bounding_box"]
        colour = label_colours[det["label"]]
        conf   = det["confidence"]

        # Bounding box rectangle
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2, edgecolor=colour, facecolor="none"
        )
        ax_img.add_patch(rect)

        # Label + confidence badge above the box
        badge_text = f"{det['label']}  {conf:.2f}"
        ax_img.text(
            x1, y1 - 4, badge_text,
            color="white", fontsize=7.5, fontweight="bold",
            bbox=dict(facecolor=colour, alpha=0.75, pad=2, edgecolor="none")
        )

    # ------------------------------------------------------------------
    # Right panel: Stage 2 LLM reasoning output
    # ------------------------------------------------------------------
    ax_text.set_facecolor("#2A2A3E")
    ax_text.axis("off")

    confidence            = result.get("confidence") or result.get("confidence_score", 0.0)
    detection_confidence  = result.get("detection_confidence")
    reasoning_confidence  = result.get("reasoning_confidence")
    hazard                = result.get("possible_hazard", "N/A")
    explanation           = result.get("explanation", "")
    clarifying_q          = result.get("clarifying_question", None)

    # Confidence bar colour: green if high, red if low
    conf_colour = "#4CFF4C" if confidence >= LOW_CONFIDENCE_THRESHOLD else "#FF4C4C"

    y_cursor = 0.97   # top of the text panel; we'll walk downward

    def write_line(text, y, colour="white", size=9, bold=False, pad_below=0.0):
        """Helper to write a single line of text in the right panel."""
        weight = "bold" if bold else "normal"
        ax_text.text(
            0.04, y, text,
            transform=ax_text.transAxes,
            color=colour, fontsize=size, fontweight=weight,
            verticalalignment="top", wrap=False
        )
        return y - 0.035 - pad_below

    def write_block(label, body, y, label_colour="#AAAAAA", body_colour="white",
                    body_size=8.5, pad_below=0.02):
        """Helper to write a labelled multi-line block in the right panel."""
        ax_text.text(
            0.04, y, label,
            transform=ax_text.transAxes,
            color=label_colour, fontsize=8, fontweight="bold",
            verticalalignment="top"
        )
        y -= 0.032
        for line in _wrap(body, width=44).split("\n"):
            ax_text.text(
                0.04, y, line,
                transform=ax_text.transAxes,
                color=body_colour, fontsize=body_size,
                verticalalignment="top"
            )
            y -= 0.030
        return y - pad_below

    # Title
    y_cursor = write_line("Stage 2 — LLM Hazard Assessment",
                          y_cursor, colour="#CCCCFF", size=10.5, bold=True, pad_below=0.01)

    # Image name
    y_cursor = write_line(f"Image: {result.get('image', '')}",
                          y_cursor, colour="#888888", size=8, pad_below=0.015)

    # Divider — axhline uses data coordinates; ax_text has no data scale so
    # we use ax_text.transAxes via ax_text.plot instead (avoids axhline limitation)
    ax_text.plot([0.02, 0.98], [y_cursor + 0.01, y_cursor + 0.01],
                 color="#555577", linewidth=0.8, transform=ax_text.transAxes)
    y_cursor -= 0.025

    # Hazard
    y_cursor = write_block("POSSIBLE HAZARD", hazard, y_cursor,
                           label_colour="#FF8080", body_colour="#FFCCCC",
                           body_size=9.5, pad_below=0.01)

    # Confidence scores
    ax_text.text(0.04, y_cursor, "CONFIDENCE",
                 transform=ax_text.transAxes, color="#AAAAAA",
                 fontsize=8, fontweight="bold", verticalalignment="top")
    y_cursor -= 0.032

    def draw_bar(label, value, y, colour):
        ax_text.text(0.04, y, label, transform=ax_text.transAxes,
                     color="#888888", fontsize=7, verticalalignment="top")
        y -= 0.025
        bar_bg = FancyBboxPatch((0.04, y - 0.016), 0.92, 0.020,
                                 boxstyle="round,pad=0.002",
                                 facecolor="#444455", edgecolor="none",
                                 transform=ax_text.transAxes)
        ax_text.add_patch(bar_bg)
        bar_fill = FancyBboxPatch((0.04, y - 0.016), 0.92 * value, 0.020,
                                   boxstyle="round,pad=0.002",
                                   facecolor=colour, edgecolor="none", alpha=0.85,
                                   transform=ax_text.transAxes)
        ax_text.add_patch(bar_fill)
        ax_text.text(0.50, y - 0.006, f"{value:.2f}",
                     transform=ax_text.transAxes, color="white",
                     fontsize=7.5, fontweight="bold",
                     ha="center", verticalalignment="center")
        return y - 0.030

    if detection_confidence is not None:
        y_cursor = draw_bar("Detection", detection_confidence, y_cursor, "#4C9FFF")
    if reasoning_confidence is not None:
        y_cursor = draw_bar("Reasoning", reasoning_confidence, y_cursor, "#BF7FFF")
    y_cursor = draw_bar("Combined  ", confidence, y_cursor, conf_colour)
    y_cursor -= 0.008

    # Explanation
    y_cursor = write_block("EXPLANATION", explanation, y_cursor, pad_below=0.01)

    # Clarifying question (only shown when present)
    if clarifying_q:
        ax_text.plot([0.02, 0.98], [y_cursor + 0.005, y_cursor + 0.005],
                     color="#555577", linewidth=0.8, transform=ax_text.transAxes)
        y_cursor -= 0.02
        y_cursor = write_block(
            "CLARIFYING QUESTION (low confidence)",
            clarifying_q, y_cursor,
            label_colour="#FFD700", body_colour="#FFF0A0", pad_below=0.01
        )

    # Latency footer
    ax_text.plot([0.02, 0.98], [0.07, 0.07],
                 color="#555577", linewidth=0.8, transform=ax_text.transAxes)
    ax_text.text(
        0.04, 0.055,
        f"Stage 1: {result.get('stage1_latency_s','?')}s  |  "
        f"Stage 2: {result.get('stage2_latency_s','?')}s  |  "
        f"Detector: {result.get('detector_size_mb','?')} MB  |  "
        f"Reasoner: {result.get('reasoner_size_mb','?')} MB",
        transform=ax_text.transAxes, color="#666688",
        fontsize=7, verticalalignment="top"
    )

    # ------------------------------------------------------------------
    # Save and optionally display
    # ------------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    stem     = Path(result["image"]).stem
    out_path = os.path.join(output_dir, f"{stem}_viz.png")
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[Visualise] Saved → {out_path}")

    if show:
        plt.show()

    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualise pipeline results (bounding boxes + LLM reasoning)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--json",  type=str, help="Path to a single JSON result file.")
    mode.add_argument("--output_dir", type=str,
                      help="Directory of JSON results to visualise in batch.")

    parser.add_argument("--image",   type=str,
                        help="Original image path (required with --json).")
    parser.add_argument("--dataset", type=str, default="dataset_test",
                        help="Directory of original images (used with --output_dir).")
    parser.add_argument("--no_show", action="store_true",
                        help="Save PNGs without opening a display window.")
    args = parser.parse_args()

    show = not args.no_show

    if args.json:
        # Single result
        if not args.image:
            parser.error("--image is required when using --json.")
        with open(args.json) as f:
            result = json.load(f)
        visualize_result(result, args.image,
                         output_dir=os.path.dirname(args.json) or "outputs",
                         show=show)

    else:
        # Batch: match every JSON in output_dir to its image in dataset
        json_files = sorted(Path(args.output_dir).glob("*.json"))
        # Exclude any previously saved _viz files or non-result JSONs
        json_files = [j for j in json_files if not j.stem.endswith("_viz")]

        if not json_files:
            print(f"No JSON results found in '{args.output_dir}'.")
            return

        for jf in json_files:
            with open(jf) as f:
                result = json.load(f)

            image_name = result.get("image", "")
            image_path = os.path.join(args.dataset, image_name)

            if not os.path.exists(image_path):
                print(f"[Skip] Image not found: {image_path}")
                continue

            # In batch mode suppress the display window by default
            visualize_result(result, image_path,
                             output_dir=args.output_dir,
                             show=show and len(json_files) == 1)

        print(f"\nAll visualisations saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
