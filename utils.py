"""
utils.py
--------
Shared utility functions used across the pipeline.

Responsibilities:
  - Device selection (MPS > CUDA > CPU) for hardware-agnostic execution
  - Model size reporting in MB (parameters + buffers)
  - Formatting detected objects into a human-readable prompt string for Stage 2
  - Robust JSON extraction from raw LLM output text (handles markdown fences,
    extra prose, etc.)
"""

import json
import re
import torch


def get_device():
    """
    Return the best available compute device.
    Priority: Apple MPS (M-series chips) > NVIDIA CUDA > CPU fallback.
    """
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    else:
        return "cpu"


def get_model_size_mb(model):
    """
    Compute the in-memory footprint of a PyTorch model in megabytes.
    Accounts for both trainable parameters and registered buffers
    (e.g. BatchNorm running stats).
    """
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


# Labels considered direct hazards — these are always listed individually.
# Everything else is a context object and will be deduplicated with a count.
DIRECT_HAZARD_LABELS = {
    "chemical spill", "liquid spill", "puddle", "smear", "leak",
    "fire", "smoke", "grey smoke", "white smoke", "gas cloud",
    "explosion", "fog", "haze", "chemical stain", "chemical residue",
    "chemical fog", "oil pool", "pour",
}


def _count_label(label: str) -> bool:
    """Return True if this label is a context object (should be counted, not repeated)."""
    label_lower = label.lower()
    return not any(h in label_lower for h in DIRECT_HAZARD_LABELS)


def _box_center(box: list) -> tuple:
    """Return the (cx, cy) centre of a [x1, y1, x2, y2] box."""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _box_area(box: list) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _iou(a: list, b: list) -> float:
    """Intersection-over-Union of two boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _spatial_relation(a: list, b: list, img_w: int = 1000, img_h: int = 1000) -> str | None:
    """
    Return a short spatial description of how box a relates to box b,
    or None if they are too far apart to be meaningfully related.

    Proximity threshold: centres within 30% of the image diagonal.
    """
    import math
    cx_a, cy_a = _box_center(a)
    cx_b, cy_b = _box_center(b)
    dist = math.hypot(cx_a - cx_b, cy_a - cy_b)
    diagonal = math.hypot(img_w, img_h)

    iou = _iou(a, b)
    if iou > 0.3:
        return "overlapping with"
    if dist / diagonal > 0.30:
        return None   # too far apart to be spatially related

    # Relative position
    dy = cy_b - cy_a
    dx = cx_b - cx_a
    if abs(dy) > abs(dx):
        direction = "below" if dy > 0 else "above"
    else:
        direction = "to the right of" if dx > 0 else "to the left of"

    return f"near ({direction})"


def format_detections_for_prompt(detections: list[dict],
                                  img_w: int = 1000, img_h: int = 1000) -> str:
    """
    Convert Stage 1 detections into a concise, spatially-aware text block for
    the Stage 2 LLM prompt.

    - Direct hazards (spill, fire, smoke …) are listed individually.
    - Context objects (barrel, pipe …) are deduplicated with a count.
    - Spatial relationships between hazards and nearby context objects are
      appended so the LLM understands scene layout, e.g.:
        "chemical spill is near (below) barrel"

    Args:
        detections: List of detection dicts with label, bounding_box, confidence.
        img_w, img_h: Image dimensions used to normalise proximity distances.
    """
    if not detections:
        return "No hazardous objects detected."

    hazard_dets = []
    context_dets = []

    for d in detections:
        label_lower = d["label"].lower().strip()
        if any(h in label_lower for h in DIRECT_HAZARD_LABELS):
            hazard_dets.append(d)
        else:
            context_dets.append(d)

    lines = []

    # --- Hazards ---
    if hazard_dets:
        lines.append("HAZARDS DETECTED:")
        for d in hazard_dets:
            lines.append(f"- {d['label']} (confidence: {d['confidence']:.2f})")
    else:
        lines.append("HAZARDS DETECTED: none")

    # --- Context objects (deduplicated) ---
    context_grouped: dict[str, list[dict]] = {}
    for d in context_dets:
        context_grouped.setdefault(d["label"], []).append(d)

    if context_grouped:
        lines.append("\nOBJECTS PRESENT (context only — not hazards by themselves):")
        for label, dets in context_grouped.items():
            count    = len(dets)
            max_conf = max(d["confidence"] for d in dets)
            qty      = f"x{count}" if count > 1 else "x1"
            lines.append(f"- {label} {qty} (highest confidence: {max_conf:.2f})")

    # --- Spatial relationships between hazards and context objects ---
    relations = []
    for h in hazard_dets:
        h_box = h["bounding_box"]
        for c_label, c_dets in context_grouped.items():
            # Use the highest-confidence context detection for proximity check
            best_c = max(c_dets, key=lambda d: d["confidence"])
            rel = _spatial_relation(h_box, best_c["bounding_box"], img_w, img_h)
            if rel:
                relations.append(f"- {h['label']} is {rel} {c_label}")

    if relations:
        lines.append("\nSPATIAL RELATIONSHIPS:")
        lines.extend(relations)

    return "\n".join(lines)


def parse_json_from_text(text):
    """
    Robustly extract a JSON object from raw LLM output.

    Strategy:
      1. Attempt a direct json.loads() on the stripped text (ideal case).
      2. Use regex to find the first {...} block — handles cases where the
         model wraps JSON in markdown fences or adds surrounding prose.
      3. Return None if both attempts fail (caller should handle gracefully).
    """
    # Ideal case: the model returned pure JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Fallback: extract the first {...} block from the response
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None
