"""
detector.py — Stage 1: Object Detection
-----------------------------------------
Uses Grounding DINO (IDEA-Research) from Hugging Face to perform open-vocabulary,
text-guided object detection on an input image.

Two model variants are available (swap MODEL_ID below):
  - grounding-dino-tiny  (~172 MB) — faster, lighter, suitable for constrained hardware
  - grounding-dino-base  (~341 MB) — default; better recall on subtle hazards such as
                                      liquid smears and coloured chemical spills

Why Grounding DINO?
  - Zero-shot: no fine-tuning required; detects any object named in the text prompt.
  - Returns bounding boxes, labels, and per-object confidence scores — exactly
    the structured input Stage 2 needs.

Pipeline role:
  Image → [HazardDetector.detect()] → list of {label, bounding_box, confidence}
"""

import time
import torch
import torchvision.ops as tv_ops
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

from utils import get_device, get_model_size_mb

# Hugging Face model identifier.
# Swap between tiny (~172 MB, faster) and base (~341 MB, more accurate).
# MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_ID = "IDEA-Research/grounding-dino-base"

# Each string literal must end with " . " so that when Python concatenates
# adjacent string literals the separator is preserved between every term.
# Missing " . " at a join point causes GDINO to treat the whole prompt as
# one phrase and return the entire string as the detection label.
TEXT_PROMPTS = (
    "liquid spill . chemical spill . puddle . smear . leak . "
    "fire . smoke . grey smoke . liquid . chemical stain . chemical residue . oil pool . "
    "explosion . pour . chemical fog . fog . gas . gas cloud . haze . white smoke"
)

# TEXT_PROMPTS = (
#     "liquid spill . chemical spill . puddle . smear . leak . "
#     "fire . smoke . grey smoke . liquid . chemical stain . chemical residue . oil pool . "
#     "explosion . pour . chemical fog . fog . gas .  white smoke"
# )

# Prompts are grouped by detection target for readability.
# Grounding DINO is zero-shot — richer, visually descriptive phrases surface
# hazards that generic category names miss (e.g. "green liquid pouring" rather
# than just "leak").

# TEXT_PROMPTS = (
#     # Containers and structural sources of hazard
#     # "barrel . "
#     # "chemical drum . "
#     "leaking drum . damaged drum . drum with hole . "
#     # "pipe . tank . pressure vessel . "
#
#     # Ground-level liquid hazards — covers smeared, pooled and thick spills
#     "liquid spill . chemical spill . puddle . chemical puddle . "
#     "smeared chemical . chemical stain . contaminated ground . stained floor . "
#     "chemical residue . viscous liquid . thick liquid . liquid pool . oil pool . "
#
#     # Active / dynamic hazards — pouring and dripping
#     "liquid pouring . chemical pouring . green liquid . colored liquid . "
#     "liquid stream . dripping chemical . chemical leak . liquid flowing . "
#
#     # Airborne and thermal hazards
#     "fire . smoke . chemical fog . gas cloud . explosion"
#
#     # People and safety markers
#     # "person . worker . safety cone . barrier . warning sign"
# )


# ---------------------------------------------------------------------------
# Tuning knobs — adjust these to balance recall vs. false positives
# ---------------------------------------------------------------------------

# TEXT_THRESHOLD — how strictly a region must match the text prompt inside the model.
# Lower  → more candidates pass through (higher recall, more noise)
# Higher → fewer candidates (lower recall, cleaner output)
# Typical range: 0.20 – 0.35
TEXT_THRESHOLD = 0.25

# CONFIDENCE_THRESHOLD — post-processor filter on the final box score.
# Second gate applied after TEXT_THRESHOLD.
# Lower  → keeps weaker detections
# Higher → keeps only high-confidence boxes
# Typical range: 0.25 – 0.45
CONFIDENCE_THRESHOLD = 0.25

# NMS_IOU_THRESHOLD — overlap ratio above which duplicate boxes are suppressed.
# Lower  → more aggressive deduplication (fewer boxes per region)
# Higher → allows more overlapping boxes
# Set to 0.8 to preserve genuinely close but distinct hazard regions.
NMS_IOU_THRESHOLD = 0.8




class HazardDetector:
    """
    Wraps Grounding DINO (Tiny or Base) for hazard-scene object detection.
    The active variant is controlled by MODEL_ID at the top of this file.

    Usage:
        detector = HazardDetector()          # loads model once
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()
        print(f"[Detector] Loading {MODEL_ID} on device='{self.device}' ...")

        # AutoProcessor handles both image pre-processing and text tokenisation
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)

        # Load model; move to target device
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID)

        # Grounding DINO has known unsupported ops on MPS; fall back to CPU
        # gracefully so the pipeline runs on all Apple Silicon machines.
        try:
            self.model = self.model.to(self.device)
        except Exception:
            print(f"[Detector] Warning: could not move model to {self.device}, falling back to CPU.")
            self.device = "cpu"
            self.model = self.model.to("cpu")

        self.model.eval()

        self.model_size_mb = get_model_size_mb(self.model)
        W = 60
        print(f"[Detector] Ready. Model size: {self.model_size_mb:.1f} MB")
        print(f"  {'─'*56}")
        print(f"  Hyperparameters:")
        print(f"    TEXT_THRESHOLD      : {TEXT_THRESHOLD}")
        print(f"    CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
        print(f"    NMS_IOU_THRESHOLD   : {NMS_IOU_THRESHOLD}")
        print(f"  Text Prompts:")
        for term in TEXT_PROMPTS.split(" . "):
            print(f"    · {term.strip()}")
        print(f"  {'─'*56}")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run object detection on a single image.

        Args:
            image_path: Path to the input image (JPEG or PNG).

        Returns:
            detections: List of dicts, each with keys:
                          'label'        – detected object class (str)
                          'bounding_box' – [x1, y1, x2, y2] in pixel coords
                          'confidence'   – detection score in [0, 1]
            latency_s:  Inference time in seconds (excludes model loading).
        """
        image = Image.open(image_path).convert("RGB")

        # Prepare inputs: tokenise text prompts + preprocess image
        inputs = self.processor(
            images=image,
            text=TEXT_PROMPTS,
            return_tensors="pt"
        ).to(self.device)

        # --- Timed inference ---
        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(**inputs)
        latency_s = time.perf_counter() - start

        # Decode raw model outputs into boxes, labels, and scores.
        # target_sizes expects (height, width) — PIL gives (width, height) so we reverse.
        # text_threshold controls token-level label alignment inside the processor.
        # A second confidence gate (CONFIDENCE_THRESHOLD) is applied manually below
        # for version-agnostic box score filtering.
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[image.size[::-1]]
        )

        if not results or len(results[0]["boxes"]) == 0:
            return [], latency_s

        boxes  = results[0]["boxes"]   # (N, 4) tensor
        scores = results[0]["scores"]  # (N,)   tensor
        labels = results[0]["labels"]  # list of N strings

        # Manual confidence filter — equivalent to box_threshold, version-agnostic
        mask   = scores >= CONFIDENCE_THRESHOLD
        boxes  = boxes[mask]
        scores = scores[mask]
        labels = [l for l, m in zip(labels, mask.tolist()) if m]

        # --- Non-Maximum Suppression ---
        # When multiple similar prompts fire on the same region (e.g. "liquid spill"
        # and "chemical spill" both match the same puddle), NMS keeps only the
        # highest-scoring box, eliminating duplicate detections.
        keep_indices = tv_ops.nms(boxes, scores, iou_threshold=NMS_IOU_THRESHOLD)

        detections = []
        for i in keep_indices.tolist():
            detections.append({
                "label":       labels[i],
                "bounding_box": [round(v, 1) for v in boxes[i].tolist()],
                "confidence":  round(scores[i].item(), 3)
            })

        # Sort by confidence descending so the most certain detections appear first
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        return detections, latency_s
