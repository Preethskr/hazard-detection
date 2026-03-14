"""
detector_florence.py — Stage 1 (Alternative): Florence-2 Detection
--------------------------------------------------------------------
Uses Microsoft's Florence-2 (microsoft/Florence-2-base) for open-vocabulary
object detection using task-specific tokens.

How Florence-2 works differently:
  - Florence-2 is a unified vision foundation model trained with task tokens.
    You prefix your input with a task token (e.g. <OPEN_VOCABULARY_DETECTION>)
    and the model generates structured output for that task.
  - <OPEN_VOCABULARY_DETECTION> takes a comma-separated list of target objects
    and returns bounding boxes for each found instance — similar to GDINO but
    through a generative text interface rather than cross-attention matching.
  - Returns pixel-coordinate bounding boxes directly (no normalisation needed).
  - Does not return confidence scores; a fixed value is assigned.

Why Florence-2?
  - Smallest model in this comparison (~232 MB base vs ~341 MB GDINO Base).
  - Unified architecture covers detection, captioning, grounding in one model.
  - Strong performance on structured vision tasks despite small size.

Model size: ~232 MB (Florence-2-base)

Pipeline role (identical interface to detector.py):
  Image → [FlorenceDetector.detect()] → list of {label, bounding_box, confidence}
"""

import time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

from utils import get_device, get_model_size_mb

MODEL_ID = "microsoft/Florence-2-base"

# Florence-2 task token for open-vocabulary detection.
# Input format: "<OPEN_VOCABULARY_DETECTION>object1, object2, ..."
TASK_TOKEN = "<OPEN_VOCABULARY_DETECTION>"

# Hazard vocabulary — comma-separated for Florence-2's open-vocab detection
DETECTION_VOCABULARY = (
    "liquid spill, chemical spill, puddle, smear, leak, fire, smoke, "
    "chemical stain, chemical residue, oil pool, explosion, chemical fog, "
    "haze, white smoke, barrel, chemical drum, pipe, tank"
)

# Florence-2 does not output per-detection confidence scores.
DEFAULT_CONFIDENCE = 0.75

MAX_NEW_TOKENS = 1024


class FlorenceDetector:
    """
    Wraps Florence-2 for task-token-based open-vocabulary hazard detection.

    Usage:
        detector = FlorenceDetector()
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()
        print(f"[Florence-2] Loading {MODEL_ID} on device='{self.device}' ...")

        self.processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        try:
            self.model = self.model.to(self.device)
        except Exception:
            print(f"[Florence-2] Warning: falling back to CPU.")
            self.device = "cpu"
            self.model = self.model.to("cpu")

        self.model.eval()
        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[Florence-2] Ready. Model size: {self.model_size_mb:.1f} MB")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run Florence-2 open-vocabulary detection on a single image.

        The task prompt combines the task token with the detection vocabulary.
        Florence-2 generates structured output which the processor decodes into
        bounding boxes and labels. Boxes are already in pixel coordinates.

        Args:
            image_path: Path to the input image.

        Returns:
            detections: List of dicts with label, bounding_box, confidence.
            latency_s:  Inference time in seconds.
        """
        image = Image.open(image_path).convert("RGB")

        prompt = TASK_TOKEN + DETECTION_VOCABULARY

        inputs = self.processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        ).to(self.device)

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True
            )
        latency_s = time.perf_counter() - start

        # Decode and post-process — Florence-2 processor parses the generated
        # tokens back into structured bounding boxes and labels
        raw_text = self.processor.batch_decode(output_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            raw_text,
            task=TASK_TOKEN,
            image_size=(image.width, image.height)
        )

        detections = self._extract_detections(parsed)
        return detections, latency_s

    def _extract_detections(self, parsed: dict) -> list[dict]:
        """
        Extract bounding boxes and labels from Florence-2's structured output.

        Florence-2 open-vocab detection output format:
          {
            "<OPEN_VOCABULARY_DETECTION>": {
              "bboxes":        [[x1, y1, x2, y2], ...],   # pixel coords
              "bboxes_labels": ["label1", "label2", ...]
            }
          }
        """
        result = parsed.get(TASK_TOKEN, {})
        bboxes  = result.get("bboxes", [])
        labels  = result.get("bboxes_labels", [])

        detections = []
        for box, label in zip(bboxes, labels):
            if len(box) != 4:
                continue
            detections.append({
                "label":        label.strip().lower(),
                "bounding_box": [round(v, 1) for v in box],
                "confidence":   DEFAULT_CONFIDENCE
            })

        return detections
