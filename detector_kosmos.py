"""
detector_kosmos.py — Stage 1 (Alternative): Kosmos-2 Grounded Detection
-------------------------------------------------------------------------
Uses Microsoft's Kosmos-2 (microsoft/kosmos-2-patch14-224) as a drop-in
replacement for Grounding DINO.

How Kosmos-2 works differently:
  - Grounding DINO: you supply a vocabulary of text prompts; the model matches
    image regions to those specific terms.
  - Kosmos-2: you supply a free-text description prompt; the model generates a
    caption and grounds the entities it mentions in bounding boxes itself.
    No predefined vocabulary required — the model decides what to describe.

Why compare with Kosmos-2?
  - Different failure modes: GDINO fails when hazards don't match prompt words;
    Kosmos-2 fails when the model doesn't mention an object in its caption.
  - Smaller than Qwen2.5-VL-3B (~1.6 GB vs ~3.6 GB fp16) while still being
    prompt-free.
  - Useful for the report: shows a third architectural approach (generative
    grounding vs. text-matched grounding vs. VLM reasoning).

Trade-offs vs Grounding DINO Base:
  - No confidence scores per detection — Kosmos-2 generates text, not scores.
    A fixed confidence of 0.75 is assigned; treat detections as binary.
  - Bounding boxes are in normalised coordinates (0–1), converted to pixels here.
  - May miss objects not mentioned in the generated caption.

Pipeline role (identical interface to detector.py and detector_vl.py):
  Image → [Kosmos2Detector.detect()] → list of {label, bounding_box, confidence}
"""

import time
import torch
from PIL import Image
from transformers import AutoProcessor, Kosmos2ForConditionalGeneration

from utils import get_device, get_model_size_mb

MODEL_ID = "microsoft/kosmos-2-patch14-224"

# Maximum tokens for the grounded caption generation.
# Kosmos-2 captions are concise; 128 tokens is sufficient.
MAX_NEW_TOKENS = 128

# Kosmos-2 does not output per-detection confidence scores.
# A fixed value is assigned so downstream code (visualise, evaluate) works
# without special-casing this detector.
DEFAULT_CONFIDENCE = 0.75

# Grounding prompt — the "<grounding>" prefix activates Kosmos-2's entity
# grounding mode. The following text steers the caption toward hazard content.
GROUNDING_PROMPT = (
    "<grounding>This is a factory scene with chemical store. The objective is to find if there are spills or leakages, chemical spills, smoke, fire, "
    "for remote monitoring purposes"
    "Accurately identify the location of the above mentioned hazards"
)


class Kosmos2Detector:
    """
    Wraps Kosmos-2 for grounded hazard detection.
    Provides the same interface as HazardDetector and VLMDetector so
    main.py can switch between all three with --detector kosmos2.

    Usage:
        detector = Kosmos2Detector()
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()
        print(f"[Kosmos-2] Loading {MODEL_ID} on device='{self.device}' ...")

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)

        self.model = Kosmos2ForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            low_cpu_mem_usage=True
        )

        # Kosmos-2 has known unsupported ops on MPS; fall back to CPU if needed.
        try:
            self.model = self.model.to(self.device)
        except Exception:
            print(f"[Kosmos-2] Warning: could not move model to {self.device}, falling back to CPU.")
            self.device = "cpu"
            self.model = self.model.to("cpu")

        self.model.eval()
        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[Kosmos-2] Ready. Model size: {self.model_size_mb:.1f} MB")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run Kosmos-2 grounded detection on a single image.

        Kosmos-2 generates a natural-language caption and simultaneously
        grounds mentioned entities as bounding boxes. The post_process_generation
        call extracts (phrase, bounding_boxes) pairs from the generated tokens.

        Args:
            image_path: Path to the input image (JPEG or PNG).

        Returns:
            detections: List of dicts with 'label', 'bounding_box', 'confidence'.
                        Bounding boxes are in pixel coordinates [x1, y1, x2, y2].
                        Confidence is fixed at DEFAULT_CONFIDENCE (Kosmos-2 does
                        not output per-detection scores).
            latency_s:  Inference time in seconds.
        """
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        inputs = self.processor(
            text=GROUNDING_PROMPT,
            images=image,
            return_tensors="pt"
        ).to(self.device)

        # --- Timed generation ---
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,   # greedy decoding for determinism
                use_cache=True
            )
        latency_s = time.perf_counter() - start

        # Decode the full output including special grounding tokens
        raw_text = self.processor.batch_decode(output_ids, skip_special_tokens=False)[0]

        # post_process_generation strips special tokens and returns:
        #   processed_text : clean caption string
        #   entities       : list of (phrase, (start, end), [(x1,y1,x2,y2), ...])
        #                    where coordinates are normalised to [0, 1]
        _, entities = self.processor.post_process_generation(raw_text)

        detections = self._entities_to_detections(entities, img_w, img_h)
        return detections, latency_s

    def _entities_to_detections(
        self,
        entities: list,
        img_w: int,
        img_h: int
    ) -> list[dict]:
        """
        Convert Kosmos-2 entity tuples to the standard detection dict format.

        Each entity may have multiple bounding boxes (e.g. if the same phrase
        is grounded at several locations). Each box becomes a separate detection.
        Normalised coordinates [0,1] are scaled to pixel coordinates.
        """
        detections = []
        seen_labels = {}   # label → count, used to deduplicate repeated phrases

        for phrase, _span, boxes in entities:
            label = phrase.strip().lower()
            if not label or not boxes:
                continue

            for (x1_n, y1_n, x2_n, y2_n) in boxes:
                # Scale normalised coordinates to pixel space
                x1 = round(x1_n * img_w)
                y1 = round(y1_n * img_h)
                x2 = round(x2_n * img_w)
                y2 = round(y2_n * img_h)

                # Skip degenerate boxes
                if x2 <= x1 or y2 <= y1:
                    continue

                # Append index to duplicate labels so each box is identifiable
                seen_labels[label] = seen_labels.get(label, 0) + 1
                det_label = label if seen_labels[label] == 1 else f"{label} ({seen_labels[label]})"

                detections.append({
                    "label":        det_label,
                    "bounding_box": [x1, y1, x2, y2],
                    "confidence":   DEFAULT_CONFIDENCE
                })

        return detections
