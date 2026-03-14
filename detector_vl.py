"""
detector_vl.py — Stage 1 (Alternative): VLM-based Object Detection
---------------------------------------------------------------------
Uses Qwen2.5-VL-3B-Instruct as a drop-in replacement for Grounding DINO.

Why this is better for subtle hazards:
  - Grounding DINO Tiny relies on text-prompt alignment — it matches image
    regions to word embeddings. Subtle hazards (smeared chemicals, coloured
    liquid pouring, viscous residue) don't map cleanly to words, causing
    missed detections no matter how much prompt tuning is done.
  - Qwen2.5-VL actually *sees* the image and reasons about it visually.
    It detects hazards based on appearance, not keyword matching, which
    handles ambiguous or unusual visual patterns naturally.
  - No prompt engineering required — the model decides what is hazardous.

Trade-offs vs Grounding DINO Tiny:
  - Larger model (~6 GB vs ~172 MB)
  - Slower inference
  - Bounding boxes are estimated by the VLM (less geometrically precise
    than GDINO's anchor-based boxes), but accurate enough for operator guidance

Pipeline role (identical interface to detector.py):
  Image → [VLMDetector.detect()] → list of {label, bounding_box, confidence}
"""

import json
import re
import time
import torch
from PIL import Image

from utils import get_device, get_model_size_mb, parse_json_from_text

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# Resolution limits for the VL processor.
# Lower max_pixels = faster but may miss fine-grained details.
# 1280*28*28 ≈ 1 megapixel — good balance for hazard scenes.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 1280 * 28 * 28

# Maximum tokens for the detection JSON response
MAX_NEW_TOKENS = 512

# ---------------------------------------------------------------------------
# Detection prompt
# ---------------------------------------------------------------------------
# Unlike GDINO, we don't pass a category list — the model decides what it sees.
# The prompt instructs it to return structured JSON with pixel-coordinate boxes.
DETECTION_PROMPT = """You are analyzing an industrial hazard scene captured by a robot.

Carefully examine the image and detect ALL hazardous objects, materials, or conditions visible.
This includes but is not limited to: chemical spills, liquid on the ground, leaking containers,
smeared or stained surfaces, smoke, fire, gas clouds, damaged drums or pipes, and any workers.

Return ONLY a valid JSON object in exactly this format — no explanation, no markdown:
{
  "detections": [
    {"label": "chemical drum", "bounding_box": [x1, y1, x2, y2], "confidence": 0.85},
    {"label": "liquid spill",  "bounding_box": [x1, y1, x2, y2], "confidence": 0.72}
  ]
}

Rules:
- bounding_box values are integer pixel coordinates [x1, y1, x2, y2]
- confidence is a float between 0 and 1 reflecting your visual certainty
- Include every visible hazard — spills, smears, pools, leaks, smoke, fire, containers
- Do NOT hallucinate objects that are not visible
- If nothing hazardous is detected, return: {"detections": []}"""


class VLMDetector:
    """
    Wraps Qwen2.5-VL-3B-Instruct for image-based hazard detection.
    Provides the same interface as HazardDetector in detector.py so
    main.py can swap between them with a single flag.

    Usage:
        detector = VLMDetector()
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()
        print(f"[VLM Detector] Loading {MODEL_ID} on device='{self.device}' ...")

        # Try Qwen2.5-VL class (transformers >= 4.49), fall back to Qwen2-VL class
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map=self.device,
                low_cpu_mem_usage=True,
                attn_implementation="eager"   # flash_attn not available on Mac/CPU
            )
        except (ImportError, AttributeError):
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                device_map=self.device,
                low_cpu_mem_usage=True,
                attn_implementation="eager"   # flash_attn not available on Mac/CPU
            )

        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS
        )

        self.model.eval()
        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[VLM Detector] Ready. Model size: {self.model_size_mb:.1f} MB")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run VLM-based object detection on a single image.

        Args:
            image_path: Path to the input image (JPEG or PNG).

        Returns:
            detections: List of dicts with 'label', 'bounding_box', 'confidence'.
                        Same format as detector.py for drop-in compatibility.
            latency_s:  Inference time in seconds.
        """
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        # Build the multimodal message — image + text instruction
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": DETECTION_PROMPT}
                ]
            }
        ]

        # Apply chat template to format the full prompt string
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Tokenise text + preprocess image together
        inputs = self.processor(
            text=[text_prompt],
            images=[image],
            padding=True,
            return_tensors="pt"
        ).to(self.device)

        # --- Timed inference ---
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.processor.tokenizer.eos_token_id
            )
        latency_s = time.perf_counter() - start

        # Decode only the newly generated tokens
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Parse JSON from the model's response
        parsed = parse_json_from_text(raw_text)
        detections = self._extract_detections(parsed, img_w, img_h)

        return detections, latency_s

    def _extract_detections(self, parsed: dict | None, img_w: int, img_h: int) -> list[dict]:
        """
        Extract and validate detections from the parsed JSON response.
        Clips bounding boxes to image bounds and filters out malformed entries.
        """
        if parsed is None or "detections" not in parsed:
            print("[VLM Detector] Warning: could not parse detection JSON from model output.")
            return []

        detections = []
        for det in parsed.get("detections", []):
            try:
                label = str(det.get("label", "unknown")).strip()
                conf  = float(det.get("confidence", 0.5))
                box   = det.get("bounding_box", [])

                if len(box) != 4:
                    continue

                x1, y1, x2, y2 = box

                # Clip to image boundaries and round
                x1 = round(max(0, min(float(x1), img_w)))
                y1 = round(max(0, min(float(y1), img_h)))
                x2 = round(max(0, min(float(x2), img_w)))
                y2 = round(max(0, min(float(y2), img_h)))

                # Skip degenerate boxes
                if x2 <= x1 or y2 <= y1:
                    continue

                detections.append({
                    "label":        label,
                    "bounding_box": [x1, y1, x2, y2],
                    "confidence":   round(conf, 3)
                })

            except (TypeError, ValueError):
                continue

        # Sort by confidence descending
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections
