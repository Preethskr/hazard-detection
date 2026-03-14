"""
detector_llava.py — Stage 1 (Alternative): LLaVA-1.5 Detection
----------------------------------------------------------------
Uses LLaVA-1.5-7B (llava-hf/llava-1.5-7b-hf) for image-based hazard detection.

How LLaVA-1.5 works:
  - A 7B visual instruction-tuned model that connects a CLIP vision encoder
    to Vicuna (LLaMA-based) language model via a projection layer.
  - Accepts image + text prompt; returns free-form text — including structured
    JSON when instructed.
  - No native bounding box output; boxes are estimated from the model's spatial
    understanding of the scene, similar to PhiDetector.
  - Represents the "large open VLM" point in the comparison — highest capability
    but also the largest model (~14 GB fp32 / ~7 GB fp16).

Why LLaVA-1.5?
  - Widely cited benchmark model for multimodal understanding research.
  - Demonstrates the upper-bound capability of open VLMs at this scale.
  - Strong general visual reasoning — useful for identifying hazards the model
    wasn't explicitly trained on.

Model size: ~7B (~14 GB fp32 / ~7 GB fp16)

Pipeline role (identical interface to detector.py):
  Image → [LLaVADetector.detect()] → list of {label, bounding_box, confidence}
"""

import time
import torch
from PIL import Image
from transformers import LlavaForConditionalGeneration, AutoProcessor

from utils import get_device, get_model_size_mb, parse_json_from_text

MODEL_ID = "llava-hf/llava-1.5-7b-hf"

MAX_NEW_TOKENS = 512

# LLaVA-1.5 uses a specific prompt format:
# "USER: <image>\n{text}\nASSISTANT:"
# The <image> token is a placeholder replaced by the encoded image features.
DETECTION_PROMPT = (
    "USER: <image>\n"
    "Examine this industrial scene image carefully.\n\n"
    "Detect ALL hazardous objects, materials, or conditions visible. This includes: "
    "chemical spills, liquid on the ground, leaking containers, smeared surfaces, "
    "smoke, fire, gas clouds, damaged drums or pipes, and any workers present.\n\n"
    "Return ONLY a valid JSON object — no explanation, no markdown:\n"
    "{\n"
    '  "detections": [\n'
    '    {"label": "chemical spill", "bounding_box": [x1, y1, x2, y2], "confidence": 0.80}\n'
    "  ]\n"
    "}\n\n"
    "Rules:\n"
    "- bounding_box values are integer pixel coordinates [x1, y1, x2, y2]\n"
    "- confidence is a float between 0 and 1\n"
    "- If nothing hazardous is visible, return: {\"detections\": []}\n"
    "ASSISTANT:"
)


class LLaVADetector:
    """
    Wraps LLaVA-1.5-7B for instruction-guided hazard detection.
    Represents the large open-VLM approach in the model comparison.

    Usage:
        detector = LLaVADetector()
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()
        print(f"[LLaVA] Loading {MODEL_ID} on device='{self.device}' ...")

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)

        # device_map="auto" lets transformers split the model across MPS + CPU
        # when the full 7B fp16 weight (~13 GB) exceeds available MPS memory.
        self.model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        self.model.eval()

        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[LLaVA] Ready. Model size: {self.model_size_mb:.1f} MB")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run LLaVA-1.5 detection on a single image.

        LLaVA-1.5 uses a fixed prompt template with <image> as the image
        placeholder token. The model generates a response following the
        "USER: ... ASSISTANT:" conversation format from its instruction tuning.

        Args:
            image_path: Path to the input image.

        Returns:
            detections: List of dicts with label, bounding_box, confidence.
            latency_s:  Inference time in seconds.
        """
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        inputs = self.processor(
            text=DETECTION_PROMPT,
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

        # Decode only new tokens (exclude the input prompt)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        parsed = parse_json_from_text(raw_text)
        detections = self._extract_detections(parsed, img_w, img_h)
        return detections, latency_s

    def _extract_detections(self, parsed: dict | None, img_w: int, img_h: int) -> list[dict]:
        """Extract and validate detections from the parsed JSON response."""
        if parsed is None or "detections" not in parsed:
            print("[LLaVA] Warning: could not parse detection JSON.")
            return []

        detections = []
        for det in parsed.get("detections", []):
            try:
                label = str(det.get("label", "unknown")).strip()
                conf  = float(det.get("confidence", 0.5))
                box   = det.get("bounding_box", [])
                if len(box) != 4:
                    continue
                x1 = round(max(0, min(float(box[0]), img_w)))
                y1 = round(max(0, min(float(box[1]), img_h)))
                x2 = round(max(0, min(float(box[2]), img_w)))
                y2 = round(max(0, min(float(box[3]), img_h)))
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append({
                    "label":        label,
                    "bounding_box": [x1, y1, x2, y2],
                    "confidence":   round(conf, 3)
                })
            except (TypeError, ValueError):
                continue

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections
