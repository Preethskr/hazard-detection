"""
detector_phi.py — Stage 1 (Alternative): Phi-3.5-Vision Detection
-------------------------------------------------------------------
Uses Microsoft's Phi-3.5-Vision-Instruct (microsoft/Phi-3.5-vision-instruct)
for image-based hazard detection.

How Phi-3.5-Vision works:
  - A compact (~4.2B) multimodal language model that accepts interleaved
    image and text input. Images are referenced via <|image_1|> tokens in
    the prompt.
  - Unlike GDINO/OWLv2/Florence-2, Phi-3.5 has no native bounding box output.
    We instruct it to estimate boxes in JSON format — boxes are approximate
    but reflect the model's visual understanding of hazard locations.
  - Can optionally replace BOTH stages (detection + reasoning) in a single
    forward pass, though here it is used as Stage 1 only for fair comparison.

Why Phi-3.5-Vision?
  - Represents the "instruction-following VLM" approach to detection.
  - Significantly smaller than LLaVA-1.5-7B (~4.2B vs ~7B).
  - Strong structured output following (important for JSON box estimates).

Model size: ~4.2B (~8.5 GB fp32 / ~4.2 GB fp16)

Note: requires trust_remote_code=True for the custom modelling code.

Pipeline role (identical interface to detector.py):
  Image → [PhiDetector.detect()] → list of {label, bounding_box, confidence}
"""

import time
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from utils import get_device, get_model_size_mb, parse_json_from_text

MODEL_ID = "microsoft/Phi-3.5-vision-instruct"

MAX_NEW_TOKENS = 512

DETECTION_PROMPT = """Examine this industrial scene image carefully.

Detect ALL hazardous objects, materials, or conditions visible. This includes:
chemical spills, liquid on the ground, leaking containers, smeared surfaces,
smoke, fire, gas clouds, damaged drums or pipes, and any workers present.

Return ONLY a valid JSON object — no explanation, no markdown:
{
  "detections": [
    {"label": "chemical spill", "bounding_box": [x1, y1, x2, y2], "confidence": 0.80},
    {"label": "smoke",          "bounding_box": [x1, y1, x2, y2], "confidence": 0.70}
  ]
}

Rules:
- bounding_box values are integer pixel coordinates [x1, y1, x2, y2]
- confidence is a float between 0 and 1
- Include every visible hazard
- If nothing hazardous is visible, return: {"detections": []}"""


class PhiDetector:
    """
    Wraps Phi-3.5-Vision-Instruct for instruction-guided hazard detection.
    Represents the compact-VLM approach — no prompt vocabulary, purely visual.

    Usage:
        detector = PhiDetector()
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()

        # Phi-3.5-Vision requires flash_attention_2 which is CUDA-only.
        # Fail fast with a helpful message rather than crashing mid-load.
        if not torch.cuda.is_available():
            raise EnvironmentError(
                "\n\nPhi-3.5-Vision requires flash_attention_2, which only works on CUDA GPUs.\n"
                "Your device is: '{}'\n\n"
                "Alternatives that run on Mac / CPU:\n"
                "  --detector qwenvl    (Qwen2.5-VL-3B)\n"
                "  --detector gdino     (Grounding DINO, default)\n".format(self.device)
            )

        print(f"[Phi-3.5] Loading {MODEL_ID} on device='{self.device}' ...")

        # Phi-3.5's custom modeling code sets _attn_implementation="flash_attention_2"
        # internally, so passing attn_implementation="eager" to from_pretrained is not
        # enough — we must patch the config object before the model is instantiated.
        from transformers import AutoConfig
        from transformers.cache_utils import DynamicCache

        cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        cfg._attn_implementation = "sdpa"          # sdpa uses PyTorch native attention,
        cfg._attn_implementation_autoset = False   # avoiding flash_attn (CUDA-only)

        # Phi-3.5's prepare_inputs_for_generation references DynamicCache.seen_tokens,
        # which was removed in newer transformers. Restore it as a property alias.
        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())
        if not hasattr(DynamicCache, "get_max_length"):
            DynamicCache.get_max_length = lambda self: None
        if not hasattr(DynamicCache, "get_usable_length"):
            DynamicCache.get_usable_length = lambda self, seq_len, layer_idx=0: self.get_seq_length()

        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            trust_remote_code=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            config=cfg,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map=self.device,
        )
        self.model.eval()

        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[Phi-3.5] Ready. Model size: {self.model_size_mb:.1f} MB")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run Phi-3.5-Vision detection on a single image.

        Phi-3.5 uses <|image_1|> as the image placeholder token in the prompt.
        The model is instructed to return JSON with pixel-coordinate bounding
        box estimates — less precise than anchor-based detectors but captures
        hazards that text-prompt models miss.

        Args:
            image_path: Path to the input image.

        Returns:
            detections: List of dicts with label, bounding_box, confidence.
            latency_s:  Inference time in seconds.
        """
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        # Phi-3.5 chat format: image token embedded in user message
        messages = [
            {"role": "user", "content": f"<|image_1|>\n{DETECTION_PROMPT}"}
        ]

        prompt_text = self.processor.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt"
        ).to(self.device)

        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                eos_token_id=self.processor.tokenizer.eos_token_id
            )
        latency_s = time.perf_counter() - start

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        parsed = parse_json_from_text(raw_text)
        detections = self._extract_detections(parsed, img_w, img_h)
        return detections, latency_s

    def _extract_detections(self, parsed: dict | None, img_w: int, img_h: int) -> list[dict]:
        """Extract and validate detections from the parsed JSON response."""
        if parsed is None or "detections" not in parsed:
            print("[Phi-3.5] Warning: could not parse detection JSON.")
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
