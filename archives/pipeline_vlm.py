"""
pipeline_vlm.py — Single-Model Full Pipeline (Phi-3.5-Vision / LLaVA-1.5)
---------------------------------------------------------------------------
Replaces BOTH Stage 1 (detection) and Stage 2 (reasoning) with a single
multimodal VLM forward pass.

Why this is architecturally different from the 2-stage pipeline:
  - 2-stage pipeline: GDINO detects objects → Qwen reasons about them.
    The LLM never sees the image; it only sees text descriptions of detections.
  - Single-VLM pipeline: the model sees the image directly and produces the
    full hazard assessment — detections, bounding boxes, scene summary,
    hazard label, explanation, confidence score, and clarifying question —
    all in one inference call.

This eliminates the information bottleneck between stages (the LLM in the
2-stage pipeline can only reason about what the detector described) and
removes the need for prompt engineering in Stage 1.

Trade-off: single large model vs. two smaller specialised models.

Supported models:
  - microsoft/Phi-3.5-vision-instruct  (~4.2B, ~4.2 GB fp16)
  - llava-hf/llava-1.5-7b-hf          (~7B,   ~7 GB fp16)

Output format (identical to 2-stage pipeline for fair comparison):
  {
    "image":            "filename.jpg",
    "objects_detected": [{"label": ..., "bounding_box": [...], "confidence": ...}],
    "possible_hazard":  "...",
    "scene_summary":    "...",
    "explanation":      "...",
    "confidence_score": 0.72,
    "clarifying_question": "...",   # only if confidence_score < 0.6
    "stage1_latency_s": null,       # N/A for single-model pipeline
    "stage2_latency_s": null,
    "pipeline_latency_s": ...,      # total inference time
    "model_size_mb":    ...
  }
"""

import os
import time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM, LlavaForConditionalGeneration

from utils import get_device, get_model_size_mb, parse_json_from_text

# ---------------------------------------------------------------------------
# Supported models
# ---------------------------------------------------------------------------

SUPPORTED_MODELS = {
    "phi35": "microsoft/Phi-3.5-vision-instruct",
    "llava":  "llava-hf/llava-1.5-7b-hf",
}

MAX_NEW_TOKENS = 768

# Clarifying question threshold — matches reasoner.py
CONFIDENCE_THRESHOLD = 0.6

# ---------------------------------------------------------------------------
# Unified prompt — instructs the VLM to handle detection + reasoning together
# ---------------------------------------------------------------------------

FULL_PIPELINE_PROMPT = """You are a safety intelligence assistant on a robot operating in a hazardous industrial environment.

Analyse this image and perform TWO tasks in a single response:

TASK 1 — Detect all hazardous objects, materials, or conditions visible:
  chemical spills, liquid on the ground, smeared surfaces, leaking containers,
  smoke, fire, gas clouds, damaged drums or pipes, workers, safety equipment.

TASK 2 — Assess the overall hazard:
  Identify the most critical hazard, summarise the scene, explain your reasoning,
  and estimate your confidence. If confidence is below 0.6, add a clarifying question.

Return ONLY a single valid JSON object — no markdown, no explanation:
{
  "objects_detected": [
    {"label": "chemical spill", "bounding_box": [x1, y1, x2, y2], "confidence": 0.82},
    {"label": "leaking drum",   "bounding_box": [x1, y1, x2, y2], "confidence": 0.75}
  ],
  "possible_hazard":   "chemical leak",
  "scene_summary":     "A liquid spill is visible near a drum with no containment barrier.",
  "explanation":       "The proximity of the spill to the drum suggests an active leak.",
  "confidence_score":  0.72,
  "clarifying_question": "Is the drum labelled as hazardous?"
}

Rules:
- bounding_box values are integer pixel coordinates [x1, y1, x2, y2]
- confidence per detection is a float between 0 and 1
- confidence_score is your overall scene-level certainty
- clarifying_question is ONLY included when confidence_score < 0.6
- Do NOT hallucinate objects not visible in the image"""


class VLMPipeline:
    """
    Full single-model pipeline using Phi-3.5-Vision or LLaVA-1.5.
    Replaces both HazardDetector (Stage 1) and SceneReasoner (Stage 2).

    Usage:
        pipeline = VLMPipeline("phi35")
        result = pipeline.run("dataset_test/1.png")
    """

    def __init__(self, model_key: str):
        if model_key not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model key '{model_key}'. Choose from: {list(SUPPORTED_MODELS)}")

        self.model_key = model_key
        self.model_id  = SUPPORTED_MODELS[model_key]
        self.device    = get_device()

        print(f"[VLM Pipeline] Loading {self.model_id} on device='{self.device}' ...")

        if model_key == "phi35":
            self._check_phi_platform()
            self._load_phi()
        else:
            self._load_llava()

        self.model.eval()
        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[VLM Pipeline] Ready. Model size: {self.model_size_mb:.1f} MB")

    def _check_phi_platform(self):
        """
        Phi-3.5-Vision requires flash_attention_2 (CUDA-only).
        Neither 'eager' nor 'sdpa' is supported by its custom model class.
        Raise a clear error on non-CUDA platforms rather than crashing mid-load.
        """
        import torch
        if not torch.cuda.is_available():
            raise EnvironmentError(
                "\n\nPhi-3.5-Vision requires flash_attention_2, which only works on CUDA GPUs.\n"
                "Your device is: '{}'\n\n"
                "Alternatives that run on Mac / CPU:\n"
                "  --pipeline llava          (LLaVA-1.5-7B, single-model pipeline)\n"
                "  --detector qwenvl         (Qwen2.5-VL-3B + Qwen2.5 reasoner)\n"
                "  --detector gdino          (Grounding DINO + Qwen2.5 reasoner, default)\n".format(self.device)
            )

    def _load_phi(self):
        """Load Phi-3.5-Vision with trust_remote_code for custom modelling."""
        from transformers import AutoConfig
        from transformers.cache_utils import DynamicCache

        # Phi-3.5's custom modeling code sets _attn_implementation="flash_attention_2"
        # internally, so passing attn_implementation="eager" to from_pretrained is not
        # enough — we must patch the config object before the model is instantiated.
        cfg = AutoConfig.from_pretrained(self.model_id, trust_remote_code=True)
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
            self.model_id, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            config=cfg,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map=self.device,
        )

    def _load_llava(self):
        """Load LLaVA-1.5 using its dedicated model class."""
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        # device_map="auto" lets transformers split the model across MPS + CPU
        # when the full 7B fp16 weight (~13 GB) exceeds available MPS memory.
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            low_cpu_mem_usage=True,
            device_map="auto",
        )

    def _build_inputs(self, image: Image.Image) -> dict:
        """
        Build model inputs with the correct prompt format for each model.

        Phi-3.5 uses <|image_1|> as image placeholder in a chat template.
        LLaVA-1.5 uses <image> in a "USER: ... ASSISTANT:" template.
        """
        if self.model_key == "phi35":
            messages = [{"role": "user", "content": f"<|image_1|>\n{FULL_PIPELINE_PROMPT}"}]
            prompt = self.processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            return self.processor(text=prompt, images=[image], return_tensors="pt")

        else:  # llava
            prompt = f"USER: <image>\n{FULL_PIPELINE_PROMPT}\nASSISTANT:"
            return self.processor(text=prompt, images=image, return_tensors="pt")

    def run(self, image_path: str) -> dict:
        """
        Run the full pipeline on a single image in one model call.

        Args:
            image_path: Path to the input image.

        Returns:
            Result dict with the same fields as the 2-stage pipeline output,
            plus pipeline_latency_s and model_size_mb instead of per-stage values.
        """
        image  = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size

        inputs = self._build_inputs(image).to(self.device)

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

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True)

        parsed = parse_json_from_text(raw_text)

        if parsed is None:
            print(f"[VLM Pipeline] Warning: could not parse JSON output.")
            parsed = {
                "objects_detected": [],
                "possible_hazard":  "unknown",
                "scene_summary":    raw_text,
                "explanation":      "JSON parsing failed — raw model output returned.",
                "confidence_score": 0.0,
                "clarifying_question": "Could you verify the scene manually?"
            }

        # Validate and clip bounding boxes
        detections = []
        for det in parsed.get("objects_detected", []):
            try:
                box = det.get("bounding_box", [])
                if len(box) != 4:
                    continue
                x1 = round(max(0, min(float(box[0]), img_w)))
                y1 = round(max(0, min(float(box[1]), img_h)))
                x2 = round(max(0, min(float(box[2]), img_w)))
                y2 = round(max(0, min(float(box[3]), img_h)))
                if x2 <= x1 or y2 <= y1:
                    continue
                detections.append({
                    "label":        str(det.get("label", "unknown")).strip(),
                    "bounding_box": [x1, y1, x2, y2],
                    "confidence":   round(float(det.get("confidence", 0.5)), 3)
                })
            except (TypeError, ValueError):
                continue

        result = {
            "image":              os.path.basename(image_path),
            "objects_detected":   detections,
            "possible_hazard":    parsed.get("possible_hazard", "unknown"),
            "scene_summary":      parsed.get("scene_summary", ""),
            "explanation":        parsed.get("explanation", ""),
            "confidence_score":   parsed.get("confidence_score", 0.0),
            # stage latencies are N/A — single model handles both stages
            "stage1_latency_s":   None,
            "stage2_latency_s":   None,
            "pipeline_latency_s": round(latency_s, 3),
            "model_size_mb":      round(self.model_size_mb, 1),
        }

        # Only include clarifying_question when confidence is low
        conf = result["confidence_score"]
        if isinstance(conf, (int, float)) and conf < CONFIDENCE_THRESHOLD:
            cq = parsed.get("clarifying_question")
            if cq:
                result["clarifying_question"] = cq

        return result
