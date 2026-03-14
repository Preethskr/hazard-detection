"""
reasoner.py — Stage 2: LLM Scene Reasoning
--------------------------------------------
Uses Qwen2.5-1.5B-Instruct (Qwen/Qwen2.5-1.5B-Instruct) from Hugging Face
to interpret the detected objects and produce a structured hazard assessment.

Why Qwen2.5-1.5B-Instruct?
  - Small footprint (~3 GB in float32, ~1.5 GB in float16) suitable for
    edge / onboard deployment.
  - Instruction-tuned: follows the system prompt reliably and returns
    well-formed JSON without extra scaffolding.
  - Runs well on CPU, CUDA, and Apple MPS.

Pipeline role:
  Detections (text) → [SceneReasoner.reason()] → structured JSON dict
  Fields produced:
    possible_hazard      – concise hazard label
    scene_summary        – 1-2 sentence scene description
    explanation          – operator-facing reasoning
    confidence_score     – float [0, 1]
    clarifying_question  – only present when confidence_score < CONFIDENCE_THRESHOLD
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import get_device, get_model_size_mb, format_detections_for_prompt, parse_json_from_text

# Hugging Face model identifier
# Swap to a smaller model to reduce latency. Options (also listed in download_models.py):
#   "Qwen/Qwen2.5-0.5B-Instruct"  — fastest (~1 GB),  may be less reliable on JSON format
#   "Qwen/Qwen2.5-1.5B-Instruct"  — balanced (default)
#   "Qwen/Qwen2.5-3B-Instruct"    — best reasoning, slowest
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

# When the model's own confidence_score is below this value, a clarifying
# question is expected in the response. Empirically set to 0.6.
CONFIDENCE_THRESHOLD = 0.6

# Maximum new tokens to generate.
# JSON responses for this task are typically 80–150 tokens.
# Reduced from 512 → 256 to cut generation time roughly in half on CPU/MPS.
MAX_NEW_TOKENS = 256

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a safety intelligence assistant supporting a remote \
human operator controlling a robot in a hazardous industrial environment.

Your job is to analyze detected objects in the scene and help \
the operator make fast, accurate decisions.

Always:
- Be concise and precise
- Flag life-threatening hazards first
- Express uncertainty clearly
- Suggest what the operator should look for if unsure

Never:
- Hallucinate objects not detected
- Express false confidence
- Use casual language

Return your response strictly as JSON with these fields:
- possible_hazard
- scene_summary
- explanation
- confidence_score (float between 0 and 1)
- clarifying_question (only if confidence_score is below """ + str(CONFIDENCE_THRESHOLD) + ")"

USER_PROMPT_TEMPLATE = """Detected objects in the scene:
{detected_objects_list}

Based on these detections, generate a scene summary, \
identify possible hazards, explain your reasoning, \
and estimate overall confidence.
If confidence is low, generate a clarifying question \
for the human operator.
Return response as JSON.



"""


class SceneReasoner:
    """
    Wraps Qwen2.5-1.5B-Instruct for hazard scene reasoning.

    Usage:
        reasoner = SceneReasoner()                     # loads model once
        result, latency = reasoner.reason(detections)  # returns dict + seconds
    """

    def __init__(self):
        self.device = get_device()
        print(f"[Reasoner] Loading {MODEL_ID} on device='{self.device}' ...")

        # Tokenizer handles chat-template formatting (system + user turns)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        # Load in float16 to halve memory; fall back to float32 on CPU
        # (MPS and CUDA both support float16 efficiently)
        torch_dtype = torch.float16 if self.device != "cpu" else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch_dtype,
            device_map=self.device,  # handles placement automatically
            low_cpu_mem_usage=True   # load weights directly to target device,
                                     # avoids a full float32 copy in CPU RAM first
        )
        self.model.eval()

        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[Reasoner] Ready. Model size: {self.model_size_mb:.1f} MB")

    def reason(self, detections: list[dict]) -> tuple[dict, float]:
        """
        Generate a structured hazard assessment from Stage 1 detections.

        Args:
            detections: List of detection dicts from HazardDetector.detect().
                        Each dict has 'label', 'bounding_box', 'confidence'.

        Returns:
            result:    Parsed JSON dict with hazard assessment fields.
                       On parse failure, returns a fallback dict with raw text.
            latency_s: LLM inference time in seconds.
        """
        # Format detections into a readable text block for the prompt
        objects_text = format_detections_for_prompt(detections)
        user_message = USER_PROMPT_TEMPLATE.format(detected_objects_list=objects_text)

        # Build the chat message list and apply Qwen's chat template
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True  # appends the assistant turn prefix
        )

        # Tokenise the formatted prompt
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)

        # --- Timed generation ---
        start = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,          # greedy decoding — deterministic and faster
                                          # than sampling (no random draws per token)
                temperature=None,         # unused when do_sample=False
                top_p=None,               # unused when do_sample=False
                use_cache=True,           # KV-cache reuses attention states across
                                          # tokens — significant speedup on long outputs
                pad_token_id=self.tokenizer.eos_token_id
            )
        latency_s = time.perf_counter() - start

        # Decode only the newly generated tokens (exclude the input prompt)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Parse JSON from the LLM output
        result = parse_json_from_text(raw_text)

        if result is None:
            # Graceful fallback: return the raw text so the pipeline doesn't crash
            print("[Reasoner] Warning: could not parse JSON from model output.")
            result = {
                "possible_hazard": "unknown",
                "scene_summary": raw_text,
                "explanation": "JSON parsing failed — raw model output returned.",
                "confidence_score": 0.0,
                "clarifying_question": "Could you verify the scene manually?"
            }

        return result, latency_s
