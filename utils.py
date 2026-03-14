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


def format_detections_for_prompt(detections):
    """
    Convert the list of detection dicts from Stage 1 into a structured
    plain-text block that can be embedded in the Stage 2 LLM user prompt.

    Example output line:
      - chemical drum (confidence: 0.82, bounding_box: [x1=120, y1=45, x2=310, y2=290])
    """
    if not detections:
        return "No objects detected with sufficient confidence."

    lines = []
    for d in detections:
        x1, y1, x2, y2 = d["bounding_box"]
        lines.append(
            f"- {d['label']} (confidence: {d['confidence']:.2f}, "
            f"bounding_box: [x1={x1:.0f}, y1={y1:.0f}, x2={x2:.0f}, y2={y2:.0f}])"
        )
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
