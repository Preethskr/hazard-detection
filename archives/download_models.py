"""
download_models.py — Pre-download and cache all pipeline models
----------------------------------------------------------------
Run this once before using main.py to avoid download delays during inference.
Models are cached in ~/.cache/huggingface/hub/ and reused automatically.

To swap in a different model, add or replace entries in DETECTOR_MODELS
or REASONER_MODELS below, then re-run this script.

Usage:
    python download_models.py                  # downloads all models in the lists
    python download_models.py --list           # print available models and exit
    python download_models.py --detector       # download detector model(s) only
    python download_models.py --reasoner       # download reasoner model(s) only
"""

import argparse
import time
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    AutoTokenizer,
    AutoModelForCausalLM,
    Kosmos2ForConditionalGeneration,
    Owlv2Processor,
    Owlv2ForObjectDetection,
    LlavaForConditionalGeneration,
)

# ---------------------------------------------------------------------------
# Model registry — add alternative models here to experiment with them.
# Set "enabled": True for models you want downloaded by default.
# ---------------------------------------------------------------------------

DETECTOR_MODELS = [
    {
        "name": "IDEA-Research/grounding-dino-tiny",
        "description": "Grounding DINO Tiny — lightweight option (~172 MB). "
                       "Faster but lower recall on subtle hazards.",
        "enabled": False,
        "loader": "zero_shot_od",
    },
    {
        "name": "IDEA-Research/grounding-dino-base",
        "description": "Grounding DINO Base — default detector (~341 MB). "
                       "Better recall on subtle hazards; used by detector.py.",
        "enabled": True,
        "loader": "zero_shot_od",
    },
    {
        "name": "Qwen/Qwen2.5-VL-3B-Instruct",
        "description": "Qwen2.5-VL 3B — VLM detector (~3.6 GB fp16). "
                       "Detects subtle hazards without prompt engineering. "
                       "Use with --detector qwenvl in main.py.",
        "enabled": False,
        "loader": "causal_lm",
    },
    {
        "name": "microsoft/kosmos-2-patch14-224",
        "description": "Kosmos-2 — generative grounding model (~1.6 GB). "
                       "Generates a caption and grounds entities as bounding boxes. "
                       "Use with --detector kosmos2 in main.py.",
        "enabled": False,
        "loader": "vision2seq",
    },
    {
        "name": "google/owlv2-base-patch16-ensemble",
        "description": "OWLv2 Base — prompt-based zero-shot detector (~340 MB). "
                       "Direct architectural comparison to Grounding DINO. "
                       "Use with --detector owlv2 in main.py.",
        "enabled": False,
        "loader": "owlv2",
    },
    {
        "name": "microsoft/Florence-2-base",
        "description": "Florence-2 Base — unified vision model (~232 MB). "
                       "Uses task tokens for open-vocabulary detection. "
                       "Use with --detector florence in main.py.",
        "enabled": False,
        "loader": "florence",
    },
    {
        "name": "microsoft/Phi-3.5-vision-instruct",
        "description": "Phi-3.5-Vision (~4.2B, ~4.2 GB fp16). "
                       "Compact instruction-following VLM. "
                       "Use with --detector phi35 in main.py.",
        "enabled": False,
        "loader": "causal_lm_remote",
    },
    {
        "name": "llava-hf/llava-1.5-7b-hf",
        "description": "LLaVA-1.5 7B (~7 GB fp16). "
                       "Large open VLM benchmark model. "
                       "Use with --detector llava in main.py.",
        "enabled": False,
        "loader": "llava",
    },
]

REASONER_MODELS = [
    {
        "name": "Qwen/Qwen2.5-1.5B-Instruct",
        "description": "Qwen2.5 1.5B Instruct — default reasoner (~3.1 GB fp32 / ~1.6 GB fp16).",
        "enabled": True,
        "loader": "causal_lm",
    },
    {
        "name": "Qwen/Qwen2.5-0.5B-Instruct",
        "description": "Qwen2.5 0.5B Instruct — smallest option (~1 GB). "
                       "Faster but less reliable JSON formatting.",
        "enabled": False,
        "loader": "causal_lm",
    },
    {
        "name": "Qwen/Qwen2.5-3B-Instruct",
        "description": "Qwen2.5 3B Instruct — stronger reasoning (~6 GB fp32). "
                       "Good upgrade if 1.5B misses hazards.",
        "enabled": False,
        "loader": "causal_lm",
    },
    {
        "name": "microsoft/phi-2",
        "description": "Phi-2 2.7B — Microsoft's compact LLM, alternative to Qwen.",
        "enabled": False,
        "loader": "causal_lm",
    },
]


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def download_zero_shot_od(model_id: str):
    """Download processor + weights for a zero-shot object detection model."""
    print(f"  Downloading processor ...")
    AutoProcessor.from_pretrained(model_id)
    print(f"  Downloading model weights ...")
    AutoModelForZeroShotObjectDetection.from_pretrained(model_id)


def download_causal_lm(model_id: str):
    """Download tokenizer + weights for a causal language model."""
    print(f"  Downloading tokenizer ...")
    AutoTokenizer.from_pretrained(model_id)
    print(f"  Downloading model weights ...")
    AutoModelForCausalLM.from_pretrained(model_id)


def download_vision2seq(model_id: str):
    """Download processor + weights for Kosmos-2."""
    print(f"  Downloading processor ...")
    AutoProcessor.from_pretrained(model_id)
    print(f"  Downloading model weights ...")
    Kosmos2ForConditionalGeneration.from_pretrained(model_id)


def download_owlv2(model_id: str):
    """Download processor + weights for OWLv2."""
    print(f"  Downloading processor ...")
    Owlv2Processor.from_pretrained(model_id)
    print(f"  Downloading model weights ...")
    Owlv2ForObjectDetection.from_pretrained(model_id)


def download_florence(model_id: str):
    """Download processor + weights for Florence-2 (requires trust_remote_code)."""
    print(f"  Downloading processor ...")
    AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    print(f"  Downloading model weights ...")
    AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)


def download_causal_lm_remote(model_id: str):
    """Download tokenizer + weights for models requiring trust_remote_code (e.g. Phi-3.5)."""
    print(f"  Downloading tokenizer ...")
    AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    print(f"  Downloading model weights ...")
    AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)


def download_llava(model_id: str):
    """Download processor + weights for LLaVA."""
    print(f"  Downloading processor ...")
    AutoProcessor.from_pretrained(model_id)
    print(f"  Downloading model weights ...")
    LlavaForConditionalGeneration.from_pretrained(model_id)


LOADER_FN = {
    "zero_shot_od":      download_zero_shot_od,
    "causal_lm":         download_causal_lm,
    "vision2seq":        download_vision2seq,
    "owlv2":             download_owlv2,
    "florence":          download_florence,
    "causal_lm_remote":  download_causal_lm_remote,
    "llava":             download_llava,
}


def download_model(entry: dict):
    """Download a single model entry, reporting time taken."""
    model_id = entry["name"]
    print(f"\n[+] {model_id}")
    print(f"    {entry['description']}")
    start = time.perf_counter()
    try:
        LOADER_FN[entry["loader"]](model_id)
        elapsed = time.perf_counter() - start
        print(f"    Done in {elapsed:.1f}s — cached to ~/.cache/huggingface/hub/")
    except Exception as e:
        print(f"    ERROR: {e}")


def print_model_list():
    """Print all registered models with their enabled status."""
    print("\n=== Detector models ===")
    for m in DETECTOR_MODELS:
        status = "ON " if m["enabled"] else "off"
        print(f"  [{status}]  {m['name']}")
        print(f"         {m['description']}")

    print("\n=== Reasoner models ===")
    for m in REASONER_MODELS:
        status = "ON " if m["enabled"] else "off"
        print(f"  [{status}]  {m['name']}")
        print(f"         {m['description']}")

    print("\nTo enable a model, set  \"enabled\": True  in download_models.py.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Pre-download Hugging Face models for the hazard analysis pipeline."
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all registered models and their enabled status, then exit."
    )
    parser.add_argument(
        "--detector", action="store_true",
        help="Download enabled detector model(s) only."
    )
    parser.add_argument(
        "--reasoner", action="store_true",
        help="Download enabled reasoner model(s) only."
    )
    args = parser.parse_args()

    if args.list:
        print_model_list()
        return

    # Default: download both unless a specific flag is passed
    download_detectors = args.detector or (not args.detector and not args.reasoner)
    download_reasoners = args.reasoner or (not args.detector and not args.reasoner)

    print("=" * 60)
    print("Hazard Pipeline — Model Downloader")
    print("Models are cached and reused on subsequent runs.")
    print("=" * 60)

    if download_detectors:
        print("\n--- Detector models ---")
        enabled = [m for m in DETECTOR_MODELS if m["enabled"]]
        if not enabled:
            print("  No detector models enabled.")
        for entry in enabled:
            download_model(entry)

    if download_reasoners:
        print("\n--- Reasoner models ---")
        enabled = [m for m in REASONER_MODELS if m["enabled"]]
        if not enabled:
            print("  No reasoner models enabled.")
        for entry in enabled:
            download_model(entry)

    print("\n" + "=" * 60)
    print("All enabled models downloaded. You're ready to run:")
    print("  python main.py --dataset dataset_test")
    print("=" * 60)


if __name__ == "__main__":
    main()
