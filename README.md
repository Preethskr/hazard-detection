# Hazardous Scene Analysis Pipeline

A two-stage AI pipeline that processes images of hazardous industrial scenes and returns structured JSON output to support a remote human operator controlling a robot.

**Stage 1 — Object Detection:** Detects hazard-relevant objects and returns bounding boxes, labels, and confidence scores.
**Stage 2 — LLM Reasoning:** Interprets the detections and produces a hazard assessment, explanation, confidence score, and (when uncertain) a clarifying question for the operator.

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd HCI

# 2. Create virtual environment
python3 -m venv venv && source venv/bin/activate   # macOS / Linux
# python -m venv venv && venv\Scripts\activate      # Windows

# 3. Install PyTorch — match your hardware
pip install torch torchvision                                              # macOS / CPU
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # CUDA

# 4. Install dependencies
pip install -r requirements.txt

# 5. Run on the test dataset
python main.py --dataset dataset_test --visualize --no_show
```

> **First run:** Models are downloaded automatically from Hugging Face (~3 GB total, one-time). Subsequent runs load from cache.

Results saved to `outputs/`. Annotated images saved as `outputs/*_viz.png`.

---

## Example Output

```json
{
  "image": "1.png",
  "hazards_detected": ["chemical spill", "smoke"],
  "objects_present": ["barrel"],
  "spatial_relationships": ["chemical spill is near (below) barrel"],
  "possible_hazard": "chemical spill",
  "explanation": "A liquid spill is visible near a barrel, suggesting an active or recent leak with no visible containment.",
  "detection_confidence": 0.85,
  "reasoning_confidence": 0.72,
  "confidence": 0.79,
  "clarifying_question": "Is the barrel damaged or showing signs of leaking?"
}
```

---

## Usage

### Single image
```bash
python main.py --image dataset_test/1.png
```

### Batch — all images in a directory
```bash
python main.py --dataset dataset_test
```

### With visualisation
```bash
# Save annotated PNGs silently
python main.py --dataset dataset_test --visualize --no_show

# Show window after each image
python main.py --dataset dataset_test --visualize
```

### Switch detector
```bash
# Grounding DINO Base (default)
python main.py --dataset dataset_test --detector gdino

# OWLv2 Base
python main.py --dataset dataset_test --detector owlv2
```

---

## Project Structure

```
├── main.py              # Pipeline entry point
├── detector.py          # Stage 1: Grounding DINO Base
├── detector_owlv2.py    # Stage 1 (alt): OWLv2 Base
├── reasoner.py          # Stage 2: Qwen2.5-1.5B-Instruct
├── utils.py             # Shared utilities
├── visualize.py         # Bounding box + reasoning panel visualisation
├── requirements.txt     # Python dependencies
├── dataset_test/        # Test images
└── outputs/             # JSON results and visualisation PNGs
```

---

## Configuration

All tuning parameters are at the top of each file — no config file needed.

| File | Parameter | Default | Effect |
|---|---|---|---|
| `detector.py` | `TEXT_THRESHOLD` | `0.25` | Prompt-region alignment strictness |
| `detector.py` | `CONFIDENCE_THRESHOLD` | `0.25` | Minimum detection score |
| `detector.py` | `NMS_IOU_THRESHOLD` | `0.8` | Duplicate box suppression |
| `reasoner.py` | `MAX_NEW_TOKENS` | `256` | Cap on LLM output length |
| `reasoner.py` | `CONFIDENCE_THRESHOLD` | `0.6` | Threshold to trigger clarifying question |

---

## Device Support

The pipeline automatically selects the best available device — no configuration needed.

| Hardware | Device |
|---|---|
| Apple Silicon (M1/M2/M3) | MPS |
| NVIDIA GPU | CUDA |
| CPU fallback | CPU |
