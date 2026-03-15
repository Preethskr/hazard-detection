# Hazardous Scene Analysis Pipeline

**Requires Python 3.9+ — 8 GB RAM minimum, 16 GB recommended**

A two-stage AI pipeline that processes images of hazardous industrial scenes and returns structured JSON output to support a remote human operator controlling a robot.

**Stage 1 — Object Detection:** Detects hazard-relevant objects and returns bounding boxes, labels, and confidence scores.
**Stage 2 — LLM Reasoning:** Interprets the detections and produces a hazard assessment, explanation, confidence score, and (when uncertain) a clarifying question for the operator.

---

## Quick Start

**macOS / Linux**
```bash
# 1. Clone the repository
git clone <repo-url>
"cd into the project repo"

# 2. Create virtual environment
python3 -m venv venv && source venv/bin/activate

# 2. Install PyTorch — pick one
pip install torch torchvision                             # macOS (MPS) / CPU

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run on the test dataset
python main.py --dataset dataset_test --visualize --no_show
```

**Windows** (PowerShell)
```powershell
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate
chcp 65001

# 2. Install PyTorch — get the exact command for your CUDA version at:
#    https://pytorch.org/get-started/locally/
#    Example (CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run on the test dataset
python main.py --dataset dataset_test --visualize --no_show
```

> Models download automatically on first run (~3 GB, one-time). Results save to `outputs/`.


---

<details>
<summary><strong>Example Output</strong></summary>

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

</details>

<details>
<summary><strong>Usage</strong></summary>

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

### Create ground truth annotations
```bash
python create_groundtruth.py           # annotate new images
python create_groundtruth.py --edit    # re-annotate / edit existing entries
```

### Evaluate against ground truth
```bash
python evaluate.py
```

### Switch detector
```bash
# OWLv2 Base (default)
python main.py --dataset dataset_test --detector owlv2

# Grounding DINO Base
python main.py --dataset dataset_test --detector gdino
```

</details>

---

## Project Structure

```
├── main.py              # Pipeline entry point
├── detector.py          # Stage 1: Grounding DINO Base
├── detector_owlv2.py    # Stage 1 (alt): OWLv2 Base
├── reasoner.py          # Stage 2: Qwen2.5-1.5B-Instruct
├── utils.py             # Shared utilities
├── visualize.py         # Bounding box + reasoning panel visualisation
├── evaluate.py          # Score pipeline outputs against ground truth
├── create_groundtruth.py # Interactive ground truth annotator
├── requirements.txt     # Python dependencies
├── dataset_test/        # Test images + groundtruth.json
└── outputs/             # JSON results and visualisation PNGs
```

---

## Configuration

All tuning parameters are at the top of each file — no config file needed.

| File | Parameter | Default | Effect |
|---|---|---|---|
| `detector.py` (gdino) | `TEXT_THRESHOLD` | `0.25` | Prompt-region alignment strictness |
| `detector.py` (gdino) | `CONFIDENCE_THRESHOLD` | `0.25` | Minimum detection score |
| `detector.py` (gdino) | `NMS_IOU_THRESHOLD` | `0.8` | Duplicate box suppression |
| `detector_owlv2.py` (default) | `CONFIDENCE_THRESHOLD` | `0.30` | Minimum detection score |
| `reasoner.py` | `MAX_NEW_TOKENS` | `256` | Cap on LLM output length |
| `reasoner.py` | `CONFIDENCE_THRESHOLD` | `0.6` | Below this threshold → clarifying question added |

---

## Device Support

The pipeline automatically selects the best available device — no configuration needed.

| Hardware | Device |
|---|---|
| Apple Silicon (M1/M2/M3) | MPS |
| NVIDIA GPU | CUDA |
| CPU fallback | CPU |
