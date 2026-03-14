# Hazardous Scene Analysis Pipeline

A two-stage AI pipeline that processes images of hazardous industrial scenes and returns structured JSON output to support a remote human operator.

**Stage 1 — Object Detection:** Grounding DINO Base detects hazard-relevant objects and returns bounding boxes, labels, and confidence scores.
**Stage 2 — LLM Reasoning:** Qwen2.5-1.5B-Instruct interprets the detections and produces a scene summary, hazard assessment, explanation, confidence score, and (when uncertain) a clarifying question for the operator.

---

## Quick Start

```bash
# 1. Clone and enter the repo
git clone <repo-url> && cd HCI

# 2. Create virtual environment and activate it
python3 -m venv venv && source venv/bin/activate   # macOS/Linux
# python -m venv venv && venv\Scripts\activate      # Windows

# 3. Install PyTorch (CPU/MPS — see Setup section for GPU)
pip install torch torchvision

# 4. Install all other dependencies
pip install -r requirements.txt

# 5. Download models (~2 GB, one-time)
python download_models.py

# 6. Run on the test dataset
python main.py --dataset dataset_test --visualize --no_show
```

Results are saved to `outputs/`. Annotated images saved as `outputs/*_viz.png`.

> **First run note:** Model download takes 5–10 minutes depending on your connection. Subsequent runs load from cache and start in seconds.

---

## Example Output

```json
{
  "image": "1.png",
  "objects_detected": [
    {"label": "liquid spill", "bounding_box": [120, 340, 480, 520], "confidence": 0.71},
    {"label": "chemical drum", "bounding_box": [200, 100, 390, 380], "confidence": 0.85}
  ],
  "possible_hazard": "chemical spill",
  "scene_summary": "A liquid spill is detected near a chemical drum with no visible containment barrier.",
  "explanation": "The proximity of the spill to the drum suggests an active leak. No safety measures are visible.",
  "confidence_score": 0.65,
  "clarifying_question": "Is the container labelled as hazardous?",
  "stage1_latency_s": 0.84,
  "stage2_latency_s": 4.21,
  "detector_size_mb": 341.0,
  "reasoner_size_mb": 1601.0
}
```

---

## Requirements

- Python 3.10 or higher
- 6 GB RAM minimum (8 GB+ recommended)
- Internet connection for first-time model download (~2 GB total)

---

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd HCI
```

### 2. Create and activate a virtual environment

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install PyTorch

Install PyTorch first, matching your hardware. Visit https://pytorch.org/get-started/locally/ for the exact command, or use one of the following:

**macOS (Apple Silicon / CPU)**
```bash
pip install torch torchvision
```

**Windows / Linux — CPU only**
```bash
pip install torch torchvision
```

**Windows / Linux — NVIDIA GPU (CUDA 12.1)**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Download models

Models are downloaded from Hugging Face and cached locally (~2 GB on first run).

```bash
python download_models.py
```

To see all available models (including alternatives):
```bash
python download_models.py --list
```

---

## Usage

### Run on a single image

```bash
python main.py --image dataset_test/1.png
```

### Run on all images in a directory

```bash
python main.py --dataset dataset_test
```

### Visualise results (bounding boxes + reasoning panel)

```bash
# Show window after each image
python main.py --dataset dataset_test --visualize

# Save annotated PNGs silently (no pop-up windows)
python main.py --dataset dataset_test --visualize --no_show
```

Annotated images are saved to `outputs/<image_stem>_viz.png`.

### Visualise from previously saved results

```bash
python visualize.py --output_dir outputs --dataset dataset_test --no_show
```

### Switch detector backend

```bash
# Default: Grounding DINO Base (fast, lightweight)
python main.py --dataset dataset_test --detector gdino

# Alternative: Qwen2.5-VL-3B (better on subtle hazards, ~3.6 GB fp16)
python main.py --dataset dataset_test --detector qwenvl
```

To use the VLM detector, first enable and download it:
```bash
# In download_models.py, set "enabled": True for Qwen/Qwen2.5-VL-3B-Instruct
python download_models.py --detector
```

### Evaluate against ground truth

```bash
python evaluate.py
```

Requires `dataset_test/groundtruth.json` and pipeline outputs in `outputs/`.

---

## Project Structure

```
├── main.py              # Pipeline entry point — single image or batch
├── detector.py          # Stage 1: Grounding DINO Base
├── detector_vl.py       # Stage 1 (alt): Qwen2.5-VL-3B-Instruct
├── reasoner.py          # Stage 2: Qwen2.5-1.5B-Instruct
├── utils.py             # Device selection, JSON parsing, helpers
├── visualize.py         # Bounding box + reasoning panel visualisation
├── evaluate.py          # Precision / recall / F1 against ground truth
├── download_models.py   # Pre-download and cache Hugging Face models
├── requirements.txt     # Python dependencies
├── dataset_test/        # Test images + groundtruth.json
└── outputs/             # JSON results and visualisation PNGs (gitignored)
```

---

## Configuration

All tuning knobs are at the top of each file — no config file needed.

| File | Parameter | Default | Effect |
|---|---|---|---|
| `detector.py` | `TEXT_THRESHOLD` | `0.25` | Prompt-region alignment strictness |
| `detector.py` | `CONFIDENCE_THRESHOLD` | `0.25` | Minimum box score |
| `detector.py` | `NMS_IOU_THRESHOLD` | `0.8` | Duplicate box suppression |
| `reasoner.py` | `MODEL_ID` | `Qwen2.5-1.5B-Instruct` | Swap to 0.5B (faster) or 3B (better) |
| `reasoner.py` | `MAX_NEW_TOKENS` | `256` | Cap on LLM output length |
| `reasoner.py` | `CONFIDENCE_THRESHOLD` | `0.6` | Threshold to trigger clarifying question |

---

## Device Support

The pipeline automatically selects the best available device:

| Hardware | Device used |
|---|---|
| Apple Silicon (M1/M2/M3) | MPS |
| NVIDIA GPU | CUDA |
| Any other | CPU |


,Grounding DINO Base,Kosmos-2,Qwen2.5-VL-3B
Size,~341 MB,~1.6 GB,~3.6 GB fp16
Approach,Prompt vocabulary matching,Generative captioning + grounding,Visual reasoning
Confidence scores,Yes,No (fixed 0.75),Yes (estimated)
Prompt engineering,Required,Not required,Not required
