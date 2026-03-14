"""
detector_owlv2.py — Stage 1 (Alternative): OWLv2 Object Detection
-------------------------------------------------------------------
Uses Google's OWLv2 (google/owlv2-base-patch16-ensemble) as a drop-in
replacement for Grounding DINO.

How OWLv2 compares to Grounding DINO:
  - Same paradigm: text-prompt guided, zero-shot open-vocabulary detection.
  - Different architecture: OWLv2 is built on a Vision Transformer (ViT) with
    CLIP-style contrastive training, while GDINO uses a BERT-based text encoder
    fused with Swin Transformer image features.
  - OWLv2 tends to have higher precision on well-described objects; GDINO
    has broader vocabulary generalisation.
  - Both require the same prompt engineering discipline.

Model size: ~340 MB (base-patch16-ensemble)

Pipeline role (identical interface to detector.py):
  Image → [OWLv2Detector.detect()] → list of {label, bounding_box, confidence}
"""

import time
import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from utils import get_device, get_model_size_mb

MODEL_ID = "google/owlv2-base-patch16-ensemble"

# OWLv2 takes queries as a flat list (one per image in batch).
# Same vocabulary as GDINO for a direct apples-to-apples comparison.
TEXT_QUERIES = [
    "liquid spill", "chemical spill", "puddle", "smear", "leak",
    "fire", "smoke", "grey smoke", "chemical stain", "chemical residue",
    "oil pool", "explosion", "chemical fog", "fog", "gas cloud", "haze",
    "white smoke", "barrel", "chemical drum", "pipe", "tank"
]

# Minimum score threshold for accepting a detection
CONFIDENCE_THRESHOLD = 0.30


class OWLv2Detector:
    """
    Wraps OWLv2 for prompt-based zero-shot hazard detection.
    Direct architectural comparison to Grounding DINO.

    Usage:
        detector = OWLv2Detector()
        detections, latency = detector.detect("path/to/image.jpg")
    """

    def __init__(self):
        self.device = get_device()
        print(f"[OWLv2] Loading {MODEL_ID} on device='{self.device}' ...")

        self.processor = Owlv2Processor.from_pretrained(MODEL_ID)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID)

        try:
            self.model = self.model.to(self.device)
        except Exception:
            print(f"[OWLv2] Warning: falling back to CPU.")
            self.device = "cpu"
            self.model = self.model.to("cpu")

        self.model.eval()
        self.model_size_mb = get_model_size_mb(self.model)
        print(f"[OWLv2] Ready. Model size: {self.model_size_mb:.1f} MB")
        print(f"  {'─'*56}")
        print(f"  Hyperparameters:")
        print(f"    CONFIDENCE_THRESHOLD: {CONFIDENCE_THRESHOLD}")
        print(f"  Text Queries:")
        for q in TEXT_QUERIES:
            print(f"    · {q}")
        print(f"  {'─'*56}")

    def detect(self, image_path: str) -> tuple[list[dict], float]:
        """
        Run OWLv2 detection on a single image.

        OWLv2 processor expects queries as a list of lists (one list per image
        in the batch). We wrap TEXT_QUERIES in an outer list for single-image
        inference. Post-processing returns pixel-coordinate bounding boxes
        when target_sizes is provided.

        Args:
            image_path: Path to the input image.

        Returns:
            detections: List of dicts with label, bounding_box, confidence.
            latency_s:  Inference time in seconds.
        """
        image = Image.open(image_path).convert("RGB")

        # OWLv2 expects [[query1, query2, ...]] — list of query lists, one per image
        inputs = self.processor(
            text=[TEXT_QUERIES],
            images=image,
            return_tensors="pt"
        ).to(self.device)

        start = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(**inputs)
        latency_s = time.perf_counter() - start

        # post_process_grounded_object_detection converts boxes to pixel coords
        # and filters by score threshold
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=CONFIDENCE_THRESHOLD,
            target_sizes=torch.tensor([image.size[::-1]])  # (height, width)
        )

        detections = []
        if results:
            for box, score, label_idx in zip(
                results[0]["boxes"],
                results[0]["scores"],
                results[0]["labels"]
            ):
                detections.append({
                    "label":        TEXT_QUERIES[label_idx.item()],
                    "bounding_box": [round(v, 1) for v in box.tolist()],
                    "confidence":   round(score.item(), 3)
                })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections, latency_s
