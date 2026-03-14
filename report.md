 # Hazardous Scene Analysis Pipeline — Report

  ---

  ## 1. System Architecture

  ### Pipeline Overview

  ┌─────────────────────────────────────────────────────────────────┐
  │                        INPUT IMAGE                              │
  │                  (robot camera capture)                         │
  └────────────────────────────┬────────────────────────────────────┘
                               │
                               ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │              STAGE 1 — Object Detection                         │
  │                                                                 │
  │   Model  : Grounding DINO Base                                  │
  │   Input  : Image + text prompts (hazard vocabulary)             │
  │   Output : Bounding boxes, labels, confidence scores            │
  │                                                                 │
  │   "liquid spill . smoke . fire . chemical stain . leak ..."     │
  └────────────────────────────┬────────────────────────────────────┘
                               │
                               │  [label, bounding_box, confidence]
                               │
                               ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │              STAGE 2 — LLM Reasoning                            │
  │                                                                 │
  │   Model  : Qwen2.5-1.5B-Instruct                                │
  │   Input  : Detected objects formatted as structured text        │
  │   Output : Hazard assessment as JSON                            │
  │                                                                 │
  │   possible_hazard · scene_summary · explanation                 │
  │   confidence_score · clarifying_question (if uncertain)         │
  └────────────────────────────┬────────────────────────────────────┘
                               │
                               ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                     STRUCTURED JSON OUTPUT                      │
  │              → saved to outputs/ · visualised as PNG            │
  └─────────────────────────────────────────────────────────────────┘

  ### Model Choices and Trade-offs

  **Stage 1 — Grounding DINO Base**
  An open-vocabulary, text-guided detector that matches image regions to text token embeddings using cross-attention. Requires no fine-tuning. The Base variant (~341 MB) was
  selected over Tiny (~172 MB) after empirical testing showed meaningfully better recall on subtle hazards such as liquid smears and coloured chemical spills, while remaining
  lightweight enough for edge deployment.

  **Stage 2 — Qwen2.5-1.5B-Instruct**
  A small instruction-tuned language model that takes the detected objects as structured text and returns a hazard assessment. Chosen for its small footprint (~1.6 GB fp16),
  reliable JSON instruction-following, and compatibility with CPU, CUDA, and Apple MPS.

  **Alternative detector — Qwen2.5-VL-3B-Instruct** (`--detector qwenvl`)
  A vision-language model that takes the image directly, requiring no text prompt engineering. Handles visually ambiguous hazards better than GDINO but is approximately 10× larger
  (~3.6 GB fp16). Implemented as a switchable alternative for comparison.

  **Key trade-offs considered**

  | Design decision | Chosen approach | Alternative considered |
  |---|---|---|
  | Detection method | Text-prompt based (GDINO) | Fine-tuned YOLO / VLM |
  | Reasoning model size | 1.5B (lightweight) | 3B–7B (stronger reasoning) |
  | Pipeline stages | 2-stage (modular) | Single multimodal model |
  | Framework | HuggingFace transformers only | Ollama / proprietary APIs |

  ---

  ## 2. Model Sizes and Latency

  *Replace values with numbers from your actual run.*

  | Stage | Model | Size | Avg Latency |
  |---|---|---|---|
  | Stage 1 — Detection | Grounding DINO Base | 341 MB | X.Xs |
  | Stage 2 — Reasoning | Qwen2.5-1.5B-Instruct | ~1,600 MB (fp16) | X.Xs |
  | **Total pipeline** | | **~1,941 MB** | **X.Xs** |

  Latency was measured per-stage using `time.perf_counter()`, excluding model load time. Measurements taken on [your hardware]. Stage 2 latency was reduced by halving
  `MAX_NEW_TOKENS` from 512 to 256, as JSON responses for this task are typically 80–150 tokens.

  ---

  ## 3. Failure Cases

  ### Case 1 — Visually Ambiguous Ground-Level Hazards

  Images containing chemicals smeared thinly across a floor, or viscous liquid pooled without a clear boundary, were consistently missed or misclassified. The root cause is
  architectural: Grounding DINO matches image regions to text token embeddings. Thin smears and irregular pools produce weak, diffuse visual features that do not strongly activate
  any single text prompt regardless of vocabulary tuning.

  **Suggested improvement:** Replace Stage 1 with a vision-language model (e.g. Qwen2.5-VL-3B) that reasons visually about the scene rather than matching prompts. Alternatively,
  fine-tune a YOLO model on a small labelled dataset of industrial spill images.

  ### Case 2 — Prompt Sensitivity and Vocabulary Fragility

  Detection quality was found to be sensitive to the exact set of text prompts. Removing even semantically redundant terms (e.g. "gas cloud" while retaining "gas") degraded
  detection of unrelated categories. This occurs because Grounding DINO attends to all prompt tokens simultaneously — a sparser vocabulary shifts cross-attention weight
  distributions in unpredictable ways. A double space introduced accidentally at a string boundary also caused a tokenisation fault that silently degraded detection quality.

  **Suggested improvement:** Move away from prompt-based detection for production use. Freeze the prompt vocabulary and treat it as a versioned artefact. Longer term, replace with a
   fine-tuned or VLM-based detector to remove this fragility entirely.

  ### Prompt Selection and Parameter Tuning

  Grounding DINO's behaviour is governed by three tunable parameters: `TEXT_THRESHOLD` (how strictly a region must match a prompt token), `CONFIDENCE_THRESHOLD` (minimum box score),
   and `NMS_IOU_THRESHOLD` (overlap ratio for suppressing duplicate boxes). These required iterative empirical tuning — there is no principled method for selecting them, and any
  change to the prompt vocabulary requires re-validation. This is a practical limitation for production deployment.

  ---

  ## 4. Example Outputs

  *Insert screenshots of `outputs/*_viz.png` here.*

  Each visualisation shows:
  - **Left panel:** original image with bounding boxes, object labels, and confidence scores
  - **Right panel:** LLM hazard assessment — possible hazard, scene summary, explanation, confidence bar, and clarifying question (when confidence < 0.6)

  ---

  ## 5. 12–18 Month Project Scope

  The immediate prototype demonstrates that a two-stage perception-reasoning pipeline can generate useful hazard assessments from still images. Scaling this into a deployable
  human-robot interaction system would require the following phases.

  **Months 1–4 — Perception foundation.** Curate and label a domain-specific dataset of industrial hazard images, fine-tune the detector on it, and replace the prompt-based approach
   with a trained model to eliminate vocabulary sensitivity. Establish evaluation benchmarks for detection and reasoning quality.

  **Months 4–8 — Video and robot integration.** Extend the system from single images to video streams, adding temporal context — tracking objects across frames, detecting state
  changes (a drum that begins leaking), and suppressing duplicate alerts. Integrate with a robot middleware stack (e.g. ROS2) and test on real or simulated hardware. Target:
  end-to-end pipeline running at >2 FPS on robot hardware.

  **Months 8–14 — Human-robot interaction layer.** Design the operator interface, define escalation protocols (when the system asks a clarifying question vs. acts autonomously), and
   run user studies with realistic operators to evaluate decision quality and response time. Introduce active learning — operator corrections feed back into model improvement. Key
  milestone: operator study showing measurable improvement in hazard identification accuracy vs. unaided baseline.

  **Months 14–18 — Deployment robustness.** Adversarial and edge-case testing, latency optimisation for edge hardware, safety certification considerations, and a controlled field
  evaluation in a representative environment.

  **Key milestones:** detection F1 > 0.85 on domain dataset by month 4 · end-to-end pipeline at >2 FPS on robot hardware by month 8 · positive operator study results by month 14.