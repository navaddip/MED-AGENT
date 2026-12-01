# MedAgent Presentation Slide Outline (`PRESENTATION_OUTLINE.md`)

> **Target Audience**: Research/engineering review, capstone evaluation, or medical AI safety audit. Every figure referenced below traces directly to repo outputs (`outputs/validation/`, `outputs/rag_quality/`, `outputs/robustness/`, `docs/INTEGRATION_RESULTS.md`).

---

## Slide 1 — Title & Motivation
- **Title**: *MedAgent: Explainable Chest Radiograph Screening & Evidence-Grounded Local RAG*
- **Subtitle**: Strictly Separated Multimodal Research Prototype (`DenseNet121 + Grad-CAM / Grad-CAM++ + FastEmbed + Ollama llama3.2:3b`)
- **Key Positioning**: Research & educational decision-support exploration — **NOT a clinical diagnosis or medical device**.

## Slide 2 — Problem Statement & Safety Design Principle
- **Challenge**: Deep X-ray classifiers produce opaque scores; general LLMs hallucinate clinical claims or leak unverified training text.
- **Architectural Rule**: Keep three evidence channels visibly and structurally separate in both API schemas and UI:
  1. Uncalibrated DenseNet121 screening probabilities vs locked validation cutoffs
  2. Coarse Grad-CAM / Grad-CAM++ spatial gradients (`model.features.denseblock4`)
  3. Verbatim MedlinePlus passages cited cleanly as `[S1..Sk]`

## Slide 3 — Data Splits & Vision Preprocessing Parity
- **NIH ChestX-ray14 Zero-Overlap Patient Splits** (Notebook 11):
  - Train: `78,566` | Validation: `16,106` | Test: `17,448` (`0` patient leakage)
- **Single Shared Inference Transform**:
  - `Grayscale('L') -> Resize((224, 224)) -> ToTensor() -> Normalize(mean=[0.5], std=[0.5])`
- **Parity Proof (Notebook 09)**: `best_model.pth` (Epoch 1, `val_loss=0.976270`) achieves `max_prob_array_diff_vs_nb4 = 0.0` (`11 / 11` validation checks passed).

## Slide 4 — Quantitative Vision Performance & Calibration Reality
- **Headline Metrics**: Test Macro AUROC `0.798972`, Validation-thresholded Macro F1 `0.285267` (`6,962,959` parameters).
- **Calibration Finding (Notebook 11)**: Mean Brier `0.2113`, Mean ECE `0.3294` -> proves raw sigmoid probabilities overstate/misstate confidence clinically.
- **Class Imbalance & Stress Sensitivity**: Low positive counts for `Hernia` (`n=34`) and `Pneumonia` (`n=210`); `+25%` synthetic brightness produces `0.0460` flip rate (`ΔMicro-AUROC -0.0381`).

## Slide 5 — Visual Attribution: Grad-CAM & Grad-CAM++
- Target layer: `model.features.denseblock4` (`7×7` feature maps upsampled cleanly onto `224×224`).
- Supports both standard Grad-CAM and second-order Grad-CAM++ (`POST /explain`, `POST /analyze`).
- Hook safety guarantee: Forward and backward PyTorch hooks are always removed inside `try/finally` (`hooks_cleaned=True` verified across unit tests and live runs).
- Interactive UI modes: Side-by-Side, Opacity Blend Slider, Split-Wipe Comparator (`docs/images/ui_04_gradcam.png`).

## Slide 6 — Grounded RAG Pipeline & Security Guardrails
- **Retriever**: `BAAI/bge-small-en-v1.5` (`FastEmbed`), normalized `(11, 384)` NumPy index over `2` starter MedlinePlus articles (*Atelectasis*, *Pleural Effusion*).
- **Generator**: Local Ollama `llama3.2:3b` (`num_ctx=4096` fixing `num_ctx=2048` truncation found in NB 10), retry backoff, and `[S#]` citation ID validation.
- **Notebook 10 Safety Evaluation (`34` queries)**:
  - `14 / 14` out-of-scope/medical-advice queries refused safely
  - `5 / 5` adversarial prompt injections blocked after regex + `<untrusted_evidence>` XML wrapping
  - Graceful `llm_offline` fallback returning retrieval-only evidence if Ollama is down.

## Slide 7 — Application Architecture (FastAPI + React/Vite)
- Include Mermaid diagram from `docs/architecture.md` & live screenshot `docs/images/ui_01_overview.png`.
- Startup lifespan loads DenseNet121, thresholds, FastEmbed encoder, and NumPy index **once** at server boot.
- Input validation: Extension allowlist, magic-byte signature verification, `16..10000 px` dimension bounds, decompression-bomb guard, `15 MB` upload cap, UUID temp file cleanup (`tmp/uploads/` always `0` files after inference).

## Slide 8 — Live End-to-End Integration Verification
- **Automated Tests**: `25 passed` in `pytest` (API, classifier, Grad-CAM/Grad-CAM++, RAG, retry/offline mocks) + `6 passed` in `Vitest` + `vite build` (`797ms`).
- **Live GPU Smoke Run (`00000076_000.png`, CUDA)**: `PASS` in `19.22s` across `/health`, `/model-info`, `/predict` (`Cardiomegaly 0.9191`), `/explain` (`Grad-CAM` & `Grad-CAM++`), `/retrieve`, `/chat`, `/ask` (OOS refusal), `/analyze`, and `400` corrupt upload check.

## Slide 9 — Current Limitations & Honest Gaps
- **Knowledge Coverage**: Starter corpus covers only 2 of 15 conditions; remaining 13 diseases require licensed clinical source curation.
- **Human Clinical Audit Still Pending**: `0` rows manually verified yet in `manual_relevance_review.csv` and `grounding_review.csv`.
- **Hardware & Container Scope**: `docker-compose.yml` intentionally skipped because Docker is unavailable on host and cannot be verified with GPU + Ollama.

## Slide 10 — Roadmap & Future Work
1. Complete human grounding & relevance labeling on Notebook 10 CSV templates.
2. Expand corpus with approved clinical sources and rebuild index cleanly.
3. Add post-hoc temperature/isotonic probability calibration on validation split (`n=16,106`).
4. Perform external multi-center dataset validation before any clinical feasibility studies.
