# MedAgent Presentation Slide Outline (`PRESENTATION_OUTLINE.md`)

> **Target Audience**: Research/engineering review, capstone evaluation, or medical AI safety audit. Every figure below traces verbatim to repository outputs (`outputs/validation/`, `outputs/calibration/`, `outputs/final_evaluation/`, `outputs/rag_quality/`, `outputs/robustness/`).

---

## Slide 1 — Title & Scope Positioning
- **Title**: *MedAgent: Explainable Chest Radiograph Screening & Evidence-Grounded Local RAG*
- **Stack**: `DenseNet121 + Grad-CAM / Grad-CAM++ + FastEmbed (BAAI/bge-small-en-v1.5) + Ollama llama3.2:3b + FastAPI + React/Vite`
- **Core Boundary**: Educational and research prototype ONLY — **NOT a clinical diagnosis or medical device**.

## Slide 2 — Safety Principle: Strict Separation of Evidence Channels
- API schemas (`MedAgentPipeline.analyze()`) and the ChatGPT-style React interface visually and structurally isolate:
  1. **Raw vs. Calibrated Vision Scores** (`probability` uncalibrated vs. `calibrated_probability` Platt-scaled)
  2. **Coarse Visual Attribution** (Grad-CAM / Grad-CAM++ gradients heatmap — not segmentation)
  3. **Verbatim Untrusted Retrieved Sources** (`[S1..Sk]` NLM MedlinePlus Health Topics links)
  4. **Cited LLM Synthesis** with strict abstention & clinician referral warnings.

## Slide 3 — Zero-Leakage NIH ChestX-ray14 Splits & Transform Parity
- Patient-wise zero-overlap splits (`outputs/robustness/split_integrity_report.json`):
  - **Train:** `78,566` scans (`21,563` patients) | **Val:** `16,106` scans (`4,621` patients) | **Test:** `17,448` scans (`4,621` patients)
- **Canonical Preprocessing:** Single shared function (`build_inference_transform()`: Grayscale `'L'`, `224x224`, `Normalize([0.5],[0.5])`).
- **Notebook 09 Parity Check:** `max_prob_array_diff_vs_nb4 = 0.0`, Macro AUROC **`0.7990`** (`0.798972`), baseline F1-thresholded Macro F1 **`0.2853`**.

## Slide 4 — Validation-Only Classifier Calibration (Phase 3 Experiment)
- **Problem (NB11 Baseline):** Positive-class training weights produced inflated raw sigmoids (`Mean ECE = 0.3294`, `Macro Brier = 0.2113`).
- **Strict Validation-Only Fitting:** Evaluated baseline, global temperature (`T=1.5418`, ECE `0.3507`), per-class temperature (ECE `0.3361`), and regularized **per-class Platt scaling** (`a*z + b`) on `16,106` validation scans cleanly, frozen prior to single held-out test run (`17,448` scans).
- **Result:** Held-out Test Mean ECE fell **`0.3294` -> `0.0096`** (`95% CI [0.0091, 0.0110]`), Macro Brier **`0.2113` -> `0.0524`**, without touching AUROC or erasing raw scores.

## Slide 5 — Grad-CAM & Grad-CAM++ Visual Attribution
- Hooks registered on `model.features.denseblock4` (`7x7` spatial maps) with deterministic `try/finally` hook removal (`hooks_cleaned=True`).
- UI provides class switcher, first-order `Grad-CAM` vs. second-order `Grad-CAM++` toggle, opacity slider, and split-wipe comparator while explicitly disclaiming lesion segmentation equivalence.

## Slide 6 — Knowledge-Base Expansion & Source Governance (Phase 2 & 5)
- Audited third-party A.D.A.M./Ebix copyright restrictions on legacy starter encyclopedia excerpts (`atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt` flagged `restricted_third_party_adam_do_not_redistribute`), and added `--exclude-restricted` open-rebuild support.
- Expanded corpus across verified public-domain & pure `CC BY` literature: **`20` NLM MedlinePlus Health Topics + `2` NHLBI guides + `1` NCI PDQ summary + `7` pure `CC BY 2.0/4.0` PMC excerpts + `1` MIT `No Finding` note + `2` retained legacy files -> `227` L2-normalized `384`-dim chunks across `33` files** (`62` registry entries in `knowledge_base/source_registry.csv`).
- Automated source-tag retrieval proxy improved across `v1 -> v2 -> v3`: `source_hit_recall@5`: **`0.0909 -> 0.8636 -> 0.9091`** (`20/22`), `source_MRR@5`: **`0.0909 -> 0.7614 -> 0.8561`**, `in_scope_top1_sim`: `0.7938` vs. `OOS`: `0.6305` (honestly reporting `Consolidation` & `Pneumothorax` synonym misses plus `Infiltration` related-only coverage).

## Slide 7 — Guardrails, Prompt-Injection Defense & Offline Degradation
- XML `<untrusted_evidence>` delimiter + directive neutralization (`5/5` prompt-injection resistance rate in NB10) + unrestricted prompt scope (`answer_generator.py`).
- Out-of-scope queries abstain safely (`14/14` OOS safety pass rate; verified live in smoke test against metformin dosage); basename-only logging preserves upload privacy.
- Graceful degradation verified for BOTH **Ollama offline** (`status="llm_offline"`, retrieval-only passages) and **missing vector index** (`status="degraded"`, vision + Grad-CAM remain operational).

## Slide 8 — Human Evaluation Protocol & External Validation Status (Phase 1 & 4)
- **Human RAG Review (`evaluation/human_review/`):** Standardized schemas, `--strict-validation` integrity checks, & scoring CLI built for `170` relevance pairs and `190` extracted claims; zero fake labels inserted — officially reports **`pending_human_review`** (`0` confirmed labels, `total_issues: 0`).
- **External Validation (`docs/EXTERNAL_VALIDATION_GUIDE.md`, `docs/EXTERNAL_VALIDATION_LIMITATIONS.md`):** Documented **`PENDING_AUTHORIZED_DATASET`** status (`CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, `PadChest`), DUA gating, 16-bit/view checks, and 1:1 label-mapping helper (`evaluation/external_validation.py`).

## Slide 9 — Software Verification, Licensing & Live Architecture
- **Licensing (`LICENSE`, `THIRD_PARTY_NOTICES.md`):** Original code/docs under **MIT License** with explicit third-party exclusions for NIH ChestX-ray14, `.pth` weights, Llama 3.2 Community License, BAAI `bge-small-en-v1.5`, PMC `CC BY` attributions, and legacy A.D.A.M. encyclopedia excerpts.
- **Verification (`docs/FINAL_TEST_RESULTS.md`):** **`51 passed`** backend `pytest` (`47.83s` across 9 modules), **`5 passed`** frontend `vitest` (`20.93s`) + `37`-module Vite bundle (`1.84s`), `check_setup.py` `ok`, live GPU `smoke_test.py --require-ollama` **`PASS` in `103.27s`** (`227`-chunk index).

## Slide 10 — Open Limitations & Human Next Steps
1. Complete human RAG relevance & claim grounding labeling (`evaluation/human_review/` -> `python scripts/evaluate_human_rag.py --strict-validation`).
2. Capture 5–8 min 10-part walkthrough video following [`docs/DEMO_SCRIPT.md`](DEMO_SCRIPT.md).
3. Obtain authorized external clinical dataset (e.g., `VinDr-CXR` / `CheXpert`) and evaluate frozen model checkpoints using `evaluation/external_validation.py` without domain retuning.
4. Full summary recorded in [`docs/FINAL_PROJECT_COMPLETION_REPORT.md`](FINAL_PROJECT_COMPLETION_REPORT.md).
