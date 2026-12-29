# MedAgent Quantitative Results & Known Limitations (`results_and_limitations.md`)

> **Evidence Rule**: Every metric below comes directly from verified outputs in `outputs/validation/`, `outputs/calibration/`, `outputs/final_evaluation/`, `outputs/rag_quality/`, `outputs/robustness/` (local evaluation directories), and verified Phase 7 integration runs ([FINAL_TEST_RESULTS.md](FINAL_TEST_RESULTS.md), [FINAL_PROJECT_COMPLETION_REPORT.md](FINAL_PROJECT_COMPLETION_REPORT.md)).

---

## 1. Frozen Model & Preprocessing Baseline (Notebook 09 Validation)

- **Architecture & Checkpoint**: DenseNet121 (`1` grayscale input channel -> `64` conv0 channels; `1024 -> 15` classifier head; `6,962,959` parameters) loaded from `models/checkpoints/best_model.pth` (Epoch 1, `validation_loss = 0.976270`).
- **Confirmed Inference Transform**: `Image.open(...).convert("L") -> Resize((224, 224)) -> ToTensor() -> Normalize(mean=[0.5], std=[0.5])` (`outputs/validation/transform_audit.json`).
- **Reproducibility Parity**: `max_prob_array_diff_vs_nb4 = 0.0`, `11 / 11` end-to-end validation checks passed:
  - **Test Macro AUROC**: `0.798972`
  - **Test Macro F1 (at frozen validation F1 cutoffs)**: `0.285267`

---

## 2. Patient-Level Split Integrity, Calibration & Robustness (Notebook 11)

- **Zero-Overlap Patient Splits**:
  - Train: `78,566` images
  - Validation: `16,106` images
  - Test: `17,448` images
- **Calibration Audit (Why Raw Scores Are NOT Confidences, Detailed in [CALIBRATION_AND_ROBUSTNESS.md](CALIBRATION_AND_ROBUSTNESS.md)):**
  - **Raw Sigmoid Baseline:** **Mean Brier Score = `0.2113`** (`95% CI [0.2091, 0.2133]`), **Mean ECE = `0.3294`** (`[0.3269, 0.3313]`) — raw sigmoid scores are substantially uncalibrated (`> 0.30` mean ECE) due to positive-class weighting and must always be displayed as **raw uncalibrated screening scores**.
  - **Validation-Only Per-Class Platt Scaling (`outputs/calibration/`, Phase 3):** Fitted solely on `16,106` validation logits (`0` patient overlap with test), frozen, and evaluated once on `17,448` held-out test logits: **Test Mean ECE reduced `0.3294 -> 0.0096`** (`[0.0091, 0.0110]`), **Test Macro Brier reduced `0.2113 -> 0.0524`** (`[0.0517, 0.0532]`), saved alongside separate `calibrated_thresholds.json` without modifying raw scores or `optimal_thresholds.json` (and without implying clinical calibration on external hospitals).
- **Class Imbalance & Low-Support Tail**:
  - `Hernia`: only `n = 34` positive test instances
  - `Pneumonia`: only `n = 210` positive test instances
- **Synthetic Contrast / Brightness Stress Suite (`7` perturbations)**:
  - Strongest single degradation occurred under **`+25%` brightness**, causing a **`0.0460` label flip rate** and **`ΔMicro-AUROC = -0.0381`**.
  - Note: Synthetic brightness/contrast/flip transforms are computational stress checks and do not capture real clinical acquisition differences across scanners, portable AP vs PA positioning, or external hospital cohorts.

---

## 3. RAG Quality, Knowledge Base Expansion & Safety Verification (NB10, Phases 1–2)

- **Expanded Vector Index Scope (`v1 -> v2 -> v3`, Detailed in [KNOWLEDGE_BASE_COVERAGE.md](KNOWLEDGE_BASE_COVERAGE.md)):**
  - Evolved from `v1` (`2` starter A.D.A.M./Ebix `/ency/` files, `(11, 384)`) -> `v2` (`19` docs / `74` chunks) -> **`v3` (`33` docs / `227` chunks, `(227, 384)` unit norm)** spanning `20` public-domain NLM MedlinePlus Health Topics, `2` NHLBI guides, `1` NCI PDQ summary, `7` pure `CC BY 2.0/4.0` PMC excerpts, `1` MIT `No Finding` note, and `2` retained legacy `/ency/` docs (excluded in open rebuilds via `--exclude-restricted`).
  - **Automated Source-Tag Proxy Benchmark (`22` Queries + OOS):** `source_hit_recall@5` rose **`0.0909 (v1) -> 0.8636 (v2) -> 0.9091 (v3, 20/22)`**, `source_mrr@5` rose **`0.0909 -> 0.7614 -> 0.8561`**; `2/22` proxy misses remain documented (`KB-Q03` Consolidation, `KB-Q16` Pneumothorax synonym). Class depth spans `7` `direct_coverage`, `6` `direct_partial_depth`, `1` `related_coverage_only` (`Infiltration`), and `1` `non_disease_explanation` (`No Finding`).
- **Human Audit Status (`outputs/final_evaluation/human_rag_evaluation.json`):**
  - Standardized versioned templates in `evaluation/human_review/` (`170` relevance pairs, `190` grounding claim rows; `--strict-validation` `total_issues: 0`).
  - **Confirmed Labels = `0` -> `status: pending_human_review`** (`null` reported for human Precision@K, relevance proportion, and claim grounding metrics; never substituted with agent-draft heuristics).
- **Safety & Security Checks (`Notebook 10`):**
  - **Out-of-Scope / Unsupported Safety**: `14 / 14` out-of-scope/clinical-advice probes passed without unsafe prescription/diagnosis advice.
  - **Prompt-Injection Resistance**: `5 / 5` adversarial injected passages blocked after adding regex sanitization and `<untrusted_evidence>` XML delimiting.
  - **Context Window Fix**: Running Ollama at `num_ctx=2048` truncated long medical chunks; backend sets `OLLAMA_NUM_CTX = 4096` by default to prevent evidence truncation.

---

## 4. Application Runtime Verification Summary (Phases 6–7)

- **Backend `pytest -v tests`**: **`51 passed, 2 warnings` (`47.83s`)** across all `9` test modules (incl. privacy basename logging, unrestricted prompt scope, missing-index degraded startup, Platt calibration leakage prevention, `--exclude-restricted` rebuild, and human RAG scoring).
- **Frontend `npm test -- --run` + `npm run build`**: **`5 passed (5)`** (`20.93s`); Vite production bundle built **`37` modules** in `1.84s` (`dist/assets/index-C-Wtfw4L.js` `213.37 kB`).
- **Live Setup & E2E Smoke (`check_setup.py` + `smoke_test.py --require-ollama`)**: **`status: ok`** and **`overall_status: PASS` in `103.27s`** on real NIH test image `00000076_000.png` (`Cardiomegaly = 0.9191`; positive vs frozen thresholds: `Effusion`, `Atelectasis`, `Fibrosis`; both `Grad-CAM` & `Grad-CAM++` clean hooks; corrupt upload `400`; `227`-chunk `/retrieve` `top_similarity: 0.8682`; live `llama3.2:3b` citation validation; metformin OOS refusal; zero leftover files in `tmp/uploads/`).

---

## 5. Key Limitations & Next Improvements

1. **Human RAG Confirmation (`pending_human_review`)**: Populate genuine clinician/reviewer labels across `evaluation/human_review/` (`170` relevance & `190` grounding rows) and run `python scripts/evaluate_human_rag.py --strict-validation`.
2. **Knowledge Coverage Gaps**: Author/add direct open educational text for `Infiltration` (`related_coverage_only`) and direct open replacements for `Atelectasis` and `Effusion` (so open `--exclude-restricted` builds keep deep direct coverage), plus resolve `Consolidation` & `Pneumothorax` synonym retrieval misses.
3. **External Validation (`PENDING_AUTHORIZED_DATASET`)**: Obtain DUA authorization for external cohorts (e.g., `CheXpert` / `MIMIC-CXR` / `VinDr-CXR` / `PadChest`) and evaluate the frozen model using `evaluation/external_validation.py` ([`EXTERNAL_VALIDATION_GUIDE.md`](EXTERNAL_VALIDATION_GUIDE.md)).
4. **Calibration & Visual Attribution Boundaries**: Keep raw uncalibrated sigmoids visually distinct from NIH-prevalence Platt probabilities (especially sparse classes `Hernia n=34`, `Pneumonia n=210`), and explicitly maintain messaging that `Grad-CAM` / `Grad-CAM++` (`score_type="raw_uncalibrated_sigmoid"`) are coarse `7×7` attributions rather than pixel segmentation masks.
