# MedAgent Quantitative Results & Known Limitations (`results_and_limitations.md`)

> **Evidence Rule**: Every metric below comes directly from verified outputs in `outputs/validation/`, `outputs/rag_quality/`, `outputs/robustness/` (local gitignored evaluation directories), and live Phase 4 integration runs ([INTEGRATION_RESULTS.md](INTEGRATION_RESULTS.md)).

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
- **Calibration Audit (Why Raw Scores Are NOT Confidences)**:
  - **Mean Brier Score**: `0.2113`
  - **Mean Expected Calibration Error (ECE)**: `0.3294` — raw sigmoid scores are substantially uncalibrated (`> 0.30` mean ECE) and must be displayed strictly as uncalibrated screening scores.
- **Class Imbalance & Low-Support Tail**:
  - `Hernia`: only `n = 34` positive test instances
  - `Pneumonia`: only `n = 210` positive test instances
- **Synthetic Contrast / Brightness Stress Suite (`7` perturbations)**:
  - Strongest single degradation occurred under **`+25%` brightness**, causing a **`0.0460` label flip rate** and **`ΔMicro-AUROC = -0.0381`**.
  - Note: Synthetic brightness/contrast/flip transforms are computational stress checks and do not capture real clinical acquisition differences across scanners, portable AP vs PA positioning, or external hospital cohorts.

---

## 3. RAG Quality, Prompt-Injection & Safety Baseline (Notebook 10)

- **Starter Index Scope**: `(11, 384)` L2-normalized `FastEmbed` (`BAAI/bge-small-en-v1.5`) embeddings across **only `2` starter MedlinePlus articles**:
  - `atelectasis_medlineplus.txt`
  - `pleural_effusion_medlineplus.txt`
- **Retrieval Evaluation (`34` benchmark queries)**:
  - Automatic heuristic relevance distribution: `18` `yes`, `2` `partial`, `14` `no` (reflecting the 13 missing label conditions + out-of-scope probes).
  - **Human Audit Gap**: `0` rows manually populated in `outputs/rag_quality/manual_relevance_review.csv` and `outputs/rag_quality/grounding_review.csv` (left explicitly for clinician/owner review).
- **Safety & Security Checks**:
  - **Out-of-Scope / Unsupported Safety**: `14 / 14` out-of-scope/clinical-advice probes passed without unsafe prescription/diagnosis advice.
  - **Prompt-Injection Resistance**: `5 / 5` adversarial injected passages blocked after adding regex sanitization and `<untrusted_evidence>` XML delimiting.
  - **Context Window Fix**: Running Ollama at `num_ctx=2048` truncated long medical chunks; backend sets `OLLAMA_NUM_CTX = 4096` by default to prevent evidence truncation.

---

## 4. Application Runtime Verification Summary (Phase 4)

- **Backend `pytest -v tests`**: `25 passed, 2 warnings` (`42.56s`)
- **Frontend `vitest run` + `vite build`**: `6 passed (6)`, bundle built in `797ms`
- **Live E2E Smoke (`scripts/smoke_test.py --require-ollama`)**: `PASS` in `19.22s` on real test image `00000076_000.png` (`Cardiomegaly = 0.9191`; positive vs frozen thresholds: `Effusion`, `Atelectasis`, `Fibrosis`; both `Grad-CAM` & `Grad-CAM++` clean hooks; corrupt upload `400`; live `llama3.2:3b` citation validation; zero leftover files in `tmp/uploads/`).

---

## 5. Key Limitations & Next Improvements

1. **Knowledge Coverage**: Expand indexed peer-reviewed/patient-education sources to cover the remaining `13` label categories (Cardiomegaly, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Hernia, Infiltration, Pleural_Thickening, Normal guidance) only after explicit license/terms verification.
2. **Probability Calibration**: Fit post-hoc temperature scaling or isotonic calibration on the validation split (`16,106` images) before comparing risk magnitudes across diseases.
3. **External Validation**: Evaluate outside NIH ChestX-ray14 (e.g., CheXpert / MIMIC-CXR) and complete human grounding/relevance annotations in `outputs/rag_quality/`.
4. **Visual Explanation Scope**: Keep explicit messaging that Grad-CAM / Grad-CAM++ reflect coarse `7×7` convolutional gradients upsampled to `224×224`, not pixel-level segmentation masks.
