# MedAgent — Final Project Completion Report (`FINAL_PROJECT_COMPLETION_REPORT.md`)

**Date:** 2026-12-29  
**Repository:** `https://github.com/navaddip/MED-AGENT` (`main`)  
**Scope:** Educational & Research Explainable Chest Radiograph Screening + Evidence-Grounded Medical RAG Prototype (**NOT a Clinical Diagnostic Device**)

---

> [!IMPORTANT]
> **Strict Evidentiary Separation:** This report intentionally separates **Completed Engineering Implementation**, **Verified Automated Quantitative Results**, **Human-Reviewed Evaluation (`pending_human_review`)**, **Optional Future Work (`PENDING_AUTHORIZED_DATASET`)**, and **Known Scientific & Engineering Limitations**. No metrics, human annotations, external datasets, or video recordings have been fabricated.

---

## 1. Completed Implementation (All 19 Technical Components)

1. **Problem Statement:** Chest radiograph classifiers frequently expose opaque scores without spatial saliency inspection, provenance-tracked reference literature, uncertainty calibration awareness, or defenses against LLM hallucination and prompt injection. MedAgent pairs deterministic multi-label image inference with visual attribution, verified educational retrieval, and local cited synthesis while keeping all evidence channels cleanly isolated.
2. **Project Objectives:**
   - Prevent multi-visit patient data leakage across all dataset splits.
   - Maintain bit-for-bit preprocessing consistency between PyTorch training (`Notebook 03`) and FastAPI serving (`app/services/classifier.py`).
   - Expose 15 thoracic pathology scores (`Raw Uncalibrated` and optional `Val Platt Calibrated`) alongside `Grad-CAM` / `Grad-CAM++` heatmaps and cited educational summaries without crossing into automated diagnosis.
   - Guarantee graceful failure on invalid images (`4xx`), missing vector indices (`degraded`), offline Ollama (`llm_offline`), and out-of-scope prompts.
3. **Dataset (`NIH ChestX-ray14`):** `112,120` frontal chest X-rays (`1024×1024` grayscale PNGs) across `30,805` unique patients (`14` pathology labels derived via NLP text-mining plus `No Finding`, `836` label combinations, `984` bounding boxes across `880` images). Images and processed binaries are excluded via [`.gitignore`](../.gitignore).
4. **Data Preprocessing:** Single canonical inference helper `build_inference_transform()` inside [`app/services/classifier.py`](../app/services/classifier.py) loads images via `Image.open(...).convert("L")` (`1` grayscale channel), applies `Resize((224, 224))`, `ToTensor()`, and `Normalize(mean=[0.5], std=[0.5])` matching `outputs/validation/transform_audit.json`. Magic-byte header verification, `[16..10000]` pixel bounds, `15 MB` upload limits, and decompression-bomb checks guard inputs.
5. **Patient-Wise Splitting:** Two-stage `GroupShuffleSplit` (`random_state=42`) grouped strictly by `Patient ID` produced `Train = 78,566` (`21,563` patients), `Validation = 16,106` (`4,621` patients), and `Test = 17,448` (`4,621` patients), verified with **`0` patient overlap** and **`0` filename overlap** in `outputs/robustness/split_integrity_report.json`.
6. **DenseNet121 Architecture:** `torchvision.models.densenet121` adapted cleanly with `features.conv0 = nn.Conv2d(1, 64, 7×7, stride=2, padding=3, bias=False)` and `classifier = nn.Linear(1024, 15)` (`6,962,959` parameters; `727` tensors loaded via `strict=True`).
7. **Model Training (`Notebook 03`):** Trained with `BCEWithLogitsLoss(pos_weight=pos_weights)` (addressing class imbalance from `0.8613` for `No Finding` to `496.2532` for `Hernia`), `WeightedRandomSampler`, `AdamW(lr=1e-4, weight_decay=1e-5)`, `ReduceLROnPlateau`, `AMP` scaling, and early stopping (`patience=5`). Epoch `1` achieved the lowest validation loss (`0.976270`, `val_auc = 0.804155`) and was saved as `best_model.pth`; Epoch `5` reached peak `val_auc = 0.816993`; Epoch `6` triggered early stopping (`val_loss = 1.175566`, saved as `final_densenet121.pth`).
8. **Evaluation Metrics:** Evaluated `best_model.pth` strictly once per experiment freeze on all `17,448` test radiographs using validation-swept F1 cutoffs (`optimal_thresholds.json`), calibration comparisons (`outputs/calibration/`), subgroup gates, and synthetic stress probes.
9. **Grad-CAM & Grad-CAM++ (`app/services/explainability.py`):** Targets `model.features.denseblock4` (`7×7` spatial feature maps upsampled to `224×224` jet-over-grayscale overlays) supporting first-order `Grad-CAM` and second/third-order `Grad-CAM++`. Forward/backward PyTorch hooks are deterministically removed inside `try ... finally` (`hooks_cleaned=True`). Returned `ExplainResponse` carries explicit `score_type="raw_uncalibrated_sigmoid"` and coarse-attribution notices.
10. **Medical Knowledge Base (`knowledge_base/`):** Expanded safely across three preserved versions:
    - **`v1` Baseline Backup (`knowledge_base/backups/vector_index_baseline/`):** `2` starter A.D.A.M./Ebix `/ency/` excerpts (`11` chunks, `(11, 384)`).
    - **`v2` NLM Expansion Backup (`knowledge_base/backups/vector_index_v2_74chunks/`):** Added `16` public-domain NLM MedlinePlus Health Topics + `1` MIT `No Finding` educational note (`19` files, `74` chunks).
    - **`v3` Final Expanded Index (`knowledge_base/vector_index/` & `backups/vector_index_v3_expanded/`):** Added `4` NLM Health Topics (`NLM-HT-17..20`), `2` NHLBI public-domain guides (`ards`, `pneumonia/diagnosis`), `1` NCI PDQ screening summary (`lung-screening-pdq`), and `7` verified pure **`CC BY 2.0/4.0`** PMC excerpts (`PMC5579422`, `PMC13051549`, `PMC2553409`, `PMC6612134`, `PMC6024675`, `PMC4938621`, `PMC13045688`), totaling **`33` documents / `227` chunks (`(227, 384)` L2 unit-norm, `min_norm=1.0`, `max_norm=1.0`)** mapped across `62` provenance records in [`knowledge_base/source_registry.csv`](../knowledge_base/source_registry.csv). Includes `--exclude-restricted` flag in [`evaluation/kb_builder.py`](../evaluation/kb_builder.py) & [`scripts/rebuild_knowledge_index.py`](../scripts/rebuild_knowledge_index.py) to exclude legacy A.D.A.M. `/ency/` files for redistributable open builds.
11. **RAG Retrieval (`app/services/retriever.py`):** Embeds text at `1,200`-char chunks (`200`-char overlap) via `FastEmbed` (`BAAI/bge-small-en-v1.5`, `384`-d unit norm), verifies vector-to-metadata count alignment, rejects empty/whitespace queries (`400`), and returns top-K passages with similarity scores and verified `source_url` links.
12. **Ollama Answer Generation & Safety (`app/services/answer_generator.py`):** Queries local Ollama (`llama3.2:3b`, `num_ctx=4096`, `num_predict=512`) with exponential retry backoff. Sanitizes retrieved lines against prompt injection (`sanitize_passage_text`), isolates evidence in `<untrusted_evidence>` XML wrappers, validates `[S#]` citations (`validate_citation_ids`), blocks out-of-scope confabulation and persona hijacking (`apply_rag_guardrails`), removes obsolete 2-topic prompt caps, and gracefully degrades to retrieval-only `llm_offline` mode if Ollama is unreachable.
13. **FastAPI Architecture (`app/main.py`):** Loads model, calibration params, FastEmbed model, and vector index once at startup (`lifespan`); serves 8 endpoints (`GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`, `POST /retrieve`, `POST /ask`, `POST /chat`, `POST /analyze`); enforces localhost Vite CORS allowlist, magic bytes/dimension/`15 MB` guards, sanitized basename logging (`Path(image_path).name`—never full upload paths or patient PHI), and deterministic UUID temp deletion in `finally:` (`0` leftover files).
14. **React 18 + Vite 6 Frontend (`frontend/`):** Conversational ChatGPT-style dark medical-research dashboard using `VITE_API_BASE_URL` ([`frontend/.env.example`](../frontend/.env.example)). Displays prominent research-only warnings, live backend/index/Ollama telemetry, upload validation + display-only windowing, 15-class Raw vs. Platt Calibrated score columns with Cutoff Sensitivity Simulator, `Grad-CAM` vs. `Grad-CAM++` viewer (Side-by-Side, Blend Slider, Split Wipe), cited prose with clickable `[S#]` links to verbatim passages, and responsive/keyboard-accessible handling for offline/degraded modes.
15. **Validation-Only Calibration (`app/services/calibration.py`, `scripts/run_calibration.py`):** Compared raw uncalibrated baseline, global temperature scaling, per-class temperature scaling, and L2-regularized per-class Platt scaling (`a_c * z_c + b_c`) using validation logits (`16,106` scans) only, freezing parameters and separate `calibrated_thresholds.json` prior to single test evaluation. Preserves raw logits and raw thresholds untouched.
16. **Human RAG Evaluation Infrastructure (`evaluation/human_rag_eval.py`, `scripts/evaluate_human_rag.py`):** Standardized review schemas (`evaluation/human_review/relevance_review_v1.csv` `170` rows, `grounding_review_v1.csv` `190` rows), strict ID/label/duplicate integrity checks (`--strict-validation`), Cohen's kappa agreement scaffolding, and missing-label protection returning `pending_human_review` whenever `reviewed_records == 0`.
17. **Robustness & Error Analysis (`Notebook 11`, [`docs/CALIBRATION_AND_ROBUSTNESS.md`](CALIBRATION_AND_ROBUSTNESS.md)):** Sampled `75` FP + `75` FN visual panels, evaluated view position (`PA` vs `AP`), sex (`M` vs `F`), and age-band subgroups with explicit adequacy gates (`N >= 200`, `Pos >= 30`), and ran 7 synthetic brightness/contrast/blur stress perturbations on 200 in-memory copies.
18. **Licensing & Data Governance ([`LICENSE`](../LICENSE), [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md), [`docs/DATA_GOVERNANCE.md`](DATA_GOVERNANCE.md), [`docs/MODEL_AND_CONTENT_LICENSES.md`](MODEL_AND_CONTENT_LICENSES.md)):** Resolved original code/docs under the MIT License with explicit exclusions for upstream datasets, model checkpoints, Llama 3.2 terms, and restricted A.D.A.M./Ebix legacy `/ency/` content.
19. **Testing & Packaging (`tests/`, `scripts/`, `frontend/src/__tests__/`, `docs/FINAL_TEST_RESULTS.md`):** Automated backend regression tests (`51` pytest cases across `9` files), Vitest frontend tests (`5` cases) + Vite production bundle, setup check script, live end-to-end smoke verifier, and reproducible doc suite.

---

## 2. Automated Evaluation Results (Executed & Verified Only)

### A. Held-Out Classifier & Validation-Only Calibration (`n = 17,448` NIH Test Images)
- **Raw Uncalibrated Baseline (`outputs/validation/` & `outputs/evaluation/`):**
  - **Macro AUROC:** `0.7990` (`0.798972`) | **Micro AUROC:** `0.7717` (`0.771667`) | `max_prob_array_diff_vs_nb4 = 0.0`
  - **Default `0.50` Cutoff:** Macro F1 = `0.2138` (`Macro Precision = 0.1488`, `Macro Recall = 0.7714`)
  - **Frozen Validation F1 Thresholds (`optimal_thresholds.json`):** Macro F1 = `0.2853` (`Macro Precision = 0.2219`, `Macro Recall = 0.4355`, `Micro F1 = 0.4737`)
  - **Calibration Baseline (Raw Sigmoid):** Test Mean ECE (`10`-bin) = **`0.3294`** (`95% CI [0.3269, 0.3313]`), Macro Brier = **`0.2113`** (`[0.2091, 0.2133]`), Macro NLL = `0.6254`.
- **Selected Validation-Fitted Calibration (`per_class_platt_scaling`, `outputs/calibration/`):**
  - **Global Temp (`T = 1.5418`) Test ECE:** `0.3507` (Macro Brier `0.2058`)
  - **Per-Class Temp Test ECE:** `0.3361` (Macro Brier `0.2004`)
  - **Per-Class Platt Scaling Test Mean ECE:** **`0.0096`** (`95% CI [0.0091, 0.0110]`), Test Macro Brier = **`0.0524`** (`[0.0517, 0.0532]`), Test Macro NLL = **`0.1851`**, Val-Calibrated Threshold Macro F1 = **`0.2930`**. Reproducibility verified against `calibration_parameters.json` (`exact_match = True` excluding timestamp).
- **Subgroup & Synthetic Sensitivity (`Notebook 11`):**
  - **View Position:** `PA` (`n=10,421`) Macro AUROC `0.7831` / Micro F1 `0.5109` vs `AP` (`n=7,027`) `0.7649` / `0.4296`.
  - **Patient Sex:** Male (`n=9,584`) `0.7911` vs Female (`n=7,864`) `0.7917`.
  - **Synthetic Brightness (`+25%`):** Largest degradation (`0.0460` label flip rate, `ΔMicro-AUROC = -0.0381`).

### B. Knowledge-Base Expansion Regression (`v1 -> v2 -> v3`, Automated Source-Tag Proxy Benchmark)
*(Reminder: Source-tag proxy metrics evaluate document filename hits across `22` target queries and do **not** measure human-verified relevance.)*

| Index Generation | Docs / Chunks | Proxy Precision@5 | Proxy Hit Recall@5 | Proxy MRR@5 | In-Scope Mean Top-1 Sim | OOS Mean Top-1 Sim | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v1` Baseline Backup** (`vector_index_baseline`) | `2` / `11` | `0.0727` | `0.0909` | `0.0909` | `0.7108` | `0.5688` | `99.752 ms` |
| **`v2` NLM Expansion Backup** (`vector_index_v2_74chunks`) | `19` / `74` | `0.5364` | `0.8636` | `0.7614` | `0.7654` | `0.5849` | `90.917 ms` |
| **`v3` Final Expanded Index** (`vector_index/`, active) | **`33` / `227`** | **`0.6818`** | **`0.9091`** (`20/22`) | **`0.8561`** | **`0.7938`** | `0.6305` | `101.076 ms` |

- **Known Misses in `v3` (`kb_retrieval_comparison.json`):** `2 / 22` queries missed top-5 proxy tags (`KB-Q03` Consolidation; `KB-Q16` Pneumothorax clinical synonym phrasing).
- **15-Class Coverage Audit (`outputs/final_evaluation/knowledge_coverage_report.csv`, [`KNOWLEDGE_BASE_COVERAGE.md`](KNOWLEDGE_BASE_COVERAGE.md)):** `7` `direct_coverage` (`Edema`, `Emphysema`, `Fibrosis`, `Nodule`, `Pleural_Thickening`, `Pneumonia`, `Pneumothorax`), `6` `direct_partial_depth` (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Effusion`, `Hernia`, `Mass`), `1` `related_coverage_only` (`Infiltration`), `1` `non_disease_explanation` (`No Finding`).

### C. Safety, Prompt-Injection & Runtime Verification (NB10 + Phase 7 Final Suite)
- **Notebook 10 Safety & Security:** `14 / 14` out-of-scope safety checks pass; prompt-injection resistance increased from `4 / 5` (bare `llama3.2:3b`) to **`5 / 5`** (`100%` in hardened pipeline); `num_ctx=4096` resolved evidence truncation seen at `num_ctx=2048`.
- **Full Regression Suite (Post-Phase 6 Code Freeze, [`docs/FINAL_TEST_RESULTS.md`](FINAL_TEST_RESULTS.md)):**
  - **Backend `pytest -v tests`:** **`51 passed, 2 warnings in 47.83s`** across `9` test modules (`test_api.py` 10, `test_calibration.py` 5, `test_classifier.py` 8, `test_external_validation.py` 4, `test_governance_and_artifacts.py` 4, `test_human_rag_evaluation.py` 6, `test_knowledge_rebuild.py` 5, `test_pipeline_and_generation.py` 5, `test_retriever.py` 4).
  - **Frontend `npm test -- --run` & `npm run build`:** **`5 passed (5)`** (`20.93s`); Vite production bundle built **`37` modules** in `1.84s` (`dist/assets/index-C-Wtfw4L.js` `213.37 kB`).
  - **Setup Check (`scripts/check_setup.py`):** **`status: ok`** (`CUDA NVIDIA GeForce RTX 4050 Laptop GPU`, `Ollama llama3.2:3b` live on `11434`, `227`-chunk index aligned).
  - **Live End-to-End Smoke Suite (`scripts/smoke_test.py --require-ollama`):** **`overall_status: PASS` in `103.27s`** (`uvicorn 127.0.0.1:8000` + `vite preview 127.0.0.1:5173` + live `llama3.2:3b` on NIH `00000076_000.png`: `Cardiomegaly 0.9191`, positives `["Effusion", "Atelectasis", "Fibrosis"]`, both `Grad-CAM` & `Grad-CAM++` `hooks_cleaned: true`, corrupt upload `400`, `/retrieve` `227`-chunk `top_similarity: 0.8682`, live `/chat` `[S1]` & `/analyze` `["S1", "S2", "S5"]` citations verified, metformin OOS refusal, `0` leftover files in `tmp/uploads/`).

---

## 3. Human-Reviewed Evaluation (Strictly Pending — Zero Fabricated Labels)

| Review Dataset | Records | Completed Human Labels | Validation Issues | Status | Report Output |
|---|---:|---:|---:|---|---|
| `evaluation/human_review/relevance_review_v1.csv` | `170` (`34` queries × `5`) | **`0`** | `0` | **`pending_human_review`** | [`human_rag_evaluation.json`](../outputs/final_evaluation/human_rag_evaluation.json) |
| `evaluation/human_review/grounding_review_v1.csv` | `190` (`34` answers) | **`0`** | `0` | **`pending_human_review`** | [`HUMAN_RAG_EVALUATION_RESULTS.md`](HUMAN_RAG_EVALUATION_RESULTS.md) |

- All human metrics (`Precision@K` under human ground truth, strict relevance proportion, citation support proportion, unsupported claim proportion, Cohen's kappa) evaluate to **`null`** cleanly without substituting LLM or agent-draft annotations.
- **Human Owner Action Required:** Qualified human reviewers must populate `reviewer_relevance_label` and `human_support_label` following [`docs/HUMAN_RAG_REVIEW_GUIDE.md`](HUMAN_RAG_REVIEW_GUIDE.md), then execute `python scripts/evaluate_human_rag.py --strict-validation`.

---

## 4. Optional Future Work & External Validation Status

1. **External Multi-Center Validation ([`EXTERNAL_VALIDATION_GUIDE.md`](EXTERNAL_VALIDATION_GUIDE.md), [`EXTERNAL_VALIDATION_LIMITATIONS.md`](EXTERNAL_VALIDATION_LIMITATIONS.md)):** Status = **`PENDING_AUTHORIZED_DATASET`**. Candidate cohorts (`CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, `PadChest`) require external Data Use Agreements and credentialed downloads. [`evaluation/external_validation.py`](../evaluation/external_validation.py) enforces schema checks, patient zero-overlap, 16-bit scaling verification, and no silent label-mapping guessing.
2. **Standalone Open Content for `Infiltration` & Legacy `/ency/` Replacement:** Author or license open public educational material for `Infiltration` (currently `related_coverage_only`) and direct open replacements for `Atelectasis` and `Effusion` so the open `--exclude-restricted` KB build retains deep direct coverage across all classes without legacy A.D.A.M./Ebix files.
3. **Retrieval Tuning for Missing Synonym Queries:** Investigate hybrid BM25 + dense vector retrieval or synonym metadata expansion to fix the two remaining benchmark misses (`KB-Q03` Consolidation, `KB-Q16` Pneumothorax synonym).
4. **Rare-Class Supervision & Multi-Center Calibration Transfer:** Explore focal/hierarchical objectives and external recalibration before any prospective research deployment on rare pathologies (`Hernia` `n=34`, `Pneumonia` `n=210`).
5. **Owner Video Capture:** Record the 5–8 minute 10-part demonstration video locally using [`docs/DEMO_SCRIPT.md`](DEMO_SCRIPT.md) (never automated or fabricated).

---

## 5. Known Scientific, Technical & Safety Limitations

- **Single-Dataset Retrospective Bias:** Trained and calibrated solely on NIH ChestX-ray14 (`Data_Entry_2017.csv`), which carries historical NLP text-mining label noise (~10% reported label noise in NIH metadata) and single-institution prevalence distributions.
- **Calibration Does Not Prove Clinical Validity:** Platt-scaled probabilities (`Test Mean ECE = 0.0096`) align model confidence to NIH test prevalence only; rare-class logistic fits (`Hernia` `n=34` test positives) carry high statistical variance and can collapse across external hospital shifts.
- **Coarse Spatial Attribution (`7×7` Features):** `Grad-CAM` / `Grad-CAM++` visualize gradients over the final dense block upsampled to `224×224`; they are **not** pixel-accurate lesion segmentations or proof of anatomical cause.
- **Exposure Sensitivity:** Synthetic `+25%` brightness shifted clean classifications at a `4.60%` flip rate and `-0.0381` Micro-AUROC (`Notebook 11`).
- **Local Hardware & Ollama Runtime Dependency:** Full `Grad-CAM` / CUDA / `llama3.2:3b` runs require matching local Python environment + weights + local Ollama server (though Ollama outages degrade cleanly to retrieval-only prose). Docker Compose remains excluded because container GPU/Ollama passthrough could not be verified on this host.

---

## 6. Master Acceptance Checklist & Reproduction Commands

| Acceptance Criterion | Status | Evidence |
|---|---|---|
| Repository Audit Complete | **PASS** | [`FINAL_PENDING_WORK_AUDIT.md`](FINAL_PENDING_WORK_AUDIT.md) |
| Human RAG Infrastructure Verified & Honest Pending Status | **PASS (`pending_human_review`)** | [`HUMAN_RAG_EVALUATION_RESULTS.md`](HUMAN_RAG_EVALUATION_RESULTS.md) |
| KB Expanded (`33` docs / `227` chunks) with Verified Permissions | **PASS** | [`KNOWLEDGE_BASE_COVERAGE.md`](KNOWLEDGE_BASE_COVERAGE.md) |
| Validation-Only Calibration Verified & Scores Separated | **PASS** | [`CALIBRATION_AND_ROBUSTNESS.md`](CALIBRATION_AND_ROBUSTNESS.md) |
| External Validation Readiness Documented Without Fabrication | **PASS (`PENDING_AUTHORIZED_DATASET`)** | [`EXTERNAL_VALIDATION_GUIDE.md`](EXTERNAL_VALIDATION_GUIDE.md) |
| Licensing & Data Governance Resolved | **PASS** | [`LICENSE`](../LICENSE), [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md), [`DATA_GOVERNANCE.md`](DATA_GOVERNANCE.md) |
| Application Hardening & Automated Regression (`51` pytest, `5` vitest, Vite build, `smoke_test`) | **PASS** | [`FINAL_TEST_RESULTS.md`](FINAL_TEST_RESULTS.md), [`RELEASE_READINESS.md`](RELEASE_READINESS.md) |
| Final Docs, 10-Part Demo Script & Slide Outline Prepared | **PASS** | [`README.md`](../README.md), [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md), [`PRESENTATION_OUTLINE.md`](PRESENTATION_OUTLINE.md) |
| Genuine Human Review Labels / Owner Video / Authorized External Dataset | **PENDING HUMAN OWNER** | Explicitly excluded from automation |

```powershell
# Reproducible startup from configured clone (Windows PowerShell)
$env:HF_HUB_DISABLE_XET = "1"
ollama serve                                            # Terminal 1 (with llama3.2:3b pulled)
.\.venv-1\Scripts\python.exe scripts\check_setup.py     # Verify artifacts & Ollama
.\scripts\run_backend.ps1                               # Terminal 2 -> http://127.0.0.1:8000
.\scripts\run_frontend.ps1                              # Terminal 3 -> http://127.0.0.1:5173
.\.venv-1\Scripts\python.exe -m pytest -v tests         # Automated backend suite
cd frontend; npm test -- --run; npm run build; cd ..    # Automated frontend suite & build
```
