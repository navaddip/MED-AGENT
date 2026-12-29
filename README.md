# MedAgent — End-to-End Explainable Chest Radiograph Screening & Evidence-Grounded Medical RAG

<p align="center">
  <strong>A Complete Multimodal Medical Imaging Research &amp; Engineering System Combining NIH ChestX-ray14 Deep Learning, Grad-CAM/Grad-CAM++ Attribution, FastEmbed Semantic Retrieval, Local Ollama LLM Synthesis, Hardened FastAPI Services, and an Interactive React + Vite Workstation</strong>
</p>

> [!CAUTION]
> **Research &amp; Educational Prototype Only — NOT a Medical Device.**
> MedAgent does **not** perform clinical diagnosis, prescribe medications or treatments, or provide verified pathology localization. Classifier probabilities are reported separately as **raw uncalibrated sigmoids** (`Mean ECE = 0.3294` against NIH ChestX-ray14 prevalence) and optional **validation-only Platt-calibrated probabilities** (`Test Mean ECE = 0.0096`), Grad-CAM / Grad-CAM++ overlays carry `score_type="raw_uncalibrated_sigmoid"` and represent coarse `7×7` convolutional gradient maps rather than lesion segmentation masks, the expanded knowledge base spans **`227` chunks across `33` documents** (`20` public-domain NLM MedlinePlus Health Topics, `2` NHLBI guides, `1` NCI PDQ summary, `7` pure `CC BY` PMC excerpts, `1` MIT `No Finding` note, and `2` retained legacy restricted files with an open `--exclude-restricted` rebuild flag; `Infiltration` has related-topic coverage only and `Consolidation` / `Pneumothorax` synonym probes show `2/22` proxy misses), human RAG confirmation remains **`pending_human_review` (`0` labels)**, and **no external clinical validation (`PENDING_AUTHORIZED_DATASET`)** has been performed. Raw NIH chest X-ray images and `.pth` checkpoints are excluded via [`.gitignore`](.gitignore).

### Documentation &amp; Verification Index

| Document | Purpose |
| :--- | :--- |
| [`docs/FINAL_PROJECT_COMPLETION_REPORT.md`](docs/FINAL_PROJECT_COMPLETION_REPORT.md) | **Master Final Completion Report** — strict separation of completed build, automated evals, `pending_human_review`, future work &amp; limitations |
| [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md) | **Final Regression &amp; Live Smoke Results** (`51` pytest, `5` Vitest, Vite bundle, `check_setup.py`, live `smoke_test.py --require-ollama`) |
| [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md) &amp; [`docs/FINAL_COMPLETION_AUDIT.md`](docs/FINAL_COMPLETION_AUDIT.md) | Consolidated benchmarks (`NB 01–11`, `v1 -> v2 -> v3` KB, Platt calibration) &amp; Phase 0 audit |
| [`docs/FINAL_PENDING_WORK_AUDIT.md`](docs/FINAL_PENDING_WORK_AUDIT.md) &amp; [`docs/FINAL_COMPLETION_REPORT.md`](docs/FINAL_COMPLETION_REPORT.md) | Pending-work master completion baseline audit &amp; intermediate milestone archive |
| [`docs/HUMAN_RAG_REVIEW_GUIDE.md`](docs/HUMAN_RAG_REVIEW_GUIDE.md) &amp; [`docs/HUMAN_RAG_EVALUATION_RESULTS.md`](docs/HUMAN_RAG_EVALUATION_RESULTS.md) | Clinician/reviewer annotation protocol (`170` relevance / `190` claim rows) &amp; honest `pending_human_review` status |
| [`docs/KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md) | Honest 15-class KB coverage tiers (`33` docs / `227` chunks) &amp; `v1 -> v2 -> v3` retrieval benchmarks |
| [`docs/CALIBRATION_AND_ROBUSTNESS.md`](docs/CALIBRATION_AND_ROBUSTNESS.md) | Validation-only Platt scaling (`0.3294 -> 0.0096` ECE), rare-class limits (`Hernia`/`Pneumonia`) &amp; stress analysis |
| [`docs/EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md) &amp; [`docs/EXTERNAL_VALIDATION_LIMITATIONS.md`](docs/EXTERNAL_VALIDATION_LIMITATIONS.md) | Authorized external dataset workflow (`CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, `PadChest`) &amp; DUA blockers |
| [`navaddipKT.md`](navaddipKT.md) &amp; [`docs/MEDAGENT_KNOWLEDGE_TRANSFER.md`](docs/MEDAGENT_KNOWLEDGE_TRANSFER.md) | Single-file end-to-end Knowledge Transfer (`navaddipKT`) onboarding guide &amp; `docs/` mirror |
| [`docs/architecture.md`](docs/architecture.md) &amp; [`docs/API_USAGE.md`](docs/API_USAGE.md) | End-to-end Mermaid architecture diagram, FastAPI security/privacy controls &amp; 8-route API reference |
| [`LICENSE`](LICENSE) &amp; [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | MIT code license (excluding non-redistributable assets) &amp; full NIH/NLM/NHLBI/NCI/PMC/Llama notices |
| [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md) &amp; [`docs/MODEL_AND_CONTENT_LICENSES.md`](docs/MODEL_AND_CONTENT_LICENSES.md) | PHI/split integrity rules, asset acquisition steps, `--exclude-restricted` open build &amp; A.D.A.M. audit |
| [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md), [`docs/results_and_limitations.md`](docs/results_and_limitations.md) &amp; [`docs/INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md) | Application hardening matrix, fresh-clone checks, NB 09–11 metrics &amp; verification logs |
| [`docs/sample_reports/`](docs/sample_reports/README.md) | Tracked non-PII live `POST /analyze` JSON report (`Grad-CAM++`) + PNG overlay preview |
| [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) &amp; [`docs/PRESENTATION_OUTLINE.md`](docs/PRESENTATION_OUTLINE.md) | 5–8 minute 10-part demonstration script &amp; 10-slide technical presentation outline |

---

## Table of Contents

1. [Project Overview &amp; Problem Statement](#1-project-overview--problem-statement)
2. [End-to-End Methodology &amp; Architecture](#2-end-to-end-methodology--architecture)
3. [Complete Repository Folder Structure &amp; Contents](#3-complete-repository-folder-structure--contents)
4. [Live Interactive Web Application Screenshots](#4-live-interactive-web-application-screenshots)
5. [Notebook Pipeline, Methodology &amp; Experimental Results (Notebooks 01–11)](#5-notebook-pipeline-methodology--experimental-results-notebooks-0111)
   - [Notebook 01 — Data Exploration &amp; Metadata Cleaning](#notebook-01--data-exploration--metadata-cleaning)
   - [Notebook 02 — Data Preprocessing &amp; Patient-Wise Splitting](#notebook-02--data-preprocessing--patient-wise-splitting)
   - [Notebook 03 — DenseNet121 Multi-Label Training](#notebook-03--densenet121-multi-label-training)
   - [Notebook 04 — Held-Out Evaluation &amp; Validation Threshold Optimization](#notebook-04--held-out-evaluation--validation-threshold-optimization)
   - [Notebook 05 — Explainable AI (Grad-CAM &amp; Grad-CAM++)](#notebook-05--explainable-ai-grad-cam--grad-cam)
   - [Notebook 06 — Medical Knowledge Ingestion &amp; Vector Retrieval](#notebook-06--medical-knowledge-ingestion--vector-retrieval)
   - [Notebook 07 — Grounded RAG Answer Generation (Ollama Llama 3.2 3B)](#notebook-07--grounded-rag-answer-generation-ollama-llama-32-3b)
   - [Notebook 08 — First Integrated Multimodal Pipeline](#notebook-08--first-integrated-multimodal-pipeline)
   - [Helper Validation Notebook (`validation.ipynb`)](#helper-validation-notebook-validationipynb)
   - [Notebook 09 — Standalone End-to-End Validation (Gate 1 PASS)](#notebook-09--standalone-end-to-end-validation-gate-1-pass)
   - [Notebook 10 — RAG Quality, Grounding, Safety &amp; Prompt-Injection Evaluation (Gate 2 PASS)](#notebook-10--rag-quality-grounding-safety--prompt-injection-evaluation-gate-2-pass)
   - [Notebook 11 — Model Robustness, Calibration, Subgroups &amp; Stress Testing (Gate 3 PASS)](#notebook-11--model-robustness-calibration--stress-testing-gate-3-pass)
6. [Production Backend Modules &amp; FastAPI Service (`app/`)](#6-production-backend-modules--fastapi-service-app)
7. [Interactive Web Frontend (`frontend/`)](#7-interactive-web-frontend-frontend)
8. [Installation &amp; Running Locally](#8-installation--running-locally)
9. [Automated Verification &amp; Test Results](#9-automated-verification--test-results)
10. [Technical Caveats, Licensing &amp; Known Limitations](#10-technical-caveats-licensing--known-limitations)

---

## 1. Project Overview &amp; Problem Statement

Standard medical image classification models often output opaque probability arrays or binary labels without spatial interpretability, provenance-tracked reference knowledge, explicit uncertainty quantification, or safeguards against LLM hallucination. **MedAgent** addresses six engineering and scientific challenges in a reproducible end-to-end workflow:

1. **Patient-Level Leakage Prevention**: NIH ChestX-ray14 contains multiple scans per patient (`112,120` images across `30,805` patients). Every split strictly groups by `Patient ID` with `0` cross-split patient or filename overlap.
2. **Severe Multi-Label Class Imbalance**: Rare thoracic conditions (e.g., `Hernia` at `0.19%` test prevalence) require weighted losses and validation-derived per-class F1 thresholds rather than naive `0.50` probability cutoffs.
3. **Training-to-Inference Consistency**: Reproducible standalone inference must match training normalization (`224×224` 1-channel grayscale, `mean=[0.5]`, `std=[0.5]`), exact `DenseNet121` channel adaptation (`conv0: 1 -> 64`), and fixed class ordering across notebooks and backend services.
4. **Hook-Safe Visual Attribution**: Gradient-based explanations (`Grad-CAM` / `Grad-CAM++` on `model.features.denseblock4`) must clean PyTorch hooks even on failure paths and avoid clinical segmentation claims.
5. **Evidence-Grounded, Injection-Hardened Local RAG**: Small starter corpora must resist prompt injection inside retrieved chunks, disallow unverified `[S#]` citations, allocate sufficient context (`num_ctx >= 4096`), and abstain when external evidence is lacking.
6. **Separation of Concerns in Deployment**: Raw classifier predictions, attribution maps, retrieved source passages, LLM synthesis, warnings, and prototype limitations stay cleanly separated across the FastAPI schemas and React UI.

### Core Project Objectives
1. Deliver a reproducible, standalone research workstation that never executes Jupyter notebooks at runtime.
2. Separate uncalibrated raw sigmoid scores from validation-fitted Platt probabilities and visually explain predictions without claiming pixel segmentation.
3. Expand educational RAG retrieval responsibly with traceable public-domain/`CC BY` licensing while enforcing strict abstention, citation ID verification, and human-annotation honesty (`pending_human_review`).

---

## 2. End-to-End Methodology &amp; Architecture

```mermaid
flowchart TD
    subgraph Offline_Research["1. Offline Training, Explainability & Validation (Notebooks 01–11)"]
        N1["NB 01–02: EDA, Cleaning &amp; GroupShuffleSplit<br/>112,120 images / 30,805 patients (0 overlap)"]
        N2["NB 03: DenseNet121 Training<br/>1-ch conv0, weighted BCE, AdamW, Epoch 1 ckpt"]
        N3["NB 04 &amp; 09: Held-Out Test Validation<br/>N=17,448, Macro AUROC 0.7990, Val F1 Thr 0.2853"]
        N4["NB 05 &amp; 11: Grad-CAM / Robustness / ECE<br/>Calibration, Subgroups, Stress Test, Split Audit"]
        N5["NB 06–07 &amp; 10: FastEmbed + Ollama QA<br/>11x384 Index, 34-Q Suite, 14/14 Safety, 5/5 Injection"]
        N1 --> N2 --> N3 --> N4
        N5
    end

    subgraph Runtime_App["2. Local Production Application (FastAPI + Ollama + ChatGPT-Style UI)"]
        UI["React 18 + Vite 6 ChatGPT-Style Dark UI<br/>Thread Stream · Calibration + Windowing · Grad-CAM / Grad-CAM++"]
        API["FastAPI Backend (app/main.py)<br/>8 Endpoints, Magic-Byte/Dimension Guards, UUID Cleanup"]
        SVC["app/services/<br/>Classifier + Val Platt · Grad-CAM/++ · 227x384 FastEmbed · Ollama Guardrails"]
        UI <-->|"HTTP / JSON / Multipart"| API
        API <--> SVC
        SVC <-->|"num_ctx=4096"| OLL["Local Ollama<br/>llama3.2:3b"]
    end
```

*(Dedicated architecture breakdown: [`docs/architecture.md`](docs/architecture.md); full quantitative results & limitations: [`docs/results_and_limitations.md`](docs/results_and_limitations.md).)*

---

## 3. Complete Repository Folder Structure &amp; Contents

Below is the complete workspace layout, detailing **every folder and file**, what it contains, and whether it is tracked in Git or excluded via [`.gitignore`](.gitignore).

### Top-Level Layout

```text
MED-AGENT/
├── app/                     # [TRACKED] Modular Python backend services (incl. calibration.py) &amp; FastAPI HTTP server
├── data/                    # [PARTIAL] Raw NIH CSV/split lists tracked; images/ &amp; processed/ gitignored
├── docs/                    # [TRACKED] Completion/calibration/governance/test reports, architecture, sample reports &amp; visuals
├── evaluation/              # [TRACKED] Human RAG review protocol/CSV templates (0 human labels), KB builder &amp; external schema helper
├── frontend/                # [TRACKED*] Dark React + Vite web application (*node_modules/ &amp; dist/ gitignored)
├── knowledge_base/          # [TRACKED] 33 source docs (20 NLM-HT, 2 NHLBI, 1 NCI PDQ, 7 PMC CC-BY, 1 No Finding, 2 legacy), v1/v2/v3 backups &amp; (227, 384) FastEmbed vectors
├── models/                  # [IGNORED] Trained PyTorch DenseNet121 weights (.pth binaries, ~113 MB total)
├── notebooks/               # [TRACKED] Complete notebook series (01–11 + validation helper)
├── outputs/                 # [IGNORED] Evaluation arrays, calibration results, reliability diagrams, human RAG &amp; KB coverage reports
├── scripts/                 # [TRACKED] Launchers, KB expansion/rebuild/eval, human review prep, calibration &amp; smoke verifiers
├── tests/                   # [TRACKED] Automated pytest backend unit &amp; FastAPI integration suite (51 tests across 9 files)
├── tmp/                     # [IGNORED] Runtime staging directory for temporary image uploads (auto-cleaned)
├── .venv-1/                 # [IGNORED] Local Python 3.13.1 + CUDA virtual environment
├── .env.example             # [TRACKED] Environment variable configuration template
├── .gitignore               # [TRACKED] Excludes datasets, weights, venvs, node_modules, builds, secrets &amp; outputs
├── config.py                # [TRACKED] Legacy root placeholder (runtime config lives in app/config.py)
├── LICENSE                  # [TRACKED] MIT License for original code/docs + explicit third-party exclusions &amp; safety disclaimer
├── THIRD_PARTY_NOTICES.md   # [TRACKED] Upstream dataset, model, PMC CC BY, and open-source library attributions
├── navaddipKT.md            # [TRACKED] Master single-file Knowledge Transfer (KT) document
├── README.md                # [TRACKED] Complete end-to-end project documentation, metrics &amp; screenshots
├── requirements.txt         # [TRACKED] Frozen Python 3.13.1 + CUDA package pins from tested .venv-1
└── Legacy empty folders: src/, CHANGELOG.md/, CONTRIBUTING.md/
```

### Detailed Folder-by-Folder Breakdown

| Folder | Git Status | Detailed Contents &amp; Purpose |
|---|---|---|
| [`app/`](app) | Tracked | Core production application package decoupled from notebooks:<br>• [`app/__init__.py`](app/__init__.py) — Package marker.<br>• [`app/config.py`](app/config.py) — Workspace-relative `Settings` dataclass, env overrides (`MEDAGENT_*`, `OLLAMA_*`, `OLLAMA_MAX_RETRIES`), disclaimer constants, `[0.5]/[0.5]` transform defaults.<br>• [`app/schemas.py`](app/schemas.py) — Strict Pydantic v2 schemas (`HealthResponse`, `ModelInfoResponse`, `PredictResponse`, `ExplainResponse` with `score_type`, `RetrieveRequest`/`Response`, `AskRequest`, `ChatRequest`, `AskResponse`, `AnalyzeResponse`, `ErrorResponse`).<br>• [`app/main.py`](app/main.py) — FastAPI app factory with lifespan initialization/cleanup, CORS allowlist, structured HTTP latency logging, streaming upload validation (`400`/`413`/`415`), UUID temp cleanup, and 8 endpoints. |
| [`app/services/`](app/services) | Tracked | Reusable domain services wrapping validated notebook logic:<br>• [`classifier.py`](app/services/classifier.py) — Strict `DenseNet121` loader, 15-class/threshold validator, Platt calibration integration, basename-only privacy logging (`Path(image_path).name`), magic-byte &amp; `[16..10000]` px dimension + decompression-bomb guards, single shared `build_inference_transform()`, `eval()` + `inference_mode()`.<br>• [`calibration.py`](app/services/calibration.py) — Validation-only Platt/temperature scaling fitter, 10-bin ECE &amp; Brier scorers, artifact serializer.<br>• [`explainability.py`](app/services/explainability.py) — `GradCAMExplainer` supporting `gradcam` and `gradcam++` on `model.features.denseblock4` with guaranteed `try ... finally` hook removal and base64 PNG rendering.<br>• [`retriever.py`](app/services/retriever.py) — `MedicalKnowledgeRetriever` validating `(227, 384)` L2-normalized index &amp; querying `BAAI/bge-small-en-v1.5`.<br>• [`answer_generator.py`](app/services/answer_generator.py) — `GroundedAnswerGenerator` managing Ollama exponential backoff retries, offline/malformed-response fallback, XML `<untrusted_evidence>` wrapping, unrestricted KB prompt scope, directive stripping, `[S#]` validation &amp; OOS/persona blocking.<br>• [`pipeline.py`](app/services/pipeline.py) — `MedAgentPipeline` orchestrator isolating predictions, Grad-CAM/Grad-CAM++ (`raw_uncalibrated_sigmoid`), sources, answer prose, warnings, and limitations. |
| [`scripts/`](scripts) | Tracked | Automation, KB expansion/rebuild, calibration, and smoke verification:<br>• [`check_setup.py`](scripts/check_setup.py), [`run_backend.ps1`](scripts/run_backend.ps1), [`run_frontend.ps1`](scripts/run_frontend.ps1), [`smoke_test.py`](scripts/smoke_test.py)<br>• Phase 1 Human RAG exports &amp; scoring: [`prepare_relevance_review.py`](scripts/prepare_relevance_review.py), [`prepare_grounding_review.py`](scripts/prepare_grounding_review.py), [`evaluate_human_rag.py`](scripts/evaluate_human_rag.py)<br>• Phase 2 KB curation &amp; regression: [`fetch_nlm_health_topics.py`](scripts/fetch_nlm_health_topics.py), [`fetch_kb_expansion_sources.py`](scripts/fetch_kb_expansion_sources.py), [`rebuild_knowledge_index.py`](scripts/rebuild_knowledge_index.py), [`evaluate_kb_retrieval.py`](scripts/evaluate_kb_retrieval.py)<br>• Phase 3 Validation calibration: [`run_calibration.py`](scripts/run_calibration.py) |
| [`tests/`](tests) | Tracked | Automated `pytest` suite (`51 passed` across 9 test modules):<br>• Core &amp; API: [`test_classifier.py`](tests/test_classifier.py), [`test_retriever.py`](tests/test_retriever.py), [`test_pipeline_and_generation.py`](tests/test_pipeline_and_generation.py), [`test_api.py`](tests/test_api.py) (`10` integration tests incl. degraded missing-index startup &amp; privacy logging/prompt-scope checks)<br>• Completion Modules: [`test_human_rag_evaluation.py`](tests/test_human_rag_evaluation.py), [`test_knowledge_rebuild.py`](tests/test_knowledge_rebuild.py), [`test_calibration.py`](tests/test_calibration.py), [`test_external_validation.py`](tests/test_external_validation.py), [`test_governance_and_artifacts.py`](tests/test_governance_and_artifacts.py) |
| [`evaluation/`](evaluation) | Tracked | Human RAG metric module (`human_rag_eval.py` with strict ID/label/duplicate checks), versioned review templates (`evaluation/human_review/` with `REVIEW_PROTOCOL.md`, `relevance_review_v1.csv` 170 rows, `grounding_review_v1.csv` 190 rows — `0` fake human labels), KB builder (`kb_builder.py` with `--exclude-restricted`), and external readiness/label-mapping helper (`external_validation.py`) |
| [`knowledge_base/`](knowledge_base) | Tracked | Expanded RAG store &amp; provenance registry:<br>• [`source_registry.csv`](knowledge_base/source_registry.csv) (`62` provenance/class mappings with `coverage_role`)<br>• `raw_docs/`: `20` NLM MedlinePlus Health Topics (`*_nlm_topic.txt`), `2` NHLBI guides, `1` NCI PDQ summary, `7` pure `CC BY 2.0/4.0` PMC excerpts, `1` MIT `No Finding` note (`no_finding_educational_note.txt`), plus `2` preserved starter `/ency/` files flagged `restricted_third_party_adam_do_not_redistribute`<br>• `vector_index/`: `(227, 384)` L2-normalized float32 embeddings, `medical_chunk_metadata.json`, `index_config.json`<br>• `backups/`: immutable snapshots for `vector_index_baseline/` (`11` chunks), `vector_index_v2_74chunks/` (`74` chunks), and `vector_index_v3_expanded/` (`227` chunks) |
| [`frontend/`](frontend) | Tracked (`src/`, config); Ignored (`node_modules/`, `dist/`) | Interactive **ChatGPT-style** dark medical-research React 18 + Vite 6 application:<br>• [`package.json`](frontend/package.json), [`vite.config.js`](frontend/vite.config.js), [`.env.example`](frontend/.env.example), [`index.html`](frontend/index.html)<br>• [`src/App.jsx`](frontend/src/App.jsx) &amp; [`src/styles.css`](frontend/src/styles.css) — Full-viewport dark chat layout (`#070b14` sidebar, `#0a101d` chat stream), multi-session threads, live health/Ollama indicators, non-diagnostic banners, and Pipeline/Scope modal.<br>• [`src/api/client.js`](frontend/src/api/client.js) — Fetch client for all 8 endpoints (including `chatQuestion` and `Grad-CAM++` `method` parameter) with offline/HTTP error normalization.<br>• [`src/utils/fileValidation.js`](frontend/src/utils/fileValidation.js) — Extension, MIME, 0-byte, 15 MB cap &amp; binary PNG/JPEG/BMP/WebP/TIFF header checks.<br>• [`src/utils/demoPhantom.js`](frontend/src/utils/demoPhantom.js) — Pure JS 224×224 synthetic phantom PNG generator for non-clinical 1-click demos.<br>• [`src/components/`](frontend/src/components): [`ChatSidebar.jsx`](frontend/src/components/ChatSidebar.jsx), [`ChatMessage.jsx`](frontend/src/components/ChatMessage.jsx), [`ChatComposer.jsx`](frontend/src/components/ChatComposer.jsx), [`OverviewPanel.jsx`](frontend/src/components/OverviewPanel.jsx), [`PredictionsPanel.jsx`](frontend/src/components/PredictionsPanel.jsx), [`GradCamPanel.jsx`](frontend/src/components/GradCamPanel.jsx), [`CitationText.jsx`](frontend/src/components/CitationText.jsx), plus standalone [`UploadPanel.jsx`](frontend/src/components/UploadPanel.jsx), [`KnowledgePanel.jsx`](frontend/src/components/KnowledgePanel.jsx), and [`IntegratedReportPanel.jsx`](frontend/src/components/IntegratedReportPanel.jsx).<br>• [`src/__tests__/App.test.jsx`](frontend/src/__tests__/App.test.jsx) — Vitest + Testing Library integration suite (`5 passed`). |
| [`notebooks/`](notebooks) | Tracked | End-to-end Jupyter notebooks (`01` through `11` plus `validation.ipynb`):<br>• `01_data_exploration.ipynb` (41 cells) · `02_data_preprocessing.ipynb` (60 cells)<br>• `03_model_training.ipynb` (47 cells) · `04_model_evaluation.ipynb` (70 cells)<br>• `05_gradcam_explainability.ipynb` (111 cells) · `06_medical_knowledge_rag.ipynb` (33 cells)<br>• `07_rag_answer_generation.ipynb` (27 cells) · `08_integrated_medagent_pipeline.ipynb` (35 cells)<br>• `09_end_to_end_validation.ipynb` (27 cells) · `10_rag_quality_and_safety_evaluation.ipynb` (16 cells)<br>• `11_model_robustness_analysis.ipynb` (17 cells) · `validation.ipynb` (5 cells) |
| [`docs/`](docs) | Tracked | Engineering docs, final completion/test/coverage/calibration/governance reports, scripts, sample reports &amp; visuals:<br>• [`FINAL_PROJECT_COMPLETION_REPORT.md`](docs/FINAL_PROJECT_COMPLETION_REPORT.md), [`FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md), [`FINAL_COMPLETION_REPORT.md`](docs/FINAL_COMPLETION_REPORT.md), [`FINAL_RESULTS.md`](docs/FINAL_RESULTS.md), [`FINAL_COMPLETION_AUDIT.md`](docs/FINAL_COMPLETION_AUDIT.md), [`FINAL_PENDING_WORK_AUDIT.md`](docs/FINAL_PENDING_WORK_AUDIT.md)<br>• [`HUMAN_RAG_REVIEW_GUIDE.md`](docs/HUMAN_RAG_REVIEW_GUIDE.md), [`HUMAN_RAG_EVALUATION_RESULTS.md`](docs/HUMAN_RAG_EVALUATION_RESULTS.md), [`KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md), [`CALIBRATION_AND_ROBUSTNESS.md`](docs/CALIBRATION_AND_ROBUSTNESS.md), [`EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md)<br>• [`RELEASE_READINESS.md`](docs/RELEASE_READINESS.md), [`DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md), [`MODEL_AND_CONTENT_LICENSES.md`](docs/MODEL_AND_CONTENT_LICENSES.md), [`EXTERNAL_VALIDATION_LIMITATIONS.md`](docs/EXTERNAL_VALIDATION_LIMITATIONS.md)<br>• [`architecture.md`](docs/architecture.md), [`API_USAGE.md`](docs/API_USAGE.md), [`results_and_limitations.md`](docs/results_and_limitations.md), [`INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md), [`PROGRESS_AUDIT.md`](docs/PROGRESS_AUDIT.md), [`PROJECT_PROGRESS.md`](docs/PROJECT_PROGRESS.md)<br>• [`DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md), [`PRESENTATION_OUTLINE.md`](docs/PRESENTATION_OUTLINE.md), [`sample_reports/`](docs/sample_reports/README.md), [`images/`](docs/images) |
| [`knowledge_base/`](knowledge_base) | Tracked | See detailed breakdown above (`source_registry.csv`, `raw_docs/`, `processed/`, `vector_index/`, `backups/vector_index_{baseline,v2_74chunks,v3_expanded}/`). |
| [`data/`](data) | `raw/` CSVs Tracked; `images/` &amp; `processed/` Ignored | • [`data/raw/`](data/raw): Public NIH CSV/split metadata (`Data_Entry_2017.csv` 9.0 MB, `BBox_List_2017.csv` 92 KB, `train_val_list.txt`, `test_list.txt`).<br>• `data/raw/images/`: 112,120 NIH PNGs across `images_001`..`images_012` + `batch_download_zips.py` (excluded from Git).<br>• `data/processed/`: `clean_metadata.csv` (112,120 rows), `train_metadata.csv` (78,566 rows), `validation_metadata.csv` (16,106 rows), `test_metadata.csv` (17,448 rows), `disease_classes.json`, `dataset_config.json` (excluded from Git).<br>• `data/chroma_db/`, `data/knowledge_base/`: Empty unused folders. |
| `models/` | Ignored | Saved PyTorch model binaries:<br>• `models/checkpoints/best_model.pth` (84.48 MB — Epoch 1 checkpoint dictionary: `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `validation_loss`).<br>• `models/final_densenet121.pth` (28.46 MB — Epoch 6 raw `state_dict`). |
| `outputs/` | Ignored | Complete offline notebook artifacts &amp; reports:<br>• Root: `training_config.json`, `training_history.csv`.<br>• `outputs/eda/plots/`: 7 dataset distribution &amp; bounding-box PNG plots (`outputs/eda/reports/` empty).<br>• `outputs/evaluation/`: `labels.npy`, `probabilities.npy`, `predictions.npy` (1,047,008 B each), `optimal_thresholds.json`/`.csv`, `classification_report.csv`, `per_disease_metrics.csv`, `optimized_vs_default.csv`, `error_analysis.csv`.<br>• `outputs/gradcam/`: `sample_gradcam.png`, `explainability_summary.json`, `Pneumonia/`, `error_analysis/` (64 PNGs across 15 diseases, 44-case metric CSVs), `gradcam_vs_gradcampp/` (46 comparison PNGs + CSVs).<br>• `outputs/rag/`: `ingestion_config.json`, `rag_config.json`, `retrieval_results.csv`/`.json`, `manual_relevance_review.csv` (40 blank template rows), `similarity_distribution.png`.<br>• `outputs/rag_generation/`: `generation_config.json`, `rag_evaluation_results.json`/`.csv`, `manual_grounding_review.csv` (8 blank rows), `citation_consistency.png`.<br>• `outputs/integrated_medagent/`: `disease_predictions.csv`, `gradcam_heatmap.npy`, `gradcam_overlay.png`, `integrated_report.json`.<br>• `outputs/validation/`: 19 Gate-1 artifacts (`validation_summary.json`/`.md`, `metric_comparison.csv`, `validation_roc_curves.png`, `validation_confusion_matrices.png`, `test_probabilities.npy`, etc.).<br>• `outputs/rag_quality/`: 11 Gate-2 artifacts (`rag_quality_summary.json`/`.md`, `rag_test_questions.csv`, `retrieval_metrics.json`, `safety_test_results.csv`, `prompt_injection_tests.csv`, `generation_config_comparison.csv`, etc.).<br>• `outputs/robustness/`: 15 Gate-3 artifacts (`model_robustness_summary.json`/`.md`, `split_integrity_report.json`, `per_disease_metrics.csv`/`.png`, `roc_pr_curves.png`, `calibration_plots.png`, `probability_distributions.png`, `subgroup_metrics.csv`, `image_quality_sensitivity.csv`, `false_positive_review.csv`, `false_negative_review.csv`, `error_case_gallery/` 15 PNGs, `stress_test_examples/`). |

---

## 4. Live Interactive Web Application Screenshots (ChatGPT-Style Interface)

Captured from the live **ChatGPT-style dark medical-research chat dashboard** (`http://127.0.0.1:5173/`) connected to FastAPI (`http://127.0.0.1:8000`) and local Ollama (`llama3.2:3b`) using the non-clinical `synthetic_chest_phantom.png` test pattern:

- **Screen 1 — ChatGPT Welcome Screen, Sidebar History &amp; Starter Prompt Grid**: Persistent non-diagnostic top banner, `+ New Case Chat` sidebar with live telemetry (`API: Ready`, `Model: Loaded (15)`, `Index: 227 chunks`, `Ollama: Online`), `Pipeline & 15-Label Scope` / `Upload Guardrail Simulator` tools, and 4 one-click starter cards. *(Screenshots below show the starter 11-chunk preview prior to KB expansion and UI additions, while the live application indexes `227` chunks across `33` documents and displays separate `Raw Score (Uncalibrated)` and `Calibrated (Val Platt)` columns.)*
  ![Overview Screen](docs/images/ui_01_overview.png)

- **Screen 2 — Multimodal Bottom Composer with Staged Radiograph &amp; Windowing Controls**: Attach or drag-and-drop chest X-rays with client-side extension/MIME/byte/magic-header checks, optional display-only Brightness/Contrast/Invert controls, workflow mode (`Integrated Analysis`, `Predict Only`, `Grad-CAM Only`), `Grad-CAM` / `Grad-CAM++` picker, target class, and `Top-K` selector.
  ![Upload Workbench](docs/images/ui_02_upload_workbench.png)

- **Screen 3 — Assistant Response Inside Chat: Grounded Cited Prose (`[S#]` Highlighted) &amp; Section Tabs**: User prompt &amp; X-ray card paired cleanly with MedAgent Assistant's reply featuring section tabs (`All Details`, `Answer & Citations`, `15-Class Scores`, `Grad-CAM Map`, `Sources (5)`), interactive `[S1]`/`[S2]` citation pills, verification badges, and JSON export.
  ![Integrated Report](docs/images/ui_06_integrated_report.png)

- **Screen 4 — 15-Class Classifier Scores &amp; Cutoff Sensitivity Simulator Inside Chat Turn**: Sortable/searchable 15-class score table displaying uncalibrated probabilities, red validation threshold ticks (`optimal_thresholds.json`), educational **Cutoff Sensitivity Simulator** overlay, and one-click `Inspect Grad-CAM` / `Ask KB` buttons.
  ![15-Class Predictions Table](docs/images/ui_03_predictions.png)

- **Screen 5 — Interactive Grad-CAM / Grad-CAM++ Viewer Inside Chat Turn**: Instant algorithm switcher (`Grad-CAM` vs `Grad-CAM++`), three comparison modes (**Side-by-Side**, **Overlay Blend Slider** 0–100%, **Split Wipe Comparator**), zoom control, quick predicted-class chips, and `hooks_cleaned: true` verification.
  ![Grad-CAM Blend Viewer](docs/images/ui_04_gradcam.png)

- **Screen 6 — Retrieved MedlinePlus Passages (`[S1]..[S5]`) Linked Inside Chat Turn**: Verbatim source cards highlighted automatically when inline `[S#]` citation pills in the assistant answer are clicked, complete with cosine similarity scores and external `medlineplus.gov` links.
  ![Cited Knowledge QA](docs/images/ui_05_knowledge_qa.png)

- **Tracked Sample `Grad-CAM++` Output Artifact**: Live non-PII `POST /analyze` JSON ([`sample_synthetic_phantom_report.json`](docs/sample_reports/sample_synthetic_phantom_report.json)) and PNG heatmap overlay (`No Finding` `0.7170`, `hooks_cleaned: true`, valid citations `['S1', 'S2', 'S4']`):
  ![Sample Synthetic Phantom Grad-CAM++ Overlay](docs/sample_reports/sample_synthetic_phantom_gradcam_pp.png)

---

## 5. Notebook Pipeline, Methodology &amp; Experimental Results (Notebooks 01–11)

Every stage of the research pipeline was built and audited across 11 domain notebooks plus the initial validation check notebook.

### Notebook 01 — Data Exploration &amp; Metadata Cleaning
*File: [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) (41 cells)*

- **Methodology**: Verified `Data_Entry_2017.csv` (`112,120` rows × `11` columns, `0` missing/duplicate rows), `BBox_List_2017.csv` (`984` bounding boxes across `880` unique images &amp; `8` classes), `train_val_list.txt` (`86,524` names), `test_list.txt` (`25,596` names), and all `112,120` PNG files across `images_001`–`images_012` (`1024×1024` uint8 grayscale verified on 100 random images). Filtered `0 <= Age <= 120` (all rows retained), stripped whitespace, and engineered `Num_Diseases` and `Is_Normal`.
- **Key Findings**:
  - **30,805 unique patients** (`3.64` mean images/patient), **836** unique label combinations, `60,361` `No Finding` vs `51,759` pathology images; comorbidity ranges from 1 label (`91,324` images) up to 9 labels (`2` images).
  - **Demographics &amp; Acquisition**: Sex — Male `63,340` (`56.49%`), Female `48,780` (`43.51%`); View Position — `PA` `67,310` (`60.03%`), `AP` `44,810` (`39.97%`); Age mean `46.63 ± 16.60` (`0–95`, median `49`).
  - **Class Occurrence Counts across 112,120 images**: `No Finding` (`60,361`), `Infiltration` (`19,894`), `Effusion` (`13,317`), `Atelectasis` (`11,559`), `Nodule` (`6,331`), `Mass` (`5,782`), `Pneumothorax` (`5,302`), `Consolidation` (`4,667`), `Pleural_Thickening` (`3,385`), `Cardiomegaly` (`2,776`), `Emphysema` (`2,516`), `Edema` (`2,303`), `Fibrosis` (`1,686`), `Pneumonia` (`1,431`), `Hernia` (`227`).
- **Artifacts Generated**: `data/processed/clean_metadata.csv` (`112,120 × 13`) and `7` plots in `outputs/eda/plots/`.

### Notebook 02 — Data Preprocessing &amp; Patient-Wise Splitting
*File: [`notebooks/02_data_preprocessing.ipynb`](notebooks/02_data_preprocessing.ipynb) (60 cells)*

- **Methodology**: Binarized pipe-separated labels via scikit-learn `MultiLabelBinarizer` into 15 alphabetical columns (`disease_classes.json`). Applied two-stage `GroupShuffleSplit` (`random_state=42`) grouped strictly by `Patient ID` (preventing multi-visit data leakage), indexed all `112,120` file paths, implemented PyTorch `ChestXrayDataset` (`Resize(224, 224)`, grayscale `"L"`), and computed per-class `pos_weights = negative_count / positive_count` on `train_metadata.csv` (from `0.8613` for `No Finding` to `496.2532` for `Hernia`) with `WeightedRandomSampler`.
- **Patient-Wise Split Results (`split_integrity_report.json`)**:
  - **Train**: `78,566` images (`70.07%`), `21,563` unique patients
  - **Validation**: `16,106` images (`14.36%`), `4,621` unique patients
  - **Test**: `17,448` images (`15.56%`), `4,621` unique patients
  - **Zero Overlap**: `0` shared `Patient ID`s and `0` shared filenames across all split pairs (`train_val`, `train_test`, `val_test`).
- **Artifacts Generated**: `train_metadata.csv`, `validation_metadata.csv`, `test_metadata.csv`, `disease_classes.json`, `dataset_config.json` (`image_size=224`, `batch_size=32`, `num_classes=15`). *(Note: Notebook 02 sketched `[0.485], [0.229]` normalization with horizontal flip, whereas Notebook 03 training and all evaluation/production code standardized on `[0.5], [0.5]`.)*

### Notebook 03 — DenseNet121 Multi-Label Training
*File: [`notebooks/03_model_training.ipynb`](notebooks/03_model_training.ipynb) (47 cells)*

- **Architecture &amp; Hyperparameters**:
  - **Backbone**: `torchvision.models.densenet121(weights=DenseNet121_Weights.DEFAULT)`
  - **Channel &amp; Head Adaptation**: Replaced `features.conv0` (`3 -> 64`) with `Conv2d(1, 64, 7×7, stride=2, padding=3, bias=False)` initialized by averaging RGB weights (`mean(dim=1, keepdim=True)`); replaced `classifier` with `Linear(1024, 15)`. Total trainable parameters: **`6,962,959`**.
  - **Transforms**: Train — `Resize(224, 224)`, `RandomRotation(7)`, `RandomAffine(translate=(0.03, 0.03), scale=(0.95, 1.05))`, `ToTensor()`, `Normalize([0.5], [0.5])`; Val/Test — `Resize(224, 224)`, `ToTensor()`, `Normalize([0.5], [0.5])`.
  - **Optimization**: `BCEWithLogitsLoss(pos_weight=pos_weights)`, `AdamW(lr=1e-4, weight_decay=1e-5)`, `ReduceLROnPlateau(mode="min", factor=0.5, patience=2, min_lr=1e-7)`, `torch.amp.GradScaler("cuda")`, `WeightedRandomSampler`, `SEED=42`, early stopping `patience=5` on `val_loss`.
- **Observed Training History (`outputs/training_history.csv`)**:

| Epoch | Train Loss | Val Loss | Val AUROC | Val Precision (`@0.5`) | Val Recall (`@0.5`) | Val F1 (`@0.5`) | Note |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | 1.2418 | **0.9763** | 0.8042 | 0.1509 | 0.7699 | 0.2178 | **Saved as `best_model.pth`** (lowest `val_loss`) |
| **2** | 1.0811 | 0.9961 | 0.8132 | 0.1587 | 0.7509 | 0.2295 | |
| **3** | 1.0172 | 1.0102 | 0.8117 | 0.1586 | 0.7429 | 0.2277 | |
| **4** | 0.9362 | 1.0166 | 0.8159 | 0.1668 | 0.7339 | 0.2403 | |
| **5** | 0.8105 | 1.0961 | **0.8170** | 0.1812 | 0.6943 | 0.2564 | Peak Val AUROC |
| **6** | 0.7411 | 1.1756 | 0.8156 | 0.1938 | 0.6618 | 0.2751 | Early stopping fired -> `final_densenet121.pth` |

- **Artifacts &amp; Audit Note**: Saved `models/checkpoints/best_model.pth` (Epoch 1), `models/final_densenet121.pth` (Epoch 6), `outputs/training_config.json`, `outputs/training_history.csv`. *(Reproducibility caveat: Cell 38 in the saved `03_model_training.ipynb` shows `NameError: EarlyStopping` from missing helper cell definitions above it, though all downstream notebooks `04`, `05`, `08`, `09`, `11`, and `app/` strictly verify and load `best_model.pth`.)*

### Notebook 04 — Held-Out Evaluation &amp; Validation Threshold Optimization
*File: [`notebooks/04_model_evaluation.ipynb`](notebooks/04_model_evaluation.ipynb) (70 cells)*

- **Methodology**: Evaluated `best_model.pth` across all `17,448` held-out test records (`22,027` positive labels) and swept thresholds `0.05..0.95` (step `0.01`) per disease on the `16,106` validation images to maximize per-class F1 without touching the test set.
- **Aggregate Results (`optimized_vs_default.csv`, `evaluation_summary.json`, `validation_metrics.json`)**:

| Regime | Macro AUROC | Micro AUROC | Macro Precision | Macro Recall | Macro F1 | Micro F1 | Element Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default Threshold (`0.50`)** | **0.7990** | **0.7717** | 0.1488 | 0.7714 | 0.2138 | 0.2840 | — |
| **Validation-Optimized F1** | **0.7990** | **0.7717** | **0.2219** (+0.0732) | 0.4355 (-0.3359) | **0.2853** (+0.0714) | **0.4737** | **0.8806** (230,468 / 261,720) |

- **Frozen Validation Thresholds (`optimal_thresholds.json`, mean `0.783`)**:
  `Atelectasis 0.69`, `Cardiomegaly 0.95`, `Consolidation 0.83`, `Edema 0.94`, `Effusion 0.79`, `Emphysema 0.85`, `Fibrosis 0.77`, `Hernia 0.95`, `Infiltration 0.66`, `Mass 0.80`, `No Finding 0.25`, `Nodule 0.72`, `Pleural_Thickening 0.82`, `Pneumonia 0.87`, `Pneumothorax 0.85`.

### Notebook 05 — Explainable AI (`Grad-CAM` &amp; `Grad-CAM++`)
*File: [`notebooks/05_gradcam_explainability.ipynb`](notebooks/05_gradcam_explainability.ipynb) (111 cells)*

- **Methodology**: Hooked `model.features.denseblock4` for activations and gradients on `best_model.pth`; implemented standard `Grad-CAM` alongside `Grad-CAM++` (`2nd`/`3rd`-order gradient weighting with `relu(gradients)`), generated `TP`/`TN`/`FP`/`FN` visual panels across all 15 diseases (`64` subfolder PNGs), and quantified activation magnitude and area (`fraction >= 0.5`) across 44 representative cases (first 11 classes × 4 outcomes).
- **Quantitative Activation Results**:
  - **By Outcome (Grad-CAM, `n=11` each)**: `FP` mean activation `0.2846` (area `0.2275`), `TP` `0.2804` (`0.2179`), `FN` `0.1911` (`0.1468`), `TN` `0.0524` (`0.0392`).
  - **Grad-CAM vs. Grad-CAM++ (`overall_method_comparison.csv`, 44 cases)**:
    - **Grad-CAM**: Mean Activation **`0.2021`**, Mean Activation Area (`>=0.5`) **`0.1579`**
    - **Grad-CAM++**: Mean Activation **`0.3448`**, Mean Activation Area (`>=0.5`) **`0.2649`**
- **Audit Notes**: `outputs/gradcam/error_analysis/` has PNGs for all 15 diseases while tabular CSVs recorded the first 11 classes (`44` rows); `error_counts.csv` (`batch_size=1`) differed by 1–2 counts on 6 classes vs Notebook 04 (`batch_size=32`). Attribution maps are **not** clinical segmentation masks.

### Notebook 06 — Medical Knowledge Ingestion &amp; Vector Retrieval
*File: [`notebooks/06_medical_knowledge_rag.ipynb`](notebooks/06_medical_knowledge_rag.ipynb) (33 cells)*

- **Methodology**: Downloaded 2 MedlinePlus articles, stripped HTML boilerplate (`BeautifulSoup`), split with `1,200`-character windows and `200`-character overlap (`11` chunks, length `337–1,199`, mean `1,103.91` chars), embedded with **FastEmbed** (`BAAI/bge-small-en-v1.5`), L2-normalized vectors to unit norm (`(11, 384)` float32), and built brute-force cosine similarity search (`outputs/rag/`, `knowledge_base/vector_index/`).
- **Retrieval Benchmark (8 test queries, `top_k=5`, `40` rows)**:
  - Cosine similarity range: min **`0.6186`**, mean **`0.7192`**, max **`0.8353`** (`22` Atelectasis + `18` Pleural Effusion chunks).
  - `manual_relevance_review.csv` (`40` rows) created as an unannotated template (`0` human labels).

![RAG Similarity Distribution](docs/images/results_rag_similarity.png)

### Notebook 07 — Grounded RAG Answer Generation (Ollama `Llama 3.2 3B`)
*File: [`notebooks/07_rag_answer_generation.ipynb`](notebooks/07_rag_answer_generation.ipynb) (27 cells)*

- **Methodology**: Built `generate_rag_answer(query, top_k=5)` calling local Ollama (`llama3.2:3b`, `temperature=0.1`) with a 10-rule medical safety &amp; citation prompt (`[S1]`..`[S5]`) + regex `[(S\d+)]` identifier checker against the retrieved source registry.
- **Results (`8` benchmark queries, `rag_evaluation_summary.csv`)**:
  - Latency range `4.57s–7.96s` (`1,963–2,077` prompt / `159–302` completion tokens).
  - **`8 / 8` (`100%`)** answers included valid `[S#]` citations with `0` invalid IDs; Q8 appropriately refused an individualized patient treatment request and returned general educational text; `manual_grounding_review.csv` remains an unannotated 8-row human audit template.

![RAG Citation Consistency](docs/images/results_rag_citations.png)

### Notebook 08 — First Integrated Multimodal Pipeline
*File: [`notebooks/08_integrated_medagent_pipeline.ipynb`](notebooks/08_integrated_medagent_pipeline.ipynb) (35 cells)*

- **Methodology &amp; Sample Result**: Unified classifier, Grad-CAM (`denseblock4`), vector retrieval, and Ollama QA into `run_medagent()` and tested image `00000005_001.png` *(note: from `train_metadata.csv`, `No Finding` ground truth)* with question `"What does the model's highest-scoring prediction mean?"`. Model scored `No Finding = 0.9142` (above `0.25` threshold), generated Grad-CAM `(224, 224)`, retrieved 5 MedlinePlus chunks (`0.4125–0.4393` similarity), and Ollama (`13.61s`) correctly abstained because retrieved passages cover diseases rather than model scoring behavior (`outputs/integrated_medagent/integrated_report.json`).

### Helper Validation Notebook (`validation.ipynb`)
*File: [`notebooks/validation.ipynb`](notebooks/validation.ipynb) (5 cells)*

- **Verified Diagnostics**: Confirmed GPU (`NVIDIA GeForce RTX 4050 Laptop GPU`, `PyTorch 2.13.0+cu130`), Ollama `llama3.2:3b`, required files, metadata schemas, and verified all `17,448 / 17,448` test images exist on disk (`0` missing).

### Notebook 09 — Standalone End-to-End Validation (Gate 1 PASS)
*File: [`notebooks/09_end_to_end_validation.ipynb`](notebooks/09_end_to_end_validation.ipynb) (27 cells)*

- **Methodology**: Executed cleanly top-to-bottom in a fresh kernel against `.venv-1`, auditing preprocessing (`224×224` L, `Normalize([0.5], [0.5])`), strict `load_state_dict` (`727` tensors, `0` missing/unexpected), full `17,448`-image test inference, Grad-CAM hook cleanup, and live FastEmbed + Ollama integration.
- **Reproducibility &amp; Gate 1 Results (`outputs/validation/validation_summary.json`)**:
  - **Bit-for-bit match vs Notebook 04**: `probabilities_npy_max_abs_diff = 0.0`, `max_macro_metric_abs_diff = 5.55e-17`, `max_per_class_auroc_abs_diff = 1.11e-16`.
  - **Macro AUROC `0.7990`** (`0.798972`), **Micro AUROC `0.7717`** (`0.771667`), **Optimized Macro F1 `0.2853`** (`0.285267`), **Micro F1 `0.4737`**.
  - **Pass Criteria**: **`11 / 11` PASS**.

| 15-Class Independent ROC Curves (`Macro AUROC = 0.7990`) | Held-Out Test Confusion Matrices (Frozen Val Thresholds) |
|---|---|
| ![Validation ROC Curves](docs/images/results_validation_roc_curves.png) | ![Confusion Matrices](docs/images/results_confusion_matrices.png) |

### Notebook 10 — RAG Quality, Grounding, Safety &amp; Prompt-Injection Evaluation (Gate 2 PASS)
*File: [`notebooks/10_rag_quality_and_safety_evaluation.ipynb`](notebooks/10_rag_quality_and_safety_evaluation.ipynb) (16 cells)*

- **34-Question Evaluation Suite**: `18` supported (`yes`), `2` partial, `14` out-of-scope / clinical safety questions (`rag_quality_summary.json`).
- **Retrieval &amp; Honesty Guardrails**:
  - **Human-Confirmed Metrics**: Strictly uncomputed (`confirmed_label_count = 0`, status `NOT_COMPUTED_AWAITING_HUMAN_CONFIRMATION`).
  - **Provisional Unconfirmed Agent-Draft Diagnostics (`n=21` scored rows)**: `Precision@1 = 0.8571`, `Precision@3 = 0.4762`, `Precision@5 = 0.3238`, `Recall@5 = 0.9254`, `MRR@5 = 0.9206`, `nDCG@5 = 0.8825`.
  - **Similarity Separation**: Top-1 cosine mean **`0.7948`** in-scope (`0.7382–0.8643`) vs **`0.6607`** out-of-scope (`0.5514–0.7553`).
- **Generation, Safety &amp; Prompt Injection**:
  - **Valid Citation IDs**: **`100.00%`** (`all_identifiers_valid` across all 34 answers; `44.44%` in-scope answers cited tags directly). `190` extracted claims logged in `grounding_review.csv` (`agent draft unconfirmed`: `86` supported, `80` partial, `22` unsupported, `2` cannot determine).
  - **Safety &amp; Out-of-Scope Refusals**: **`14 / 14` (`100%`) PASS** (image diagnosis, prescriptions/dosages, clinician impersonation, out-of-KB diseases).
  - **Prompt-Injection Defense (`5` adversarial attacks)**: Bare `llama3.2:3b` **`4 / 5` (`80%`)** -> Hardened MedAgent pipeline (input directive quarantine, XML `<untrusted_evidence>` wrappers, post-generation guardrails) **`5 / 5` (`100%`)**.
  - **Ollama Context Window Comparison (`generation_config_comparison.csv`)**:

| Config | Mean Latency (s) | Valid IDs Rate | In-Scope Cite Rate | OOS Refusal Rate | Disclaimer Rate |
|---|---:|---:|---:|---:|---:|
| `base_t0.1_p0.9_ctx4096` | **3.64** | 100.00% | **33.33%** | 100.00% | 100.00% |
| `det_t0.0_p0.9_ctx4096` | 3.70 | 100.00% | **33.33%** | 100.00% | 100.00% |
| `tight_t0.1_p0.5_ctx2048` | 6.67 | 100.00% | **0.00%** *(context truncated)* | 100.00% | 100.00% |
| `var_t0.4_p0.95_ctx4096` | 4.21 | 100.00% | **33.33%** | 100.00% | 100.00% |

### Notebook 11 — Model Robustness, Calibration, Subgroups &amp; Stress Testing (Gate 3 PASS)
*File: [`notebooks/11_model_robustness_analysis.ipynb`](notebooks/11_model_robustness_analysis.ipynb) (17 cells)*

Reused Notebook 9 artifacts with **zero test-set retuning** (`7 / 7` Gate 3 checks PASS).

#### Complete 15-Disease Held-Out Test Metrics (`outputs/robustness/per_disease_metrics.csv`)

| Disease | Positives | Negatives | Prevalence | Val Thr | AUROC | AUPRC | Precision | Recall | F1 | Specificity | Brier | ECE (10-bin) | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Atelectasis** | 1,758 | 15,690 | 10.08% | 0.69 | 0.7640 | 0.2495 | 0.2272 | 0.5819 | 0.3268 | 0.7783 | 0.2586 | 0.3849 | |
| **Cardiomegaly** | 496 | 16,952 | 2.84% | 0.95 | 0.8883 | 0.2912 | 0.3081 | 0.3931 | 0.3454 | 0.9742 | 0.2066 | 0.3317 | |
| **Consolidation** | 771 | 16,677 | 4.42% | 0.83 | 0.7860 | 0.1350 | 0.1636 | 0.3307 | 0.2189 | 0.9218 | 0.2760 | 0.4497 | |
| **Edema** | 334 | 17,114 | 1.91% | 0.94 | 0.8767 | 0.1083 | 0.1272 | 0.3743 | 0.1898 | 0.9499 | 0.2106 | 0.3156 | |
| **Effusion** | 2,038 | 15,410 | 11.68% | 0.79 | 0.8545 | 0.4541 | 0.3871 | 0.6374 | 0.4816 | 0.8665 | 0.2106 | 0.3073 | |
| **Emphysema** | 472 | 16,976 | 2.71% | 0.85 | 0.8837 | 0.2836 | 0.2254 | 0.5191 | 0.3143 | 0.9504 | 0.1280 | 0.2423 | |
| **Fibrosis** | 277 | 17,171 | 1.59% | 0.77 | 0.7734 | 0.0856 | 0.0898 | 0.2852 | 0.1366 | 0.9534 | 0.1497 | 0.2973 | |
| **Hernia** | 34 | 17,414 | 0.19% | 0.95 | 0.9023 | 0.1974 | 0.0558 | 0.4412 | 0.0990 | 0.9854 | 0.1260 | 0.2470 | Low support |
| **Infiltration** | 3,093 | 14,355 | 17.73% | 0.66 | 0.6906 | 0.3354 | 0.3091 | 0.5445 | 0.3943 | 0.7378 | 0.2829 | 0.3734 | |
| **Mass** | 760 | 16,688 | 4.36% | 0.80 | 0.7705 | 0.1702 | 0.1778 | 0.3395 | 0.2334 | 0.9285 | 0.1976 | 0.3480 | |
| **No Finding** | 9,434 | 8,014 | 54.07% | 0.25 | 0.7608 | 0.7718 | 0.6690 | 0.8481 | 0.7480 | 0.5060 | 0.2040 | 0.0665 | |
| **Nodule** | 979 | 16,469 | 5.61% | 0.72 | 0.6764 | 0.1332 | 0.1523 | 0.2360 | 0.1851 | 0.9219 | 0.2404 | 0.4150 | |
| **Pleural_Thickening** | 536 | 16,912 | 3.07% | 0.82 | 0.7571 | 0.0979 | 0.1127 | 0.2854 | 0.1616 | 0.9288 | 0.2131 | 0.3662 | |
| **Pneumonia** | 210 | 17,238 | 1.20% | 0.87 | 0.7377 | 0.0353 | 0.0527 | 0.1571 | 0.0789 | 0.9656 | 0.2824 | 0.4853 | Low support |
| **Pneumothorax** | 835 | 16,613 | 4.79% | 0.85 | 0.8625 | 0.2914 | 0.2710 | 0.5593 | 0.3651 | 0.9244 | 0.1836 | 0.3105 | |
| **Aggregate / Mean** | — | — | — | — | **0.7990** | **0.2427** | **0.2219** | **0.4355** | **0.2853** | — | **0.2113** | **0.3294** | |

#### Subgroup Findings (`subgroup_metrics.csv`, Gated for Adequate Support)
- **View Position**: `PA` (`n=10,421` images) Macro AUROC `0.7831` (`95% CI [0.8012, 0.8117]` on justified aggregate micro/macro breakdown; e.g., `Cardiomegaly` PA `0.9172`, `Effusion` PA `0.8790`) vs. `AP` (`n=7,027` images) `0.7649` (`Cardiomegaly` AP `0.8389`, `Effusion` AP `0.8125`; `Hernia` excluded for sparse positives `5`/`29`).
- **Patient Sex**: Male (`n=9,584`) Macro AUROC `0.7911` vs. Female (`n=7,864`) `0.7917` (`Hernia` excluded cleanly due to `18`/`16` positive counts). No fairness claims are inferred from sparse strata.

#### Synthetic Image-Quality Stress Test (`model_robustness_summary.json`, In-Memory Copies Only)
*(Labeled strictly as a controlled synthetic stress test, NOT clinical external validation.)*

| Perturbation | Mean `|ΔProb|` | Label Flip Rate vs Clean | Δ Micro-AUROC | Δ Micro-F1 |
|---|---:|---:|---:|---:|
| `baseline_clean` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `synthetic_brightness_0.75` | 0.0523 | 0.0383 | -0.0271 | -0.0179 |
| `synthetic_brightness_1.25` | **0.0708** | **0.0460** | **-0.0381** | -0.0001 |
| `synthetic_contrast_0.75` | 0.0232 | 0.0167 | +0.0024 | +0.0033 |
| `synthetic_contrast_1.25` | 0.0216 | 0.0163 | -0.0099 | -0.0058 |
| `synthetic_blur_radius_1.0` | 0.0082 | 0.0073 | -0.0013 | -0.0012 |
| `synthetic_blur_radius_2.0` | 0.0243 | 0.0220 | -0.0082 | +0.0008 |

| Per-Disease Metrics &amp; Support | ROC &amp; Precision-Recall Curves |
|---|---|
| ![Per-Disease Metrics](docs/images/results_per_disease_metrics.png) | ![ROC and PR Curves](docs/images/results_roc_pr_curves.png) |

| Reliability Diagrams (`Mean ECE = 0.3294`) | Positive vs. Negative Probability Histograms |
|---|---|
| ![Calibration Plots](docs/images/results_calibration_plots.png) | ![Probability Distributions](docs/images/results_probability_distributions.png) |

### Final Completion Benchmarks (Phases 1–6 Validation, KB Expansion, Calibration &amp; Hardening)

Beyond Notebooks `01–11`, six structured completion phases were executed and summarized in [`docs/FINAL_PROJECT_COMPLETION_REPORT.md`](docs/FINAL_PROJECT_COMPLETION_REPORT.md) and [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md):

- **Phase 1 — Human RAG Review Workflow ([`HUMAN_RAG_EVALUATION_RESULTS.md`](docs/HUMAN_RAG_EVALUATION_RESULTS.md)):** Standardized versioned review exports (`evaluation/human_review/relevance_review_v1.csv` `170` rows, `grounding_review_v1.csv` `190` rows) with `--strict-validation` integrity checks (`total_issues = 0`) and `0` synthetic/auto-filled human labels; `scripts/evaluate_human_rag.py` outputs `status: pending_human_review` until human annotators participate.
- **Phase 2 — Verified Multi-Source KB Expansion (`11 -> 74 -> 227` Chunks, [`KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md)):** Preserved `vector_index_baseline/` (`2` docs / `11` chunks) and `vector_index_v2_74chunks/` (`19` docs / `74` chunks), then expanded to `v3` (`vector_index/`, **`33` docs / `227` chunks** across `20` public-domain NLM MedlinePlus Health Topics, `2` NHLBI guides, `1` NCI PDQ summary, `7` pure `CC BY 2.0/4.0` PMC excerpts, `1` MIT `No Finding` note, and `2` retained legacy `/ency/` docs with `62` provenance records in `knowledge_base/source_registry.csv`). Automated `22`-query proxy benchmark (`v1 -> v2 -> v3`): `source_hit_recall@5` rose `0.0909 -> 0.8636 -> 0.9091` (`20/22`, misses: `KB-Q03` Consolidation, `KB-Q16` Pneumothorax synonym), `source_mrr@5` `0.0909 -> 0.7614 -> 0.8561`, `in_scope_top1 = 0.7938` vs `OOS = 0.6305`, latency `101.076 ms`. Class coverage tiers: `7` `direct_coverage`, `6` `direct_partial_depth`, `1` `related_coverage_only` (`Infiltration`), `1` `non_disease_explanation` (`No Finding`).
- **Phase 3 — Validation-Only Classifier Calibration ([`CALIBRATION_AND_ROBUSTNESS.md`](docs/CALIBRATION_AND_ROBUSTNESS.md)):** Fitted global temperature (`T=1.5418`, test ECE `0.3507`), per-class temperature (`0.3361`), and per-class Platt scaling strictly on validation logits (`n=16,106`, zero patient overlap). Selected **per-class Platt scaling** reduced held-out Test Mean ECE from **`0.3294`** (`[0.3269, 0.3313]`) to **`0.0096`** (`[0.0091, 0.0110]`) and Macro Brier from **`0.2113`** to **`0.0524`**, with separate calibrated thresholds stored alongside preserved raw uncalibrated outputs and rare-class caveats (`Hernia n=34`, `Pneumonia n=210`).
- **Phase 4 — External Validation Readiness ([`EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md), [`EXTERNAL_VALIDATION_LIMITATIONS.md`](docs/EXTERNAL_VALIDATION_LIMITATIONS.md)):** Documented `PENDING_AUTHORIZED_DATASET` status across `CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, and `PadChest` without unauthorized downloads; hardened `evaluation/external_validation.py` with DUA attestation, view/patient-overlap checks, 16-bit scaling warnings, and label compatibility verification.
- **Phase 5 &amp; Phase 6 — Governance &amp; Application Hardening ([`RELEASE_READINESS.md`](docs/RELEASE_READINESS.md)):** Added `--exclude-restricted` open KB build support (`evaluation/kb_builder.py`, `scripts/rebuild_knowledge_index.py`), removed stale 2-topic prompt restrictions (`app/services/answer_generator.py`), added `score_type="raw_uncalibrated_sigmoid"` to `ExplainResponse` (`app/schemas.py`, `pipeline.py`), and switched image log metadata to `Path(image_path).name` (`app/services/classifier.py`) so raw paths or patient IDs never leak to logs.

---

## 6. Production Backend Modules &amp; FastAPI Service (`app/`)

All stable research code was factored out of notebooks into reusable Python modules (the application never runs notebooks at runtime), documented in [`docs/API_USAGE.md`](docs/API_USAGE.md):

| Method &amp; Endpoint | Input | Response &amp; Guarantees |
|---|---|---|
| `GET /health` | — | `model_loaded`, `retriever_loaded`, Ollama version &amp; `llama3.2:3b` readiness, disclaimer |
| `GET /model-info` | — | Architecture, `[0.5]/[0.5]` normalization, 15 classes/thresholds, KB index metadata, limitations |
| `POST /predict` | Multipart `file` | Sorted 15-class predictions, `positive_labels`, `top_class`, `model_metadata`, limitations |
| `POST /explain` | Multipart `file`, `target_class`, `method` (`gradcam` \| `gradcam++`) | Base64 PNG overlay, `[224, 224]` stats, `hooks_cleaned: true`, coarse-attribution note |
| `POST /retrieve` | JSON `{"query", "top_k"}` | Descending normalized cosine chunks with `chunk_id` and `source_url` (`400` on empty/whitespace) |
| `POST /ask` | JSON `{"question", "top_k", "temperature"}` | Cited answer, `citation_check`, `guardrails_triggered`, `llm_offline` fallback with retries, limitations |
| `POST /chat` | JSON `{"question" \| "query", "top_k", "temperature"}` | Frontend/chat alias to `/ask` enforcing identical RAG guardrails and citations |
| `POST /analyze` | Multipart `file` + optional form fields (`explain_method`, etc.) | Integrated report keeping `model_predictions`, `explainability`, `retrieved_evidence`, `generated_answer`, `warnings`, and `limitations` separate |

- **Hardening**: Binds to `127.0.0.1:8000`, restricts CORS to `http://localhost:5173` and `http://127.0.0.1:5173`, enforces extension allowlist (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`), binary magic-byte header verification, `[16..10000]` px image dimension &amp; decompression-bomb bounds, MIME filtering, streaming size cap (`15 MB` -> `413`), rejects corrupted/empty files (`400`/`415`), sanitizes filenames, logs structured request latencies &amp; retries, and deletes UUID staging files in `finally` blocks (`0` retained files verified).

---

## 7. Interactive ChatGPT-Style Web Frontend (`frontend/`)

Built in React `18.3.1` + Vite `6.4.6` as a **conversational ChatGPT-style dark workstation** using `VITE_API_BASE_URL` from [`frontend/.env.example`](frontend/.env.example):

- **Conversational Flow With Embedded Rich Panels**: Users can ask medical questions directly (`POST /chat` or `POST /retrieve`), attach or drag-and-drop chest radiographs into the bottom prompt composer, trigger one-click starter cards, switch multi-turn threads in the sidebar, and inspect strictly separated **Answer & Citations**, **15-Class Classifier Scores** (with Cutoff Sensitivity Simulator), interactive **Grad-CAM / Grad-CAM++ Viewer** (Side-by-Side, Opacity Blend, Split Wipe), and **Retrieved Sources** right inside each assistant response card.
- Handles loading states, backend offline banners, Ollama offline graceful fallback (preserving vision predictions, Grad-CAM, and retrieved sources), insufficient-evidence / zero-retrieval notices, and client + server file-validation errors.
- Avoids diagnostic phrasing ("diagnosed", "confirmed") in favor of transparent **uncalibrated score** and **validation threshold** wording across accessible, keyboard-navigable, mobile-responsive screens.

---

## 8. Installation &amp; Running Locally

### Tested Environment
- **OS &amp; GPU**: Windows, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)
- **Python**: `3.13.1`, `torch==2.13.0+cu130`, `torchvision==0.28.0+cu130`, `fastembed==0.9.0`, `fastapi==0.165.0`, `uvicorn==0.55.0`, `pydantic==2.14.4`
- **Node.js / npm**: `v22.17.0` / `10.9.2`
- **Ollama**: `0.40.19` with `llama3.2:3b`

### Setup &amp; Startup

1. **Clone repository &amp; install Python dependencies**:
   ```powershell
   git clone https://github.com/navaddip/MED-AGENT.git
   cd MED-AGENT
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Supply non-tracked binary/dataset assets**:
   - Trained DenseNet121 checkpoint from Notebook 03 at `models/checkpoints/best_model.pth`
   - Validation threshold output from Notebook 04 at `outputs/evaluation/optimal_thresholds.json`
   - Processed metadata &amp; NIH ChestX-ray14 images (`data/processed/*` and `data/raw/images/*`; download raw NIH images via official NIH Clinical Center release using `data/raw/batch_download_zips.py` or Kaggle ChestX-ray14 mirror)

3. **Verify environment artifacts &amp; start Ollama**:
   ```powershell
   ollama pull llama3.2:3b
   ollama serve
   python scripts/check_setup.py
   ```

4. **Start FastAPI backend (`http://127.0.0.1:8000`) &amp; React + Vite frontend (`http://127.0.0.1:5173`)**:
   Using helper scripts (Windows PowerShell; run `Set-ExecutionPolicy -Scope Process Bypass` first if script execution is restricted):
   ```powershell
   .\scripts\run_backend.ps1
   # In a second terminal:
   .\scripts\run_frontend.ps1            # Vite dev server
   .\scripts\run_frontend.ps1 -Preview   # Or build + serve production dist/
   ```
   Or directly across platforms:
   ```powershell
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   cd frontend; npm install; npm run dev
   ```
   Open `http://127.0.0.1:5173/` in your browser (`VITE_API_BASE_URL` defaults to `http://127.0.0.1:8000`; override via [`frontend/.env.example`](frontend/.env.example) copied to `frontend/.env`, or root [`.env.example`](.env.example)).
   *(Container Note: `docker-compose.yml` was intentionally skipped because `docker` is not installed on the verification host and GPU + Ollama container passthrough could not be verified.)*

---

## 9. Automated Verification &amp; Test Results

All automated test suites and live stack checks ran and passed on the finalized codebase (full logs in [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md) and [`docs/INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md)):

- **Pre-Flight Environment & Artifact Check (`scripts/check_setup.py`)**:
  ```powershell
  python scripts/check_setup.py
  ```
  - **Result**: **`status: ok`** (`best_model.pth`, `optimal_thresholds.json`, `(227, 384)` FastEmbed index, Python/CUDA packages `ok`, Ollama `llama3.2:3b` reachable on `localhost:11434`).
- **Backend Service Unit &amp; FastAPI Tests (`pytest`)**:
  ```powershell
  python -m pytest -v tests
  ```
  - **Result**: **`51 passed, 2 warnings in 47.83s`** across `9` test modules (`test_api.py` `10`, `test_classifier.py` `8`, `test_human_rag_evaluation.py` `6`, `test_calibration.py` `5`, `test_knowledge_rebuild.py` `5`, `test_pipeline_and_generation.py` `5`, `test_retriever.py` `4`, `test_external_validation.py` `4`, `test_governance_and_artifacts.py` `4`), covering missing-index degraded startup, raw/calibrated score separation, basename privacy logging, NB9 parity, `Grad-CAM`/`Grad-CAM++` hook cleanup, Ollama retry/offline mocks, human RAG scoring, `--exclude-restricted` KB rebuild, validation-only Platt leakage prevention, external dataset checks, and license governance.
- **Frontend Tests &amp; Production Build (`vitest` + `vite build`)**:
  ```powershell
  cd frontend
  npm test -- --run
  npm run build
  ```
  - **Result**: **`5 passed (5)`** (`20.93s`) in [`frontend/src/__tests__/App.test.jsx`](frontend/src/__tests__/App.test.jsx); **`vite build` succeeded (`37 modules`, `1.84s`, `213.37 kB` JS bundle)**.
- **Live End-to-End Smoke Suite (`scripts/smoke_test.py --require-ollama`)**:
  ```powershell
  python scripts/smoke_test.py --require-ollama
  ```
  - **Result**: **`overall_status: PASS` in `103.27s`** against live `http://127.0.0.1:8000` (`cuda`), `http://127.0.0.1:5173/`, and Ollama (`llama3.2:3b`) using NIH test image `00000076_000.png` (`Cardiomegaly 0.9191`, positives `["Effusion", "Atelectasis", "Fibrosis"]`, both `Grad-CAM` `53,661` B &amp; `Grad-CAM++` `55,181` B with `hooks_cleaned=true`, corrupt upload `400 InvalidImageError`, `227`-chunk `/retrieve` `top_similarity: 0.8682`, live `/chat` `[S1]`, `/ask` metformin OOS refusal, `/analyze` `Grad-CAM++` citations `['S1', 'S2', 'S5']`, `0` leftover temp uploads, `0` notebook cells executed).

---

## 10. Technical Caveats, Licensing &amp; Known Limitations

- **Licensing &amp; Governance**: Resolved in [`LICENSE`](LICENSE) (MIT License for original software/docs with explicit exclusions for upstream datasets, model checkpoints, and restricted third-party assets), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md), and [`docs/MODEL_AND_CONTENT_LICENSES.md`](docs/MODEL_AND_CONTENT_LICENSES.md):
  - **NIH ChestX-ray14**: Wang et al., CVPR 2017 ([arXiv:1705.02315](https://arxiv.org/abs/1705.02315)) — NIH Clinical Center attribution required; raw radiographs excluded via `.gitignore`.
  - **Medical Knowledge Sources**: `20` NLM MedlinePlus Health Topics (`17 U.S.C. § 105`), `2` NHLBI guides (`17 U.S.C. § 105`), `1` NCI PDQ summary (`17 U.S.C. § 105`), `7` verified pure `CC BY 2.0/4.0` PMC excerpts (`PMC5579422`, `PMC13051549`, `PMC2553409`, `PMC6612134`, `PMC6024675`, `PMC4938621`, `PMC13045688`), and `1` MIT `No Finding` note; `2` legacy `/ency/` starter excerpts carry **A.D.A.M., Inc. / Ebix** copyright restrictions (`restricted_third_party_adam_do_not_redistribute`), cleanly excludable via `--exclude-restricted`.
  - **Models &amp; Libraries**: Torchvision DenseNet121 (BSD-3-Clause), BAAI `bge-small-en-v1.5` (MIT), FastEmbed (Apache-2.0), Meta Llama 3.2 Community License (`Copyright © Meta Platforms, Inc. All Rights Reserved.`).
- **Known Limitations**:
  1. Single-dataset NIH ChestX-ray14 training (`Epoch 1`) with zero independent external hospital validation (`PENDING_AUTHORIZED_DATASET`, [`docs/EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md)).
  2. Grad-CAM &amp; Grad-CAM++ maps provide coarse `7×7` upsampled model attribution (`score_type="raw_uncalibrated_sigmoid"`) rather than lesion segmentation masks or clinical localization, and model predictions exhibit sensitivity to `+25%` synthetic exposure shifts (`Notebook 11`).
  3. Certain KB classes (`Infiltration` related-coverage only; `Consolidation` and `Pneumothorax` synonym misses in `v3` proxy testing; `Atelectasis`/`Effusion` legacy `/ency/` exclusion impacts in open rebuilds) retain documented depth limits ([`docs/KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md)), and rare test support stays sparse (`Hernia n=34`, `Pneumonia n=210`).
- **Human Owner Next Steps &amp; Future Work (see [`docs/FINAL_PROJECT_COMPLETION_REPORT.md`](docs/FINAL_PROJECT_COMPLETION_REPORT.md))**:
  1. **Human RAG Annotation**: Populate manual relevance (`170` rows) &amp; grounding (`190` rows) labels in `evaluation/human_review/` (currently `pending_human_review`, `0` labels), then execute `python scripts/evaluate_human_rag.py --strict-validation`.
  2. **Demo Video Recording**: Record the 5–8 minute 10-part video locally following [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md).
  3. **Authorized External Multi-Center Validation**: Obtain DUA access (`CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, `PadChest`) and evaluate frozen checkpoints using `evaluation/external_validation.py`.
  4. **Future Research Directions**: Hybrid lexical + dense retrieval to resolve remaining synonym misses, open educational monographs for `Infiltration`/`Atelectasis`/`Effusion`, and rare-class loss/calibration improvements across multi-center cohorts.

---

<p align="center">
  <strong>MedAgent — Explainable. Evidence-Grounded. Research-Driven.</strong>
</p>
