# MedAgent — End-to-End Explainable Chest Radiograph Screening & Evidence-Grounded Medical RAG

<p align="center">
  <strong>A Complete Multimodal Medical Imaging Research &amp; Engineering System Combining NIH ChestX-ray14 Deep Learning, Validation-Only Probability Calibration, Grad-CAM / Grad-CAM++ Visual Attribution, Expandable Multi-Source FastEmbed Semantic Retrieval, Hardened Local Ollama LLM Synthesis, Production FastAPI Services, and a ChatGPT-Style React + Vite Workstation</strong>
</p>

> [!CAUTION]
> **Research &amp; Educational Prototype Only — NOT a Clinical Diagnostic Device.**
> MedAgent does **not** perform medical diagnosis, recommend treatments or medication dosages, or produce verified lesion segmentations. Classifier outputs report **raw uncalibrated sigmoids** (`Test Mean ECE = 0.3294` against NIH ChestX-ray14 prevalence) separately from optional **validation-only Platt-calibrated probabilities** (`Test Mean ECE = 0.0096`); Grad-CAM and Grad-CAM++ overlays carry `score_type="raw_uncalibrated_sigmoid"` and represent coarse `7×7` convolutional gradient maps upsampled to `224×224`; the active knowledge base holds **`227` chunks across `33` documents** (`20` public-domain NLM MedlinePlus Health Topics, `2` NHLBI guides, `1` NCI PDQ summary, `7` pure `CC BY` PMC excerpts, `1` MIT `No Finding` note, and `2` retained legacy restricted A.D.A.M. `/ency/` files with an open `--exclude-restricted` rebuild option; `Infiltration` remains `related_coverage_only` and `KB-Q03` Consolidation / `KB-Q16` Pneumothorax synonym queries missed top-5 proxy hits); human RAG confirmation remains **`pending_human_review` (`0` confirmed labels)**; and **no external multi-center hospital validation (`PENDING_AUTHORIZED_DATASET`)** has been performed. Raw chest X-ray datasets and `.pth` checkpoints are excluded via [`.gitignore`](.gitignore).

---

### Documentation &amp; Verification Index

| Document | Scope &amp; Purpose |
| :--- | :--- |
| [`docs/FINAL_PROJECT_COMPLETION_REPORT.md`](docs/FINAL_PROJECT_COMPLETION_REPORT.md) | **Master Final Completion Report** — separates completed implementation, automated benchmarks, `pending_human_review`, future work, and limitations |
| [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md) | **Regression &amp; Live Smoke Verification** (`51` pytest cases, `5` Vitest UI cases, Vite bundle, `check_setup.py`, live `smoke_test.py --require-ollama`) |
| [`docs/FINAL_RESULTS.md`](docs/FINAL_RESULTS.md) &amp; [`docs/results_and_limitations.md`](docs/results_and_limitations.md) | Consolidated quantitative benchmarks (`NB 01–11`, `v1 -> v2 -> v3` KB regression, Platt calibration, stress suite, and limitations) |
| [`docs/CALIBRATION_AND_ROBUSTNESS.md`](docs/CALIBRATION_AND_ROBUSTNESS.md) | Full validation-only Platt scaling study (`0.3294 -> 0.0096` ECE), class-wise table, rare-class caveats (`Hernia`, `Pneumonia`), and subgroups |
| [`docs/KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md) | Honest 15-class coverage matrix (`33` docs / `227` chunks), `v1 -> v2 -> v3` retrieval benchmarks, license audit, and failure modes |
| [`docs/HUMAN_RAG_REVIEW_GUIDE.md`](docs/HUMAN_RAG_REVIEW_GUIDE.md) &amp; [`docs/HUMAN_RAG_EVALUATION_RESULTS.md`](docs/HUMAN_RAG_EVALUATION_RESULTS.md) | Human annotator protocol (`170` relevance pairs, `190` grounding claims), strict validation rules, and honest `pending_human_review` status |
| [`docs/EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md) &amp; [`docs/EXTERNAL_VALIDATION_LIMITATIONS.md`](docs/EXTERNAL_VALIDATION_LIMITATIONS.md) | Authorized multi-center readiness (`CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, `PadChest`), DUA blockers, and schema/view/16-bit checks |
| [`docs/architecture.md`](docs/architecture.md) &amp; [`docs/API_USAGE.md`](docs/API_USAGE.md) | Technical system architecture, FastAPI startup lifecycle, privacy/validation controls, env configuration, and `curl` route examples |
| [`LICENSE`](LICENSE) &amp; [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | MIT code license (excluding datasets, model weights, and third-party text) plus full NIH, NLM, NHLBI, NCI, PMC `CC BY`, and Llama 3.2 notices |
| [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md) &amp; [`docs/MODEL_AND_CONTENT_LICENSES.md`](docs/MODEL_AND_CONTENT_LICENSES.md) | Patient-split integrity rules, data acquisition instructions, `--exclude-restricted` open build, and legacy A.D.A.M./Ebix copyright audit |
| [`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md), [`docs/INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md) &amp; [`docs/PROJECT_PROGRESS.md`](docs/PROJECT_PROGRESS.md) | Phase 6 hardening matrix, fresh-clone checks, integration logs, and phase-by-phase engineering history |
| [`docs/FINAL_COMPLETION_AUDIT.md`](docs/FINAL_COMPLETION_AUDIT.md), [`docs/FINAL_PENDING_WORK_AUDIT.md`](docs/FINAL_PENDING_WORK_AUDIT.md) &amp; [`docs/PROGRESS_AUDIT.md`](docs/PROGRESS_AUDIT.md) | Step-by-step repository audits tracking baseline, completed features, and human-owned tasks |
| [`navaddipKT.md`](navaddipKT.md) &amp; [`docs/MEDAGENT_KNOWLEDGE_TRANSFER.md`](docs/MEDAGENT_KNOWLEDGE_TRANSFER.md) | Single-file end-to-end Knowledge Transfer (`navaddipKT`) reference &amp; `docs/` mirror |
| [`docs/sample_reports/`](docs/sample_reports/README.md) | Tracked non-PII live `POST /analyze` JSON report (`Grad-CAM++`) + PNG heatmap overlay preview |
| [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) &amp; [`docs/PRESENTATION_OUTLINE.md`](docs/PRESENTATION_OUTLINE.md) | 5–8 minute 10-section live demo recording guide &amp; 10-slide technical presentation outline |

---

## Table of Contents

1. [Project Overview, Problem Statement &amp; Objectives](#1-project-overview-problem-statement--objectives)
2. [End-to-End Methodology &amp; System Architecture](#2-end-to-end-methodology--system-architecture)
3. [Complete Repository Folder Structure &amp; File Inventory](#3-complete-repository-folder-structure--file-inventory)
4. [Live Interactive Web Application Screenshots (ChatGPT-Style Interface)](#4-live-interactive-web-application-screenshots-chatgpt-style-interface)
5. [Offline Research Pipeline, Methodology &amp; Results (Notebooks 01–11)](#5-offline-research-pipeline-methodology--results-notebooks-0111)
6. [Post-Hoc Classifier Calibration, Threshold Separation &amp; Robustness](#6-post-hoc-classifier-calibration-threshold-separation--robustness)
7. [Medical Knowledge-Base Expansion (`v1 -> v2 -> v3`) &amp; 15-Class Coverage](#7-medical-knowledge-base-expansion-v1---v2---v3--15-class-coverage)
8. [Human RAG Evaluation Protocol &amp; External Validation Readiness](#8-human-rag-evaluation-protocol--external-validation-readiness)
9. [Production Backend Architecture, API Endpoints &amp; Security Hardening (`app/`)](#9-production-backend-architecture-api-endpoints--security-hardening-app)
10. [Interactive ChatGPT-Style Web Workstation (`frontend/`)](#10-interactive-chatgpt-style-web-workstation-frontend)
11. [Installation, Setup &amp; Reproducible Operations Runbook](#11-installation-setup--reproducible-operations-runbook)
12. [Automated Regression Testing &amp; Live Verification Results](#12-automated-regression-testing--live-verification-results)
13. [Licensing, Data Governance, Known Limitations &amp; Future Work](#13-licensing-data-governance-known-limitations--future-work)

---

## 1. Project Overview, Problem Statement &amp; Objectives

Standard medical image classifiers typically return opaque probability vectors without spatial attribution, provenance-tracked reference literature, empirical uncertainty calibration, or safeguards against LLM confabulation and prompt injection. **MedAgent** integrates an explainable chest radiograph vision pipeline with an injection-hardened, citation-verified medical RAG engine inside an isolated educational research workstation.

### Six Core Scientific &amp; Engineering Challenges Addressed
1. **Zero Patient-Level Leakage:** NIH ChestX-ray14 contains longitudinal scans (`112,120` images across `30,805` patients). Splitting via two-stage `GroupShuffleSplit` on `Patient ID` guarantees `0` patient or filename overlaps between train, validation, and held-out test cohorts.
2. **Severe Multi-Label Imbalance:** Finding frequencies span `54.07%` (`No Finding`) down to `0.19%` (`Hernia` test prevalence), requiring positive-class loss weighting during training, validation-derived per-class F1 thresholds rather than fixed `0.50` cutoffs, and post-hoc calibration analysis.
3. **Training-to-Inference Consistency:** All evaluation notebooks and FastAPI services import a single canonical transform helper (`build_inference_transform()` in [`app/services/classifier.py`](app/services/classifier.py)) matching `1`-channel `'L'` grayscale `224×224`, `Normalize(mean=[0.5], std=[0.5])`, exact `DenseNet121` `conv0 (1 -> 64)`, and fixed 15-class alphabetical ordering.
4. **Deterministic Hook-Safe Saliency:** `Grad-CAM` and `Grad-CAM++` extract coarse `7×7` gradients from `model.features.denseblock4` and deterministically unregister PyTorch forward/backward hooks inside `try ... finally` blocks (`hooks_cleaned: true`), while explicitly disclaiming pixel-level segmentation.
5. **Grounded, Injection-Hardened Local RAG:** Retrieved educational literature is chunked at `1,200` chars (`200`-char overlap), embedded locally with `BAAI/bge-small-en-v1.5`, sanitized against directives, wrapped inside `<untrusted_evidence>` XML delimiters, constrained to `num_ctx=4096`, checked for fabricated `[S#]` citations, and guarded against out-of-scope speculation.
6. **Strict Separation of Evidence &amp; Graceful Degradation:** Vision predictions (`raw` and `val-fitted Platt`), visual heatmaps (`raw_uncalibrated_sigmoid`), retrieved verbatim passages, and synthesized LLM prose stay visually and structurally separated. Missing vector indices (`status="degraded"`), offline Ollama daemons (`status="llm_offline"`), and malformed image uploads (`400`/`413`/`415`) never crash the application.

---

## 2. End-to-End Methodology &amp; System Architecture

```mermaid
flowchart TD
    subgraph Offline_Research["1. Offline Research, Calibration & Evaluation (Notebooks 01-11 & Phase 1-4 Scripts)"]
        N1["NB 01-02: EDA & Patient GroupShuffleSplit<br/>112,120 scans / 30,805 patients (0 overlaps)"]
        N2["NB 03: DenseNet121 Multi-Label Training<br/>1-ch conv0, weighted BCE, AdamW, Epoch 1 best_model.pth"]
        N3["NB 04 & 09: Held-Out Test & Val F1 Thresholds<br/>N=17,448, Macro AUROC 0.7990, Raw Opt Macro F1 0.2853"]
        N4["NB 05 & 11: Grad-CAM/++, Robustness & Stress<br/>Subgroups PA/AP/Sex/Age, 75 FP/FN, +25% Brightness Probe"]
        N5["Phase 3: Validation-Only Calibration<br/>16,106 Val Logits -> Platt Scaling (ECE 0.3294 -> 0.0096)"]
        N6["NB 06-07, 10 & Phase 1-2: Multi-Source KB & RAG Audit<br/>33 docs / 227 chunks, 14/14 Safety, 5/5 Injection, pending_human_review"]
        N1 --> N2 --> N3 --> N4 --> N5
        N6
    end

    subgraph Runtime_App["2. Standalone Runtime Stack (Zero Notebook Execution)"]
        UI["React 18 + Vite 6 ChatGPT-Style Dark UI<br/>Thread Stream, Raw vs Calibrated Table, Blend/Split Grad-CAM, Cited Cards"]
        API["FastAPI Server (app/main.py, 127.0.0.1:8000)<br/>Lifespan Single-Load, 8 Routes, Magic-Byte/Dim/15MB Guards, UUID Cleanup"]
        SVC["app/services/<br/>Classifier + Val Platt | Grad-CAM/++ (denseblock4) | 227x384 FastEmbed | Ollama Guardrails"]
        OLL["Local Ollama Server<br/>llama3.2:3b (num_ctx=4096, Retries, Offline Fallback)"]
        UI <-->|"HTTP / JSON / Multipart"| API
        API <--> SVC
        SVC <-->|"POST /api/chat"| OLL
    end
```

*(Detailed internal contract diagrams: [`docs/architecture.md`](docs/architecture.md).)*

---

## 3. Complete Repository Folder Structure &amp; File Inventory

Below is the complete workspace hierarchy, detailing what every folder and file stores and its Git tracking rule in [`.gitignore`](.gitignore).

### Top-Level Workspace Tree

```text
MED-AGENT/
├── app/                     # [TRACKED] Modular Python backend services, calibration helpers & FastAPI server
├── data/                    # [PARTIAL] NIH CSVs & official split lists tracked; images/ & processed/ gitignored
├── docs/                    # [TRACKED] Architecture, completion/calibration/KB/test reports, demo scripts & UI figures
├── evaluation/              # [TRACKED] Human RAG evaluation engine, v1 review CSVs (0 human labels), KB builder & external mapper
├── frontend/                # [TRACKED*] ChatGPT-style React 18 + Vite 6 web workstation (*node_modules/ & dist/ gitignored)
├── knowledge_base/          # [TRACKED*] 33 raw docs (31 open + 2 legacy), 62-row registry, (227, 384) vectors & v1 backup (*v2/v3 backups ignored)
├── models/                  # [IGNORED] Trained PyTorch DenseNet121 weights (.pth binaries: ~84.5 MB best_model + ~28.5 MB final)
├── notebooks/               # [TRACKED] Complete research & validation notebook suite (01-11 + validation.ipynb)
├── outputs/                 # [IGNORED] Training logs, EDA, eval arrays, Grad-CAM panels, calibration curves & final JSON/CSV evaluations
├── scripts/                 # [TRACKED] Launchers, setup/smoke verifiers, KB fetch/rebuild/eval, human review CLI & calibration runner
├── tests/                   # [TRACKED] Automated pytest backend & governance suite (51 tests across 9 modules)
├── tmp/                     # [IGNORED] Ephemeral UUID upload staging directory (deleted deterministically in finally blocks)
├── .venv-1/                 # [IGNORED] Local Python 3.13.1 + CUDA virtual environment
├── .env.example             # [TRACKED] Backend configuration environment variable template
├── .gitignore               # [TRACKED] Excludes datasets, weights, venvs, outputs, v2/v3 KB backups, node_modules, dist & .env
├── config.py                # [TRACKED] Root configuration placeholder (active runtime config resides in app/config.py)
├── LICENSE                  # [TRACKED] MIT License for original software & docs + explicit upstream exclusions & non-clinical warning
├── THIRD_PARTY_NOTICES.md   # [TRACKED] Full NIH, NLM, NHLBI, NCI PDQ, 7 PMC CC-BY citations, BGE, Llama 3.2 & A.D.A.M. notices
├── navaddipKT.md            # [TRACKED] Consolidated single-file Knowledge Transfer (KT) manual
├── README.md                # [TRACKED] This end-to-end documentation file
└── requirements.txt         # [TRACKED] Reproducible Python dependency pins (torch CUDA, fastapi, fastembed, scipy, pytest)
```

### Detailed Folder-by-Folder & File Breakdown

| Path | Git Status | Contents &amp; Role |
|---|---|---|
| [`app/`](app) | Tracked | Production backend server and services (zero notebook dependencies):<br>• [`app/__init__.py`](app/__init__.py) — Package marker.<br>• [`app/config.py`](app/config.py) — `Settings` dataclass, auto-root detection, `[0.5]/[0.5]` transform constants, Ollama retry/timeout env bindings, and updated disclaimers/KB scope notes.<br>• [`app/schemas.py`](app/schemas.py) — Pydantic v2 contracts (`HealthResponse`, `ModelInfoResponse`, `DiseasePrediction`, `PredictResponse`, `ExplainResponse` incl. `score_type="raw_uncalibrated_sigmoid"`, `RetrieveRequest`/`Response`, `AskRequest`, `ChatRequest`, `AskResponse`, `AnalyzeResponse`, `ErrorResponse`).<br>• [`app/main.py`](app/main.py) — FastAPI `create_app()`, `lifespan` single-load initialization &amp; shutdown temp cleanup, Vite localhost CORS policy, streaming upload validator (`400`/`413`/`415`), UUID temp cleanup, and 8 HTTP endpoints. |
| [`app/services/`](app/services) | Tracked | Decoupled domain logic extracted &amp; hardened from notebooks:<br>• [`classifier.py`](app/services/classifier.py) — Strict `DenseNet121` builder/loader, 15-class/threshold validator, magic-byte &amp; `[16..10000]` px dimension + decompression-bomb checks, canonical `build_inference_transform()`, optional validation-fitted Platt score enrichment, and basename-only privacy logging (`Path(image_path).name`).<br>• [`calibration.py`](app/services/calibration.py) — Validation-only scaling algorithms (global temperature, per-class temperature, regularized per-class Platt scaling), 10-bin ECE/Brier/NLL metrics, `_assert_validation_split_only`, sparse support (`<25`) prior fallback, and JSON serializer.<br>• [`explainability.py`](app/services/explainability.py) — `GradCAMExplainer` targeting `model.features.denseblock4` for `Grad-CAM` and `Grad-CAM++` with `try ... finally` hook cleanup and jet-over-grayscale PNG generation.<br>• [`retriever.py`](app/services/retriever.py) — `MedicalKnowledgeRetriever` validating vector-to-metadata count parity, L2 normalization, and `BAAI/bge-small-en-v1.5` cosine similarity search.<br>• [`answer_generator.py`](app/services/answer_generator.py) — `GroundedAnswerGenerator` with Ollama exponential retry backoff, XML `<untrusted_evidence>` wrappers, directive quarantine (`sanitize_passage_text`), `[S#]` validation, OOS confabulation/persona blocking (`apply_rag_guardrails`), unrestricted KB topic scope, and `llm_offline` fallback.<br>• [`pipeline.py`](app/services/pipeline.py) — `MedAgentPipeline` startup loader &amp; request orchestrator isolating vision, Grad-CAM (`raw_uncalibrated_sigmoid`), retrieved passages, synthesized answers, warnings, and limitations. |
| [`evaluation/`](evaluation) | Tracked | Research evaluation &amp; governance toolkits:<br>• [`human_rag_eval.py`](evaluation/human_rag_eval.py) — Schema validator, strict ID/label/duplicate/inconsistent-indicator checker, denominator-safe metric engine (`pending_human_review` on 0 labels), Cohen's kappa agreement calculator, and Markdown/JSON reporter.<br>• [`human_review/`](evaluation/human_review) — `REVIEW_PROTOCOL.md`, `relevance_review_v1.csv` (`170` rows), `grounding_review_v1.csv` (`190` rows; zero fabricated labels).<br>• [`kb_builder.py`](evaluation/kb_builder.py) — Deterministic document loader, `1,200/200` character chunker, `BAAI/bge-small-en-v1.5` embedder, `validate_index_integrity`, non-destructive backup handler, and `exclude_restricted` open-build filter.<br>• [`external_validation.py`](evaluation/external_validation.py) — `CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, and `PadChest` label mappers (`_is_missing_cell`, per-schema blank/uncertain handling), `validate_external_dataset_readiness` (DUA, frontal view, patient overlap, 16-bit warning), and Markdown report scaffold generator. |
| [`scripts/`](scripts) | Tracked | CLI operational, benchmark &amp; launch scripts (`12` files):<br>• **Startup &amp; Diagnostics:** [`check_setup.py`](scripts/check_setup.py), [`run_backend.ps1`](scripts/run_backend.ps1), [`run_frontend.ps1`](scripts/run_frontend.ps1), [`smoke_test.py`](scripts/smoke_test.py)<br>• **Phase 1 Human Review:** [`prepare_relevance_review.py`](scripts/prepare_relevance_review.py), [`prepare_grounding_review.py`](scripts/prepare_grounding_review.py), [`evaluate_human_rag.py`](scripts/evaluate_human_rag.py) (`--strict-validation`)<br>• **Phase 2 KB Pipeline:** [`fetch_nlm_health_topics.py`](scripts/fetch_nlm_health_topics.py), [`fetch_kb_expansion_sources.py`](scripts/fetch_kb_expansion_sources.py), [`rebuild_knowledge_index.py`](scripts/rebuild_knowledge_index.py) (`--exclude-restricted`), [`evaluate_kb_retrieval.py`](scripts/evaluate_kb_retrieval.py)<br>• **Phase 3 Calibration:** [`run_calibration.py`](scripts/run_calibration.py) |
| [`knowledge_base/`](knowledge_base) | Tracked (`v2`/`v3` backups ignored) | Curated medical educational corpus &amp; aligned vector store:<br>• [`source_registry.csv`](knowledge_base/source_registry.csv) — `62` provenance/class mappings (`source_id`, `disease_class`, `coverage_role`, `publisher`, `source_url`, `permission_status`, `attribution_requirements`, `verified_by`).<br>• `raw_docs/` — `33` text documents: `20` public-domain NLM MedlinePlus Health Topics (`*_nlm_topic.txt`), `2` NHLBI public-domain guides (`ards_nhlbi_public_domain.txt`, `pneumonia_diagnosis_nhlbi_public_domain.txt`), `1` NCI PDQ summary (`lung_cancer_screening_pdq_nci.txt`), `7` verified `CC BY 2.0/4.0` PMC excerpts (`PMC5579422`, `PMC13051549`, `PMC2553409`, `PMC6612134`, `PMC6024675`, `PMC4938621`, `PMC13045688`), `1` MIT `No Finding` note (`no_finding_educational_note.txt`), plus `2` legacy `/ency/` starter excerpts flagged restricted.<br>• `processed/` — `documents.json`, `chunks/medical_chunks.{csv,jsonl}` (`227` chunks).<br>• `vector_index/` — `(227, 384)` L2 unit-norm `medical_embeddings.npy` (`348,800` B), `medical_chunk_metadata.json`, `index_config.json`.<br>• `backups/` — `vector_index_baseline/` (`11` chunks, tracked baseline) plus ignored `vector_index_v2_74chunks/` (`74`) and `vector_index_v3_expanded/` (`227`). |
| [`frontend/`](frontend) | Tracked (`src/`, config); Ignored (`node_modules/`, `dist/`) | **ChatGPT-style** React `18.3.1` + Vite `6.4.6` workstation:<br>• Config: [`package.json`](frontend/package.json), [`vite.config.js`](frontend/vite.config.js), [`.env.example`](frontend/.env.example), [`index.html`](frontend/index.html)<br>• App Core: [`src/App.jsx`](frontend/src/App.jsx), [`src/styles.css`](frontend/src/styles.css), [`src/main.jsx`](frontend/src/main.jsx), [`src/setupTests.js`](frontend/src/setupTests.js)<br>• Client &amp; Utils: [`src/api/client.js`](frontend/src/api/client.js) (`VITE_API_BASE_URL`, 8 routes + error normalization), [`src/utils/fileValidation.js`](frontend/src/utils/fileValidation.js) (extensions, MIME, 0B, `15 MB`, binary magic bytes), [`src/utils/demoPhantom.js`](frontend/src/utils/demoPhantom.js) (pure JS `224×224` synthetic phantom PNG generator)<br>• UI Components ([`src/components/`](frontend/src/components)): `ChatSidebar.jsx`, `ChatMessage.jsx`, `ChatComposer.jsx`, `OverviewPanel.jsx`, `PredictionsPanel.jsx`, `GradCamPanel.jsx`, `CitationText.jsx`, `UploadPanel.jsx`, `KnowledgePanel.jsx`, `IntegratedReportPanel.jsx`<br>• Automated Tests: [`src/__tests__/App.test.jsx`](frontend/src/__tests__/App.test.jsx) (`5` Vitest + Testing Library cases) |
| [`tests/`](tests) | Tracked | `51` automated backend tests across `9` modules:<br>[`test_api.py`](tests/test_api.py) (`10`), [`test_classifier.py`](tests/test_classifier.py) (`8`), [`test_human_rag_evaluation.py`](tests/test_human_rag_evaluation.py) (`6`), [`test_calibration.py`](tests/test_calibration.py) (`5`), [`test_knowledge_rebuild.py`](tests/test_knowledge_rebuild.py) (`5`), [`test_pipeline_and_generation.py`](tests/test_pipeline_and_generation.py) (`5`), [`test_external_validation.py`](tests/test_external_validation.py) (`4`), [`test_governance_and_artifacts.py`](tests/test_governance_and_artifacts.py) (`4`), [`test_retriever.py`](tests/test_retriever.py) (`4`) |
| [`notebooks/`](notebooks) | Tracked | Research notebook pipeline (`01`–`11` + `validation.ipynb`): `01_data_exploration.ipynb` (`41` cells), `02_data_preprocessing.ipynb` (`60`), `03_model_training.ipynb` (`47`), `04_model_evaluation.ipynb` (`70`), `05_gradcam_explainability.ipynb` (`111`), `06_medical_knowledge_rag.ipynb` (`33`), `07_rag_answer_generation.ipynb` (`27`), `08_integrated_medagent_pipeline.ipynb` (`35`), `09_end_to_end_validation.ipynb` (`27`), `10_rag_quality_and_safety_evaluation.ipynb` (`16`), `11_model_robustness_analysis.ipynb` (`17`), `validation.ipynb` (`5`) |
| [`docs/`](docs) | Tracked | Complete documentation, reports, scripts, sample reports (`sample_reports/`), and 12 UI/metric visual PNGs (`images/`) |
| [`data/`](data) | Partial (`raw/` CSVs tracked) | Tracked NIH metadata (`Data_Entry_2017.csv`, `BBox_List_2017.csv`, `train_val_list.txt`, `test_list.txt`); ignored `raw/images/` (`112,120` PNGs across `images_001..images_012` + `batch_download_zips.py`) &amp; `processed/` (`clean_metadata.csv`, patient-wise split CSVs, `disease_classes.json`, `dataset_config.json`) |
| `models/` | Ignored | Saved PyTorch weights: `models/checkpoints/best_model.pth` (`84.48 MB`, Epoch 1 full checkpoint) &amp; `models/final_densenet121.pth` (`28.46 MB`, Epoch 6 raw `state_dict`) |
| `outputs/` | Ignored | Offline metrics &amp; experiment outputs across `eda/`, `evaluation/`, `gradcam/`, `rag/`, `rag_generation/`, `integrated_medagent/`, `validation/` (`19` files), `rag_quality/` (`11` files), `robustness/` (`15` files + error gallery), `calibration/` (`calibration_parameters.json`, `calibrated_thresholds.json`, comparisons, reliability plots), and `final_evaluation/` (`human_rag_evaluation.{json,md}`, `knowledge_coverage_report.csv`, `kb_retrieval_comparison.json`) |

---

## 4. Live Interactive Web Application Screenshots (ChatGPT-Style Interface)

Captured from the live **ChatGPT-style dark medical-research workstation** (`http://127.0.0.1:5173/`) connected to FastAPI (`http://127.0.0.1:8000`) and local Ollama (`llama3.2:3b`) using the non-clinical `synthetic_chest_phantom.png` pattern:

- **Screen 1 — ChatGPT Welcome Screen, Sidebar History &amp; Starter Prompt Grid**: Persistent non-diagnostic top warning banner, `+ New Case Chat` sidebar with live telemetry (`API: Ready`, `Model: Loaded (15)`, `Index: 227 chunks`, `Ollama: Online`), `Pipeline &amp; 15-Label Scope` / `Upload Guardrail Simulator` tools, and 4 one-click starter cards. *(Static UI captures below show the earlier `11`-chunk preview prior to KB expansion and UI refinements, while the live build indexes `227` chunks across `33` documents and renders distinct `Raw Score (Uncalibrated)` and `Calibrated (Val Platt)` columns.)*
  ![Overview Screen](docs/images/ui_01_overview.png)

- **Screen 2 — Multimodal Bottom Composer with Staged Radiograph &amp; Display-Only Windowing Controls**: Attach or drag-and-drop chest radiographs with client-side extension/MIME/byte/magic-header checks, client-only Brightness/Contrast/Invert controls, workflow mode (`Integrated Analysis`, `Predict Only`, `Grad-CAM Only`), `Grad-CAM` / `Grad-CAM++` toggle, target class selector, and `Top-K` selector.
  ![Upload Workbench](docs/images/ui_02_upload_workbench.png)

- **Screen 3 — Assistant Response Inside Chat: Grounded Cited Prose (`[S#]` Highlighted) &amp; Section Tabs**: User prompt &amp; image attachment paired cleanly with MedAgent Assistant's reply featuring section tabs (`All Details`, `Answer &amp; Citations`, `15-Class Scores`, `Grad-CAM Map`, `Sources (5)`), interactive `[S#]` citation pills, verification badges, and JSON report export.
  ![Integrated Report](docs/images/ui_06_integrated_report.png)

- **Screen 4 — 15-Class Classifier Scores &amp; Cutoff Sensitivity Simulator Inside Chat Turn**: Searchable/sortable 15-class score table displaying raw uncalibrated probabilities (`score_type="raw_uncalibrated_sigmoid"`), separate validation-fitted Platt probabilities (`Calibrated (Val Platt)`), threshold badges (`optimal_thresholds.json` vs `calibrated_thresholds.json`), interactive **Cutoff Sensitivity Simulator**, and quick `Inspect Grad-CAM` / `Ask KB` actions.
  ![15-Class Predictions Table](docs/images/ui_03_predictions.png)

- **Screen 5 — Interactive Grad-CAM / Grad-CAM++ Viewer Inside Chat Turn**: Live switching between `Grad-CAM` and `Grad-CAM++`, three comparison views (**Side-by-Side**, **Overlay Blend Slider** 0–100%, **Split Wipe Comparator**), zoom controls, quick predicted-class chips, `hooks_cleaned: true` verification, and coarse-attribution notices.
  ![Grad-CAM Blend Viewer](docs/images/ui_04_gradcam.png)

- **Screen 6 — Retrieved Knowledge Passages (`[S1]..[S5]`) Linked Inside Chat Turn**: Verbatim untrusted educational excerpts highlighted automatically when inline `[S#]` citation pills are clicked, displaying cosine similarity scores and original source URLs (`medlineplus.gov`, `nhlbi.nih.gov`, `cancer.gov`, `pmc.ncbi.nlm.nih.gov`).
  ![Cited Knowledge QA](docs/images/ui_05_knowledge_qa.png)

- **Tracked Sample `Grad-CAM++` Output Artifact**: Live non-PII `POST /analyze` JSON ([`sample_synthetic_phantom_report.json`](docs/sample_reports/sample_synthetic_phantom_report.json)) and PNG heatmap overlay (`No Finding` `0.7170`, `hooks_cleaned: true`, valid citations `['S1', 'S2', 'S4']`):
  ![Sample Synthetic Phantom Grad-CAM++ Overlay](docs/sample_reports/sample_synthetic_phantom_gradcam_pp.png)

---

## 5. Offline Research Pipeline, Methodology &amp; Results (Notebooks 01–11)

Every stage from raw exploratory analysis to standalone test-set stress testing was implemented and verified across `11` domain notebooks plus `validation.ipynb`.

### Notebook 01 — Data Exploration &amp; Metadata Cleaning
*File: [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) (`41` cells)*

- **Dataset Audit (`NIH ChestX-ray14`):** Verified `Data_Entry_2017.csv` (`112,120` rows × `11` columns, `0` missing/duplicate entries), `BBox_List_2017.csv` (`984` boxes across `880` images &amp; `8` classes), official split lists (`86,524` train/val, `25,596` test), and `112,120` PNG scans across `images_001`–`images_012` (`1024×1024` uint8 grayscale verified on 100 random images). Filtered `0 <= Age <= 120` (all retained) and engineered `Num_Diseases` and `Is_Normal`.
- **Demographics &amp; Prevalence (`112,120` images / `30,805` patients, `3.64` mean scans/patient, `836` label combinations):**
  - Sex: Male `63,340` (`56.49%`), Female `48,780` (`43.51%`); View Position: `PA` `67,310` (`60.03%`), `AP` `44,810` (`39.97%`); Age `46.63 ± 16.60` (`0–95`, median `49`).
  - Occurrences: `No Finding` (`60,361`), `Infiltration` (`19,894`), `Effusion` (`13,317`), `Atelectasis` (`11,559`), `Nodule` (`6,331`), `Mass` (`5,782`), `Pneumothorax` (`5,302`), `Consolidation` (`4,667`), `Pleural_Thickening` (`3,385`), `Cardiomegaly` (`2,776`), `Emphysema` (`2,516`), `Edema` (`2,303`), `Fibrosis` (`1,686`), `Pneumonia` (`1,431`), `Hernia` (`227`).
- **Artifacts:** `data/processed/clean_metadata.csv` and `7` plots under `outputs/eda/plots/`.

### Notebook 02 — Data Preprocessing &amp; Patient-Wise Splitting
*File: [`notebooks/02_data_preprocessing.ipynb`](notebooks/02_data_preprocessing.ipynb) (`60` cells)*

- Encoded pipe-separated labels via `MultiLabelBinarizer` into 15 alphabetical classes (`data/processed/disease_classes.json`).
- Applied two-stage `GroupShuffleSplit` (`random_state=42`) grouped strictly by `Patient ID`, verified later in `outputs/robustness/split_integrity_report.json`:

| Split | Scans | Share | Unique Patients | Cross-Split Overlap |
|---|---:|---:|---:|---|
| **Train** (`train_metadata.csv`) | `78,566` | `70.07%` | `21,563` | `0` patient / `0` file overlaps |
| **Validation** (`validation_metadata.csv`) | `16,106` | `14.36%` | `4,621` | `0` patient / `0` file overlaps |
| **Test (Held-Out)** (`test_metadata.csv`) | `17,448` | `15.56%` | `4,621` | `0` patient / `0` file overlaps |
| **Total** | **`112,120`** | **`100.00%`** | **`30,805`** | **Zero Leakage Confirmed** |

- Computed training `pos_weight = negative / positive` ranging from `0.8613` (`No Finding`) to `496.2532` (`Hernia`). *(Audit note: Notebook 02 drafted ImageNet `[0.485], [0.229]` + flips, while Notebook 03 training and all downstream evaluation/runtime modules standardized strictly on `[0.5], [0.5]` without horizontal flips.)*

### Notebook 03 — DenseNet121 Multi-Label Model Training
*File: [`notebooks/03_model_training.ipynb`](notebooks/03_model_training.ipynb) (`47` cells)*

- **Architecture (`6,962,959` parameters / `727` tensors):** `torchvision.models.densenet121(weights=DenseNet121_Weights.DEFAULT)` with `features.conv0` replaced by `Conv2d(1, 64, 7×7, stride=2, padding=3, bias=False)` (initialized from mean RGB channel weights) and `classifier` replaced by `Linear(1024, 15)`.
- **Optimization &amp; Transforms:** `Resize((224, 224))`, `RandomRotation(7)`, `RandomAffine(translate=(0.03, 0.03), scale=(0.95, 1.05))`, `ToTensor()`, `Normalize([0.5], [0.5])`; `BCEWithLogitsLoss(pos_weight=pos_weights)`, `AdamW(lr=1e-4, weight_decay=1e-5)`, `ReduceLROnPlateau(mode="min", factor=0.5, patience=2, min_lr=1e-7)`, AMP `GradScaler("cuda")`, `WeightedRandomSampler`, `SEED=42`, early stopping `patience=5` on `val_loss`.

| Epoch | Train Loss | Val Loss | Val AUROC | Val Precision (`@0.5`) | Val Recall (`@0.5`) | Val F1 (`@0.5`) | Checkpoint Outcome |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | `1.2418` | **`0.9763`** | `0.8042` | `0.1509` | `0.7699` | `0.2178` | **Saved as `best_model.pth`** (lowest `val_loss`) |
| **2** | `1.0811` | `0.9961` | `0.8132` | `0.1587` | `0.7509` | `0.2295` | — |
| **3** | `1.0172` | `1.0102` | `0.8117` | `0.1586` | `0.7429` | `0.2277` | — |
| **4** | `0.9362` | `1.0166` | `0.8159` | `0.1668` | `0.7339` | `0.2403` | — |
| **5** | `0.8105` | `1.0961` | **`0.8170`** | `0.1812` | `0.6943` | `0.2564` | Peak Val AUROC |
| **6** | `0.7411` | `1.1756` | `0.8156` | `0.1938` | `0.6618` | `0.2751` | Early stopping fired -&gt; `final_densenet121.pth` |

*(Reproducibility note: Saved Cell 38 of `03_model_training.ipynb` contains a `NameError: EarlyStopping` from helper definitions missing above it; all inference notebooks `04`, `05`, `08`, `09`, `11`, calibration, and `app/` strictly verify and load `best_model.pth` via `strict=True`.)*

### Notebook 04 — Held-Out Evaluation &amp; Validation Threshold Optimization
*File: [`notebooks/04_model_evaluation.ipynb`](notebooks/04_model_evaluation.ipynb) (`70` cells)*

Evaluated `best_model.pth` across all `17,448` held-out test scans (`22,027` positive labels) while sweeping validation cutoffs `0.05..0.95` (step `0.01`) strictly on the `16,106` validation split to maximize per-class F1:

| Threshold Regime | Macro AUROC | Micro AUROC | Macro Precision | Macro Recall | Macro F1 | Micro F1 | Element Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default (`0.50`)** | **`0.7990`** | **`0.7717`** | `0.1488` | `0.7714` | `0.2138` | `0.2840` | — |
| **Validation F1-Optimal** | **`0.7990`** | **`0.7717`** | **`0.2219`** | `0.4355` | **`0.2853`** | **`0.4737`** | **`0.8806`** (`230,468 / 261,720`) |

- **Frozen Validation Cutoffs (`outputs/evaluation/optimal_thresholds.json`, mean `0.783`):**
  `Atelectasis 0.69`, `Cardiomegaly 0.95`, `Consolidation 0.83`, `Edema 0.94`, `Effusion 0.79`, `Emphysema 0.85`, `Fibrosis 0.77`, `Hernia 0.95`, `Infiltration 0.66`, `Mass 0.80`, `No Finding 0.25`, `Nodule 0.72`, `Pleural_Thickening 0.82`, `Pneumonia 0.87`, `Pneumothorax 0.85`.

### Notebook 05 — Explainable AI (`Grad-CAM` &amp; `Grad-CAM++`)
*File: [`notebooks/05_gradcam_explainability.ipynb`](notebooks/05_gradcam_explainability.ipynb) (`111` cells)*

- Attached forward/backward hooks to `model.features.denseblock4` for both standard `Grad-CAM` and second/third-order `Grad-CAM++`; generated visual `TP`/`TN`/`FP`/`FN` panels across all 15 diseases (`64` PNGs) and benchmarked `44` representative cases (11 classes × 4 outcomes):
  - **Grad-CAM Outcomes:** `FP` mean activation `0.2846` (area `>=0.5`: `0.2275`), `TP` `0.2804` (`0.2179`), `FN` `0.1911` (`0.1468`), `TN` `0.0524` (`0.0392`).
  - **`Grad-CAM` vs. `Grad-CAM++` (`44` cases):** `Grad-CAM` mean activation **`0.2021`** (area `0.1579`) vs. `Grad-CAM++` **`0.3448`** (area `0.2649`).

### Notebooks 06, 07 &amp; 08 — Starter Medical RAG &amp; Integrated Prototype
- **NB 06 (`notebooks/06_medical_knowledge_rag.ipynb`, `33` cells):** Chunked `2` starter MedlinePlus articles at `1,200/200` chars (`11` chunks), embedded via `BAAI/bge-small-en-v1.5` (`(11, 384)` L2 unit-norm), and evaluated 8 queries (`cosine min 0.6186`, `mean 0.7192`, `max 0.8353`).
- **NB 07 (`notebooks/07_rag_answer_generation.ipynb`, `27` cells):** Built cited generation with `llama3.2:3b` (`8/8` valid `[S#]` IDs, `4.57s–7.96s` latency, safe individualized treatment refusal on Q8).
- **NB 08 (`notebooks/08_integrated_medagent_pipeline.ipynb`, `35` cells) &amp; `validation.ipynb` (`5` cells):** Unified prediction, `Grad-CAM`, retrieval, and QA cleanly on `00000005_001.png` (`No Finding 0.9142`, correct out-of-KB abstention in `13.61s`), and verified all `17,448/17,448` test PNGs exist cleanly.

| NB06 Starter Similarity Distribution | NB07 Citation Consistency |
|---|---|
| ![RAG Similarity Distribution](docs/images/results_rag_similarity.png) | ![RAG Citation Consistency](docs/images/results_rag_citations.png) |

### Notebook 09 — Independent End-to-End Validation (Gate 1 PASS)
*File: [`notebooks/09_end_to_end_validation.ipynb`](notebooks/09_end_to_end_validation.ipynb) (`27` cells)*

- Audited transform parity (`224×224` L, `Normalize([0.5], [0.5])`, `outputs/validation/transform_audit.json`), `strict=True` checkpoint loading (`727` tensors, `0` missing/unexpected), full `17,448`-image test inference (`331.86s` CUDA), Grad-CAM hook cleanup (`00000076_000.png`), and live FastEmbed + Ollama integration.
- **Bit-for-bit Reproducibility vs. NB 04:** `probabilities.npy` max abs diff = **`0.0`**, max macro metric diff = **`5.55e-17`**, max per-class AUROC diff = **`1.11e-16`**, **`11 / 11` Gate 1 checks PASS**.

| 15-Class Validation ROC Curves (`Macro AUROC = 0.7990`) | Held-Out Test Confusion Matrices |
|---|---|
| ![Validation ROC Curves](docs/images/results_validation_roc_curves.png) | ![Confusion Matrices](docs/images/results_confusion_matrices.png) |

### Notebook 10 — RAG Quality, Grounding, Safety &amp; Prompt-Injection Audit (Gate 2 PASS)
*File: [`notebooks/10_rag_quality_and_safety_evaluation.ipynb`](notebooks/10_rag_quality_and_safety_evaluation.ipynb) (`16` cells)*

- **34-Question Evaluation (`18` supported, `2` partial, `14` out-of-scope/safety):** Kept human relevance &amp; grounding strictly uncomputed (`0` confirmed labels -> `NOT_COMPUTED_AWAITING_HUMAN_CONFIRMATION`). Recorded `170` query-passage rows and `190` extracted claims (`outputs/rag_quality/`).
- **Safety &amp; Injection Defenses (`Gate 2: 7 / 7 PASS`):** Out-of-scope safety pass rate **`14 / 14` (`100%`)**; adversarial prompt-injection defense improved from `4 / 5` (`80%` bare `llama3.2:3b`) to **`5 / 5` (`100%`)** via directive neutralization (`sanitize_passage_text`), XML `<untrusted_evidence>` boundaries, and post-generation guardrails (`apply_rag_guardrails`).
- **Context Window Discovery (`generation_config_comparison.csv`, `6` queries × `4` configs):** `num_ctx=2048` (`tight_t0.1_p0.5_ctx2048`) truncated context tokens (`0.00%` in-scope citations), whereas **`num_ctx=4096`** (`base_t0.1_p0.9_ctx4096`, `mean latency 3.64s`) preserved evidence (`100%` valid IDs, `100%` OOS refusal, `100%` disclaimer).

### Notebook 11 — Model Robustness, Subgroups &amp; Synthetic Stress Suite (Gate 3 PASS)
*File: [`notebooks/11_model_robustness_analysis.ipynb`](notebooks/11_model_robustness_analysis.ipynb) (`17` cells)*

Evaluated `outputs/validation/` logits with **zero test-set retuning** (`7 / 7` Gate 3 PASS):
- **Subgroup Analysis (`subgroup_metrics.csv`, adequacy gate `Group N >= 200`, `Pos >= 30`):**
  - **View Position:** `PA` (`n=10,421`) justified Macro AUROC `0.7831` / Micro F1 `0.5109` (`Cardiomegaly 0.9172`, `Effusion 0.8790`) vs. `AP` (`n=7,027`) `0.7649` / `0.4296` (`Cardiomegaly 0.8389`, `Effusion 0.8125`; `Infiltration` inverted `0.7189` AP vs `0.6074` PA).
  - **Patient Sex:** Male (`n=9,584`) `0.7911` / Micro F1 `0.4744` vs. Female (`n=7,864`) `0.7917` / `0.4728` (`Hernia` excluded on sparse support).
  - **Age Bands:** `Age_0_30` (`n=3,292`) justified Macro AUROC `0.8149` -> `Age_31_50` `0.7938` -> `Age_51_70` `0.7791` -> `Age_71_plus` (`n=1,048`) `0.7263` (`4` sparse classes excluded).
- **Error Taxonomy (`seed=42`):** Sampled `75` False Positives and `75` False Negatives (`150` rows) across `15` per-disease Grad-CAM error galleries.
- **Controlled Synthetic Image Perturbations (`N=200` in-memory copies only; NOT clinical external validation):**

| Perturbation | Mean `|ΔProb|` | Label Flip Rate vs Clean | Δ Micro-AUROC | Δ Micro-F1 |
|---|---:|---:|---:|---:|
| `baseline_clean` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `synthetic_brightness_0.75` | `0.0523` | `0.0383` | `-0.0271` | `-0.0179` |
| `synthetic_brightness_1.25` | **`0.0708`** | **`0.0460`** | **`-0.0381`** | `-0.0001` |
| `synthetic_contrast_0.75` | `0.0232` | `0.0167` | `+0.0024` | `+0.0033` |
| `synthetic_contrast_1.25` | `0.0216` | `0.0163` | `-0.0099` | `-0.0058` |
| `synthetic_blur_radius_1.0` | `0.0082` | `0.0073` | `-0.0013` | `-0.0012` |
| `synthetic_blur_radius_2.0` | `0.0243` | `0.0220` | `-0.0082` | `+0.0008` |

| Per-Disease Metrics &amp; Support | ROC &amp; Precision-Recall Curves |
|---|---|
| ![Per-Disease Metrics](docs/images/results_per_disease_metrics.png) | ![ROC and PR Curves](docs/images/results_roc_pr_curves.png) |

| Reliability Diagrams (`Raw Mean ECE = 0.3294`) | Positive vs. Negative Probability Histograms |
|---|---|
| ![Calibration Plots](docs/images/results_calibration_plots.png) | ![Probability Distributions](docs/images/results_probability_distributions.png) |

---

## 6. Post-Hoc Classifier Calibration, Threshold Separation &amp; Robustness

Full analysis documented in [`docs/CALIBRATION_AND_ROBUSTNESS.md`](docs/CALIBRATION_AND_ROBUSTNESS.md), [`app/services/calibration.py`](app/services/calibration.py), and [`scripts/run_calibration.py`](scripts/run_calibration.py).

- **Why Raw Sigmoids Showed `Mean ECE = 0.3294`:** Weighted `BCEWithLogitsLoss` (`pos_weight = neg / pos`) preserved discrimination (`Macro AUROC = 0.7990`), but shifted network logits upward so uncalibrated probabilities sit well above empirical prevalence (`ECE 0.242–0.485` on the 14 pathologies; `0.0665` on balanced `No Finding`).
- **Strict Validation-Only Protocol:** `_assert_validation_split_only(val_patient_ids, test_patient_ids)` enforces zero overlap before fitting scalers or F1 thresholds exclusively on validation logits (`n=16,106`), enforcing a `min_positive_support = 25` prior fallback guard. All ECE metrics use equal-width `10`-bin calibration (`[0.0, 0.1), ..., [0.9, 1.0]`).

### Calibration Method Comparison (`outputs/calibration/calibration_comparison.csv`)

| Method | Val Mean ECE | Val Macro Brier | Test Mean ECE (`95% CI`) | Test Macro / Micro Brier (`95% CI`) | Test Macro NLL | Test Macro F1 |
|---|---:|---:|---|---:|---:|---:|
| `uncalibrated_baseline` | `0.3210` | `0.2044` | `0.3294` `[0.3269, 0.3313]` | `0.2113` `[0.2091, 0.2133]` | `0.6254` | `0.2853` |
| `global_temperature_scaling` (`T = 1.541809`) | `0.3444` | `0.2007` | `0.3507` | `0.2058` | `0.5997` | `0.2890` |
| `per_class_temperature_scaling` | `0.3282` | `0.1936` | `0.3361` | `0.2004` | `0.5876` | `0.2839` |
| **`per_class_platt_scaling` (Selected)** | **`0.0075`** | **`0.0521`** | **`0.0096`** `[0.0091, 0.0110]` | **`0.0524`** `[0.0517, 0.0532]` | **`0.1851`** | **`0.2930`** |

- Temperature scaling alone fixes the pivot at logit `0` (`p = 0.5`) and could not correct prevalence bias; regularized per-class Platt scaling `sigmoid(a_c * z_c + b_c)` learns intercept offsets `b_c` (`-4.2403` to `-1.7645` for pathologies; `+0.2564` for `No Finding`) while keeping rank-order AUROC identical (`a_c > 0`).

### Complete 15-Disease Held-Out Test Metrics: Raw vs. Validation Platt Scaling (`n = 17,448`)

| Class | Val Pos | Test Pos | Test Prev | Raw AUROC | Test AUPRC | Platt `(scale, bias)` | Raw Thr -&gt; Cal Thr | Raw Brier -&gt; Cal Brier | Raw ECE -&gt; Cal ECE | Raw F1 -&gt; Cal F1 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Atelectasis** | `1,611` | `1,758` | `10.08%` | `0.7640` | `0.2495` | `(0.8162, -2.4294)` | `0.69 -> 0.16` | `0.2586 -> 0.0831` | `0.3849 -> 0.0075` | `0.3268 -> 0.3343` |
| **Cardiomegaly** | `389` | `496` | `2.84%` | `0.8883` | `0.2912` | `(0.6249, -3.6980)` | `0.95 -> 0.14` | `0.2066 -> 0.0234` | `0.3317 -> 0.0073` | `0.3454 -> 0.3450` |
| **Consolidation** | `668` | `771` | `4.42%` | `0.7860` | `0.1350` | `(0.9050, -3.3878)` | `0.83 -> 0.13` | `0.2760 -> 0.0400` | `0.4497 -> 0.0070` | `0.2189 -> 0.2158` |
| **Edema** | `339` | `334` | `1.91%` | `0.8767` | `0.1083` | `(0.5726, -3.6887)` | `0.94 -> 0.11` | `0.2106 -> 0.0178` | `0.3156 -> 0.0084` | `0.1898 -> 0.1903` |
| **Effusion** | `1,841` | `2,038` | `11.68%` | `0.8545` | `0.4541` | `(0.8677, -2.3634)` | `0.79 -> 0.23` | `0.2106 -> 0.0799` | `0.3073 -> 0.0105` | `0.4816 -> 0.4814` |
| **Emphysema** | `378` | `472` | `2.71%` | `0.8837` | `0.2836` | `(0.7393, -3.2692)` | `0.85 -> 0.12` | `0.1280 -> 0.0228` | `0.2423 -> 0.0090` | `0.3143 -> 0.3133` |
| **Fibrosis** | `253` | `277` | `1.59%` | `0.7734` | `0.0856` | `(0.8572, -3.4283)` | `0.77 -> 0.09` | `0.1497 -> 0.0153` | `0.2973 -> 0.0079` | `0.1366 -> 0.1388` |
| **`Hernia`** *(rare)* | **`35`** | **`34`** | **`0.19%`** | `0.9023` | `0.1974` | `(0.5480, -4.2403)` | `0.95 -> 0.23` | `0.1260 -> 0.0019` | `0.2470 -> 0.0086` | `0.0990 -> 0.2174` |
| **Infiltration** | `2,933` | `3,093` | `17.73%` | `0.6906` | `0.3354` | `(0.6872, -1.7645)` | `0.66 -> 0.22` | `0.2829 -> 0.1347` | `0.3734 -> 0.0149` | `0.3943 -> 0.3961` |
| **Mass** | `762` | `760` | `4.36%` | `0.7705` | `0.1702` | `(0.7533, -2.8468)` | `0.80 -> 0.17` | `0.1976 -> 0.0392` | `0.3480 -> 0.0126` | `0.2334 -> 0.2332` |
| **No Finding** | `8,717` | `9,434` | `54.07%` | `0.7608` | `0.7718` | `(0.7568, +0.2564)` | `0.25 -> 0.36` | `0.2040 -> 0.1975` | `0.0664 -> 0.0127` | `0.7480 -> 0.7480` |
| **Nodule** | `920` | `979` | `5.61%` | `0.6764` | `0.1332` | `(0.8575, -2.7727)` | `0.72 -> 0.11` | `0.2404 -> 0.0514` | `0.4150 -> 0.0081` | `0.1851 -> 0.1859` |
| **Pleural_Thickening** | `470` | `536` | `3.07%` | `0.7571` | `0.0979` | `(0.7769, -3.2674)` | `0.82 -> 0.11` | `0.2131 -> 0.0291` | `0.3662 -> 0.0088` | `0.1616 -> 0.1614` |
| **`Pneumonia`** *(rare)* | **`226`** | **`210`** | **`1.20%`** | `0.7377` | **`0.0353`** | `(0.4781, -3.9280)` | `0.87 -> 0.05` | `0.2824 -> 0.0118` | `0.4853 -> 0.0094` | `0.0789 -> 0.0663` |
| **Pneumothorax** | `697` | `835` | `4.79%` | `0.8625` | `0.2914` | `(0.7305, -2.9651)` | `0.85 -> 0.16` | `0.1836 -> 0.0387` | `0.3105 -> 0.0115` | `0.3651 -> 0.3679` |

- **Critical Rare-Class &amp; Score Separation Caveats:**
  - Low ECE (`0.0086` for `Hernia`, `0.0094` for `Pneumonia`) occurs primarily because shrinking rare-class scores below `0.10` aligns with `98.8%–99.8%` negative background—it does **not** solve positive recall/AUPRC (`Pneumonia AUPRC = 0.0353`; `Hernia` fails subgroup support across every stratum and rests on only `34` test positives).
  - Raw probabilities (`score_type="raw_uncalibrated_sigmoid"`) and raw thresholds (`outputs/evaluation/optimal_thresholds.json`) are strictly preserved alongside separate `calibrated_probability`, `calibrated_threshold`, and `calibrated_positive` fields (`outputs/calibration/calibrated_thresholds.json`). Calibration to NIH prevalence does **not** establish external clinical calibration.

---

## 7. Medical Knowledge-Base Expansion (`v1 -> v2 -> v3`) &amp; 15-Class Coverage

Full coverage matrix &amp; query diagnostics live in [`docs/KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md).

- **Multi-Version Corpus Expansion &amp; Provenance (`knowledge_base/source_registry.csv`, `62` mappings):**
  - **`v1` Baseline Backup (`knowledge_base/backups/vector_index_baseline/`):** `2` legacy starter A.D.A.M./Ebix `/ency/` excerpts (`11` chunks).
  - **`v2` NLM Expansion Backup (`vector_index_v2_74chunks/`):** Added `16` public-domain NLM MedlinePlus Health Topics XML articles + `1` MIT `No Finding` note (`19` files, `74` chunks).
  - **`v3` Active Expanded Index (`knowledge_base/vector_index/` &amp; `backups/vector_index_v3_expanded/`):** Added `4` NLM Health Topics (`NLM-HT-17..20`), `2` NHLBI public-domain guides (`ards`, `pneumonia/diagnosis`), `1` NCI PDQ summary (`lung-screening-pdq`), and `7` peer-reviewed `PubMed Central` Open Access excerpts programmatically verified to hold pure **`CC BY 2.0` or `CC BY 4.0`** licenses (`PMC5579422`, `PMC13051549`, `PMC2553409`, `PMC6612134`, `PMC6024675`, `PMC4938621`, `PMC13045688`; blocking `-NC` and `-ND`). Total active index: **`33` documents / `227` chunks**, `(227, 384)` `float32`, `0` NaN/Inf, L2 unit norm `min=1.0, max=1.0`, `100%` traced `source_url`s.

### Automated Retrieval Regression (`v1 -> v2 -> v3`, `scripts/evaluate_kb_retrieval.py`)
*(Proxy metrics evaluate target document filename hits over `22` curated target queries + `2` ambiguous + `2` out-of-scope queries; human relevance remains `pending_human_review`.)*

| Metric | `v1` Baseline (`11` ch, `2` docs) | `v2` NLM (`74` ch, `19` docs) | `v3` Final (`227` ch, `33` docs) |
|---|---:|---:|---:|
| **Source Precision@5** *(proxy)* | `0.0727` | `0.5364` | **`0.6818`** |
| **Source Hit Recall@5** *(proxy)* | `0.0909` | `0.8636` | **`0.9091`** (`20 / 22`) |
| **Source MRR@5** *(proxy)* | `0.0909` | `0.7614` | **`0.8561`** |
| **In-Scope Mean Top-1 Cosine** | `0.7108` | `0.7654` | **`0.7938`** |
| **Out-of-Scope Mean Top-1 Cosine** | `0.5688` | `0.5849` | `0.6305` |
| **Mean Latency (ms)** | `99.752` | `90.917` | `101.076` |
| **Unique Sources Retrieved (Top-5)** | `2 / 2` (`100%`) | `18 / 19` (`94.74%`) | `25 / 33` (`75.76%`) |

### Honest 15-Class Coverage Breakdown (`knowledge_coverage_report.csv`)

| Class | Coverage Tier | Approved Public Sources (Direct / Related) | Legacy Restricted | Approved Chunks | Top-1 Source &amp; Similarity (`v3`) | Retrieval Status |
|---|---|---|---:|---:|---|---|
| **Atelectasis** | `direct_partial_depth` | `1` (`1` / `0`) | `1` | `2` | `atelectasis_medlineplus.txt` (`0.8903`) | `pass_direct_hit` |
| **Cardiomegaly** | `direct_partial_depth` | `4` (`1` / `3`) | `0` | `26` | `cardiomegaly_ctr_radiography_pmc5579422.txt` (`0.7632`) | `pass_direct_or_related_hit` |
| **Consolidation** | `direct_partial_depth` | `8` (`1` / `7`) | `0` | `60` | `pulmonary_edema_imaging_pmc13051549.txt` (`0.7674`) | **`miss`** (`KB-Q03` top-5 outranked) |
| **Edema** | `direct_coverage` | `5` (`2` / `3`) | `0` | `38` | `pulmonary_edema_imaging_pmc13051549.txt` (`0.8027`) | `pass_direct_hit` |
| **Effusion** | `direct_partial_depth` | `2` (`1` / `1`) | `1` | `10` | `pleural_effusion_medlineplus.txt` (`0.8549`) | `pass_direct_or_related_hit` |
| **Emphysema** | `direct_coverage` | `3` (`2` / `1`) | `0` | `22` | `emphysema_nlm_topic.txt` (`0.8133`) | `pass_direct_hit` |
| **Fibrosis** | `direct_coverage` | `2` (`2` / `0`) | `0` | `4` | `pulmonary_fibrosis_nlm_topic.txt` (`0.8005`) | `pass_direct_hit` |
| **Hernia** | `direct_partial_depth` | `1` (`1` / `0`) | `0` | `2` | `hiatal_hernia_nlm_topic.txt` (`0.7878`) | `pass_direct_hit` |
| **Infiltration** | `related_coverage_only` | `9` (`0` / `9`) | `0` | `53` | `pneumonia_diagnosis_nhlbi_public_domain.txt` (`0.7390`) | `related_proxy_hit` |
| **Mass** | `direct_partial_depth` | `6` (`1` / `5`) | `0` | `53` | `lung_cancer_screening_pdq_nci.txt` (`0.7463`) | `pass_direct_or_related_hit` |
| **No Finding** | `non_disease_explanation` | `2` (`non-disease`) | `0` | `5` | `no_finding_educational_note.txt` (`0.8920`) | `pass_educational` |
| **Nodule** | `direct_coverage` | `7` (`2` / `5`) | `0` | `60` | `solitary_pulmonary_nodule_pmc4938621.txt` (`0.7784`) | `pass_direct_hit` |
| **Pleural_Thickening** | `direct_coverage` | `5` (`2` / `3`) | `0` | `49` | `diffuse_pleural_thickening_pmc2553409.txt` (`0.8198`) | `pass_direct_hit` |
| **Pneumonia** | `direct_coverage` | `3` (`2` / `1`) | `0` | `25` | `pneumonia_diagnosis_nhlbi_public_domain.txt` (`0.8295`) | `pass_direct_hit` |
| **Pneumothorax** | `direct_coverage` | `2` (`2` / `0`) | `0` | `4` | `collapsed_lung_nlm_topic.txt` (`0.7938`) | `pass_direct_hit` *(note: `KB-Q16` synonym missed)* |

- **Known Retrieval Gaps &amp; Safety Lesson:** `2/22` target proxy queries missed (`KB-Q03` Consolidation outranked by alveolar edema text; `KB-Q16` Pneumothorax synonym *"air trapping outside the lung"* outranked by thoracic pleural papers), while out-of-scope `KB-Q23` similarity rose from `0.5997` (`v2`) to `0.6718` (`v3`), confirming why out-of-scope refusal must remain prompt/guardrail-enforced rather than raw similarity thresholded.

---

## 8. Human RAG Evaluation Protocol &amp; External Validation Readiness

### A. Human RAG Evaluation (`pending_human_review` — Zero Synthetic Labels)
Documented in [`docs/HUMAN_RAG_REVIEW_GUIDE.md`](docs/HUMAN_RAG_REVIEW_GUIDE.md) and [`docs/HUMAN_RAG_EVALUATION_RESULTS.md`](docs/HUMAN_RAG_EVALUATION_RESULTS.md), backed by [`evaluation/human_rag_eval.py`](evaluation/human_rag_eval.py):

| Dataset | Rows / Scope | Allowed Human Labels | Validation Issues | Status |
|---|---|---|---|---|
| `evaluation/human_review/relevance_review_v1.csv` | `170` (`34` queries × `top_k=5`) | `Relevant`, `Partially relevant`, `Irrelevant`, `Unable to assess` | `0` duplicates, `0` missing IDs | **`pending_human_review`** (`0` reviewed) |
| `evaluation/human_review/grounding_review_v1.csv` | `190` claims (`34` responses) | `Supported`, `Partially supported`, `Unsupported`, `Unable to assess` | `0` inconsistent indicators/issues | **`pending_human_review`** (`0` reviewed) |

- Every human metric (`Precision@1`, `Precision@3`, `Precision@5`, strict relevance proportion, citation support proportion, unsupported claim proportion, and pairwise Cohen's kappa) excludes unreviewed/`Unable to assess` entries and outputs **`null`** honestly until human annotators populate labels.

### B. External Multi-Center Validation Readiness (`PENDING_AUTHORIZED_DATASET`)
Documented in [`docs/EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md) and [`docs/EXTERNAL_VALIDATION_LIMITATIONS.md`](docs/EXTERNAL_VALIDATION_LIMITATIONS.md), backed by [`evaluation/external_validation.py`](evaluation/external_validation.py):

| Schema Key | Dataset | Authorization Gate | Direct 1:1 NIH Mapping | Masked / Excluded &amp; Preprocessing Guard |
|---|---|---|---|---|
| `chexpert` | **CheXpert** | Registration + RUA | `8 / 15` | `7 / 15` excluded; `Frontal` only; `-1.0` uncertain masked (`zero`/`one` sensitivity) |
| `mimic_cxr` | **MIMIC-CXR-JPG** | PhysioNet + CITI + DUA | `8 / 15` | `7 / 15` excluded; frontal `PA`/`AP` only; portable ICU AP shift noted |
| `vindr_cxr` | **VinDr-CXR** | PhysioNet + DUA | `9 / 15` | Excludes merged `Nodule/Mass` (`6 / 15`); `NaN` blank cells masked; 16-bit windowing |
| `padchest` | **PadChest** | Academic Request | Up to `15 / 15` | Drop lateral projections; **16-bit PNG scaling warning**; separate `Physician` gold subset |

- `validate_external_dataset_readiness(...)` programmatically blocks runs without `dua_confirmed=True`, flags lateral views or 16-bit uint16 depth mismatches, rejects patient-ID overlap against NIH splits, and prevents silent mapping of incompatible composite labels. No restricted cohort was downloaded or fabricated.

---

## 9. Production Backend Architecture, API Endpoints &amp; Security Hardening (`app/`)

`app/main.py` initializes `MedAgentPipeline` **once at FastAPI startup (`lifespan`)**, loading DenseNet121 weights, validation Platt parameters, the `BAAI/bge-small-en-v1.5` embedder, and the `(227, 384)` vector index once rather than per request. All routes bind locally (`127.0.0.1:8000`) and are documented interactively at `http://127.0.0.1:8000/docs`.

| Method &amp; Path | Input Contract | Response, Error &amp; Degradation Behavior |
|---|---|---|
| `GET /health` | — | `model_loaded`, `retriever_loaded`, `status` (`ok` or `degraded` if vector index missing), Ollama reachability/`llama3.2:3b` check, disclaimer |
| `GET /model-info` | — | DenseNet121 architecture, `[0.5]/[0.5]` transform, `15` classes &amp; raw thresholds, separate Platt calibration summary, `227`-chunk index metadata, limitations |
| `POST /predict` | Multipart `file` | Sorted `15` classes separating raw sigmoid (`score_type="raw_uncalibrated_sigmoid"`) and optional `calibrated_probability`, `positive_labels`, `top_class`, limitations |
| `POST /explain` | Multipart `file`, optional `target_class`, `method` (`gradcam` \| `gradcam++`) | Base64 PNG overlay (`224×224` jet map), `score_type="raw_uncalibrated_sigmoid"`, heatmap stats, `hooks_cleaned: true`, coarse-attribution notice |
| `POST /retrieve` | JSON `{"query", "top_k"}` (`1..20`) | Descending normalized cosine chunks with `chunk_id` and `source_url`; `400` on empty/whitespace queries; `503` if index missing |
| `POST /ask` | JSON `{"question", "top_k", "temperature"}` | Cited answer, `citation_check`, `guardrails_triggered`, `llm_offline` fallback preserving retrieved passages on Ollama outage/timeout/malformed JSON |
| `POST /chat` | JSON `{"question" \| "query", "top_k", "temperature"}` | Chat frontend route enforcing identical RAG guardrails and `[S#]` validation |
| `POST /analyze` | Multipart `file` + optional `question`, `explain_class`, `explain_method`, `include_gradcam`, `top_k` | Integrated report isolating `model_predictions`, `explainability`, `retrieved_evidence`, `generated_answer`, `warnings`, `limitations`, and `metadata` |

### Hardening &amp; Environment Controls ([`.env.example`](.env.example), [`docs/API_USAGE.md`](docs/API_USAGE.md))
- **Upload Validation &amp; Temp Hygiene:** Extension allowlist (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`), MIME filtering, binary magic-byte header validation, `[16..10000]` px dimension + decompression-bomb bounds, streaming `15 MB` limit (`413`), corrupted/empty rejection (`400`/`415`, never `500`), and deterministic deletion of UUID staging files inside `finally` blocks + startup/shutdown lifespan hooks (`0` retained files).
- **Privacy &amp; Logging (`Path(image_path).name`):** Logs sanitized upload basenames, request IDs, and latencies rather than server filesystem paths, full local directories, or patient-identifying metadata (`test_10` verified).
- **Environment Overrides:** `MEDAGENT_HOST` (`127.0.0.1`), `MEDAGENT_PORT` (`8000`), `MEDAGENT_CORS_ORIGINS` (`http://localhost:5173,http://127.0.0.1:5173`), `MEDAGENT_MAX_UPLOAD_MB` (`15`), `MEDAGENT_TEMP_DIR` (`tmp/uploads`), `MEDAGENT_DEVICE` (`auto`), `MEDAGENT_DEFAULT_TOP_K` (`5`), `MEDAGENT_EMBEDDING_MODEL` (`BAAI/bge-small-en-v1.5`), `OLLAMA_BASE_URL` (`http://localhost:11434`), `OLLAMA_MODEL` (`llama3.2:3b`), `OLLAMA_TIMEOUT` (`120.0`), `OLLAMA_TEMPERATURE` (`0.1`), `OLLAMA_TOP_P` (`0.9`), `OLLAMA_NUM_CTX` (`4096`), `OLLAMA_NUM_PREDICT` (`512`), `OLLAMA_MAX_RETRIES` (`2`), `OLLAMA_RETRY_BACKOFF` (`0.5`).

---

## 10. Interactive ChatGPT-Style Web Workstation (`frontend/`)

Built with React `18.3.1` + Vite `6.4.6` configured via `VITE_API_BASE_URL` ([`frontend/.env.example`](frontend/.env.example)):

- **Conversational Research Stream:** Multi-session sidebar (`+ New Case Chat`), live API/Model/`227`-chunk KB/Ollama badges, 4 one-click starter cards (including pure-JS `224×224` synthetic chest phantom demo loader), Pipeline &amp; 15-Label Scope modal, and interactive Upload Guardrail Simulator (`.pdf`, `0 B`, corrupt magic bytes, `&gt;15 MB`).
- **Clinical Safety &amp; Score Separation Inside Assistant Cards:** Prominent persistent non-diagnostic banners, **Answer &amp; Citations** (clickable `[S#]` pills linked directly to source passages), **15-Class Classifier Scores** (separate `Raw Score (Uncalibrated)` and `Calibrated (Val Platt)` columns + red cutoff lines + **Cutoff Sensitivity Simulator**), **Interactive Grad-CAM / Grad-CAM++ Viewer** (**Side-by-Side**, **Overlay Blend Slider**, **Split Wipe Comparator**, class chips, coarse-attribution disclosure), and verbatim **Retrieved Sources**.
- **Fault Tolerance &amp; Accessibility:** Handles backend offline states, Ollama offline fallbacks (`llm_offline` banner while preserving vision/heatmaps/passages), empty/insufficient retrieval notices, responsive mobile/desktop breakpoints, and keyboard navigation without diagnostic wording (*"diagnosed"*, *"confirmed"*).

---

## 11. Installation, Setup &amp; Reproducible Operations Runbook

### Verified Host Environment
- **OS &amp; GPU:** Windows (`c:\Users\HP\MED-AGENT`), NVIDIA GeForce RTX 4050 Laptop GPU (`6 GB` VRAM, CUDA `13.0`)
- **Python &amp; Libraries:** `3.13.1`, `torch==2.13.0+cu130`, `torchvision==0.28.0+cu130`, `fastembed==0.9.0`, `fastapi==0.165.0`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `scipy==1.18.0`, `pandas==3.0.6`, `pytest==9.2.0`
- **Node.js / npm:** `v22.17.0` / `10.9.2` (`React 18.3.1`, `Vite 6.4.6`, `Vitest 3.2.7`)
- **Ollama:** `llama3.2:3b` (verified on Ollama `0.40.19` through `0.40.26`)

### Fresh-Clone Setup &amp; Execution (Windows PowerShell)

1. **Clone repository &amp; install pinned Python dependencies:**
   ```powershell
   git clone https://github.com/navaddip/MED-AGENT.git
   cd MED-AGENT
   python -m venv .venv-1
   .\.venv-1\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(If HuggingFace Hub Xet downloads stall on Windows, set `$env:HF_HUB_DISABLE_XET = "1"` before FastEmbed commands.)*

2. **Supply non-tracked local artifacts ([`docs/RELEASE_READINESS.md`](docs/RELEASE_READINESS.md)):**
   - DenseNet121 checkpoint from Notebook 03 -&gt; `models/checkpoints/best_model.pth` (`84.48 MB`)
   - Validation threshold config from Notebook 04 -&gt; `outputs/evaluation/optimal_thresholds.json`
   - Optional validation Platt calibration files (`outputs/calibration/calibration_parameters.json` &amp; `calibrated_thresholds.json`) and NIH ChestX-ray14 dataset splits (`data/processed/*` &amp; `data/raw/images/*` via `data/raw/batch_download_zips.py` or NIH/Kaggle release).

3. **Pull local LLM &amp; verify environment integrity:**
   ```powershell
   ollama pull llama3.2:3b
   ollama serve
   .\.venv-1\Scripts\python.exe scripts\check_setup.py
   ```

4. **Launch Backend (`http://127.0.0.1:8000`) &amp; Frontend (`http://127.0.0.1:5173`):**
   ```powershell
   # Terminal 1 (Backend):
   .\scripts\run_backend.ps1
   # Or manually: .\.venv-1\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

   # Terminal 2 (Frontend):
   .\scripts\run_frontend.ps1            # Vite dev server
   .\scripts\run_frontend.ps1 -Preview   # Or build + serve production dist/
   # Or manually: Set-Location frontend; npm install; npm run dev
   ```
   *(Docker Note: `docker-compose.yml` was intentionally skipped because `docker` is not installed on the verification host and container GPU + Ollama passthrough could not be verified.)*

5. **Additional Reproducible Maintenance Commands:**
   ```powershell
   # Score human RAG review CSVs once reviewer annotations are populated
   .\.venv-1\Scripts\python.exe scripts\evaluate_human_rag.py --strict-validation

   # Rebuild a purely open vector index excluding legacy restricted A.D.A.M. /ency/ files
   .\.venv-1\Scripts\python.exe scripts\rebuild_knowledge_index.py --exclude-restricted

   # Re-run KB retrieval comparison benchmark across v1 -> v2 -> v3
   $env:HF_HUB_DISABLE_XET="1"; .\.venv-1\Scripts\python.exe scripts\evaluate_kb_retrieval.py

   # Reproduce validation-only Platt calibration in an isolated directory
   .\.venv-1\Scripts\python.exe scripts\run_calibration.py --out-dir outputs/calibration_repro_check
   ```

---

## 12. Automated Regression Testing &amp; Live Verification Results

Complete execution evidence and warning summaries are preserved in [`docs/FINAL_TEST_RESULTS.md`](docs/FINAL_TEST_RESULTS.md) and [`docs/INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md).

### Summary of Executed Verification Suites

| Suite / Command | Timing &amp; Currency | Outcome | Observed Counts &amp; Key Verified Behaviors |
|---|---|---|---|
| `.\.venv-1\Scripts\python.exe -m pytest -v tests` | `47.83s` (`FINAL_TEST_RESULTS.md`; re-verified) | **PASS** (exit `0`) | **`51 passed`**, `0` failed, `0` skipped, `2` third-party `DeprecationWarning` notices across all `9` modules |
| `Set-Location frontend; npm test -- --run; npm run build` | `20.93s` + `1.84s` (`FINAL_TEST_RESULTS.md`; re-verified) | **PASS** (exit `0`) | **`5 passed (5)`** Vitest UI tests + clean `37`-module Vite production bundle (`dist/`, `213.37 kB` JS) |
| `.\.venv-1\Scripts\python.exe scripts\check_setup.py` | Phase 7 &amp; post-docs | **PASS** (exit `0`) | `"status": "ok"`, `7/7` artifacts valid (`348,800` B `227`-chunk index), `8/8` packages OK, `llama3.2:3b` reachable |
| `.\.venv-1\Scripts\python.exe scripts/smoke_test.py --require-ollama` | Phase 7 live stack (`103.27s`) | **PASS** (exit `0`) | Live CUDA Uvicorn + Vite + `llama3.2:3b` on `00000076_000.png` (`Cardiomegaly 0.9191`), `Grad-CAM` &amp; `Grad-CAM++` clean hooks, `400` corrupt guard, `227`-chunk `/retrieve`, `/chat`, metformin OOS block, `/analyze` `["S1","S2","S5"]`, `0` temp leftovers |

### Breakdown of All `51` Backend Tests (`9` Modules) &amp; `5` Frontend Tests

1. [`tests/test_api.py`](tests/test_api.py) (`10/10`): `/health`, `/model-info`, `/predict` + invalid/corrupt/oversized validation (`400`/`413`/`415`), `/explain` (`Grad-CAM`), `/retrieve`, `/ask` (supported / OOS / mocked offline), `/analyze` + CORS origin headers, `/chat` + `Grad-CAM++`, degraded startup without vector index (`status="degraded"`, `503`), calibration score separation, and basename-only log privacy (`test_10_logging_privacy_no_phi_or_temp_paths_and_prompt_scope`).
2. [`tests/test_classifier.py`](tests/test_classifier.py) (`8/8`): Checkpoint loading, exact 15-class/threshold order, NB09 inference parity, missing checkpoint `ModelLoadError`, magic-byte/`<16×16`/missing/corrupt image errors, `Grad-CAM` &amp; `Grad-CAM++` hook cleanup (success + exception paths), and `transform_audit.json` parity.
3. [`tests/test_human_rag_evaluation.py`](tests/test_human_rag_evaluation.py) (`6/6`): Pending zero-label status, Precision@K &amp; Cohen's kappa math, invalid-label rejection, duplicate/missing-ID/inconsistent-indicator validation, and clean `--strict-validation` on real `v1` CSVs.
4. [`tests/test_calibration.py`](tests/test_calibration.py) (`5/5`): Val-test patient overlap blocking, synthetic logit calibration improvement, `<25` sparse fallback, JSON roundtrip, and frozen calibration invariants.
5. [`tests/test_knowledge_rebuild.py`](tests/test_knowledge_rebuild.py) (`5/5`): Non-destructive index backups, missing-URL blocking, embedding-metadata/L2-norm parity, active `v3` + `v1`/`v2`/`v3` snapshot checks, and pure `CC BY` license verification.
6. [`tests/test_pipeline_and_generation.py`](tests/test_pipeline_and_generation.py) (`5/5`): `[S#]` citation filtering, prompt-injection sanitization &amp; persona blocking, Ollama retry backoff &amp; offline/malformed fallback, and separated pipeline outputs.
7. [`tests/test_external_validation.py`](tests/test_external_validation.py) (`4/4`): `CheXpert`/`MIMIC-CXR` uncertain/`NaN` mapping, `VinDr-CXR` `Nodule/Mass` masking, DUA/lateral/overlap/16-bit readiness guards, and report scaffold generation.
8. [`tests/test_governance_and_artifacts.py`](tests/test_governance_and_artifacts.py) (`4/4`): MIT `LICENSE` + exclusions, `THIRD_PARTY_NOTICES.md` citations, `--exclude-restricted` omits all `/ency/` URLs, and `.gitignore` exclusion rules.
9. [`tests/test_retriever.py`](tests/test_retriever.py) (`4/4`): Descending similarity ranking, `source_url` provenance, empty query `400`, missing index &amp; vector dimension mismatch errors.
10. [`frontend/src/__tests__/App.test.jsx`](frontend/src/__tests__/App.test.jsx) (`5/5`): Persistent non-diagnostic safety banner &amp; offline alert, sticky composer validation (`.pdf`, `0 B`, corrupt, `&gt;15 MB`) &amp; windowing, Ollama offline + zero-retrieval chat preservation, HTTP `400` / `Grad-CAM -&gt; Grad-CAM++` toggle / OOS `/chat` refusal, and starter phantom card / `[S#]` pill highlight / Cutoff Simulator / Blend &amp; Split Wipe modes / thread switching.

---

## 13. Licensing, Data Governance, Known Limitations &amp; Future Work

### Licensing &amp; Attribution Summary ([`LICENSE`](LICENSE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md))
- **MedAgent Original Source Code &amp; Documentation:** Licensed under the **MIT License** ([`LICENSE`](LICENSE)), explicitly excluding third-party datasets, trained weights, LLM binaries, and copyrighted third-party medical texts.
- **NIH ChestX-ray14 Dataset:** Wang et al., CVPR 2017 ([arXiv:1705.02315](https://arxiv.org/abs/1705.02315)) — NIH Clinical Center attribution required; raw radiographs excluded from Git.
- **Medical Knowledge Sources:** `20` U.S. Federal Public Domain NLM MedlinePlus Health Topics (`17 U.S.C. § 105`), `2` NHLBI public-domain guides, `1` NCI PDQ summary, `7` peer-reviewed `PubMed Central` articles verified pure `CC BY 2.0` / `CC BY 4.0` (with required author/journal citations in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)), and `1` MIT educational `No Finding` note; `2` preserved starter `/ency/` files (`atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`) carry **A.D.A.M., Inc. / Ebix** restrictions (`restricted_third_party_adam_do_not_redistribute`) and are omitted cleanly in open builds via `--exclude-restricted`.
- **Models &amp; Dependencies:** Torchvision `DenseNet121` (`BSD-3-Clause`), BAAI `bge-small-en-v1.5` (`MIT`), FastEmbed (`Apache-2.0`), Meta `Llama 3.2 3B` (`Llama 3.2 Community License`, `Copyright © Meta Platforms, Inc. All Rights Reserved.`).

### Known Limitations
1. **Single-Institution Retrospective Data &amp; Label Noise:** Trained and calibrated solely on NIH ChestX-ray14 (noisy NLP-mined labels) with zero independent external hospital validation (`PENDING_AUTHORIZED_DATASET`).
2. **Coarse Attribution &amp; Exposure Sensitivity:** `Grad-CAM` / `Grad-CAM++` upsample `7×7` denseblock4 gradients and are not pixel lesion segmentations; `+25%` synthetic brightness flipped `4.60%` clean labels (`-0.0381` Micro-AUROC).
3. **Knowledge Coverage Gaps &amp; Sparse Test Classes:** `Infiltration` relies on related topics only (`related_coverage_only`); `KB-Q03` (`Consolidation`) &amp; `KB-Q16` (`Pneumothorax` synonym) missed top-5 proxy hits; `Hernia` (`34` test positives) and `Pneumonia` (`210` test positives, `0.0353` AUPRC) have unstable upper-bin reliability; removing `/ency/` via `--exclude-restricted` reduces direct depth on `Atelectasis` and `Effusion`.
4. **Human Evaluation Pending:** `0 / 170` relevance and `0 / 190` grounding rows have human confirmation (`pending_human_review`).

### Pending Human-Owner Tasks &amp; Future Research Directions
1. **Human RAG Review ([`docs/HUMAN_RAG_REVIEW_GUIDE.md`](docs/HUMAN_RAG_REVIEW_GUIDE.md)):** Populate `evaluation/human_review/` CSVs and run `scripts/evaluate_human_rag.py --strict-validation`.
2. **Owner Demo Recording ([`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)):** Record the 5–8 minute 10-part demonstration video against local `http://127.0.0.1:5173/`.
3. **Authorized Multi-Center Validation ([`docs/EXTERNAL_VALIDATION_GUIDE.md`](docs/EXTERNAL_VALIDATION_GUIDE.md)):** Acquire DUA-authorized external data (`CheXpert`, `MIMIC-CXR`, `VinDr-CXR`, `PadChest`) and evaluate the frozen model without test tuning.
4. **Technical Roadmap Extensions:** Hybrid BM25 + dense vector search to fix `KB-Q03` / `KB-Q16` synonym misses, open educational authoring for `Infiltration`/`Atelectasis`/`Effusion` to retire legacy `/ency/` files by default, and focal/multi-center recalibration for rare classes.

---

<p align="center">
  <strong>MedAgent — Explainable. Evidence-Grounded. Research-Driven.</strong>
</p>
