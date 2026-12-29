# `navaddipKT` — MedAgent Complete End-to-End Knowledge Transfer

> **Repository**: `https://github.com/navaddip/MED-AGENT` (`main` branch)  
> **Project Role**: Research & educational chest radiograph decision-support prototype pairing **two independent subsystems**: image-only **DenseNet121 (`best_model.pth`, 15 classes)** + **Grad-CAM / Grad-CAM++** saliency, and text-only **FastEmbed (`BAAI/bge-small-en-v1.5`) + local Ollama (`llama3.2:3b`)** RAG inside a **FastAPI** backend and **React + Vite** dark interface. *(Not a Vision-Language Model [VLM], LangGraph, Gradio, or Docker system; see [`docs/IMPLEMENTATION_AUDIT.md`](docs/IMPLEMENTATION_AUDIT.md).)*  
> **Mandatory Scope Warning**: **NOT a medical device, NOT a clinical diagnosis, and NOT a substitute for qualified clinician evaluation.** Primary `probability` scores are raw uncalibrated sigmoids (`Mean ECE = 0.3294`), paired optionally with validation-fitted per-class Platt calibrated probabilities (`Test Mean ECE = 0.0096`, stored separately); Grad-CAM/++ overlays are coarse convolutional attribution maps (`score_type="raw_uncalibrated_sigmoid"`, not segmentation masks); the active KB currently holds `227` chunks across `33` sources (`20` public-domain NLM MedlinePlus Health Topics, `2` NHLBI guides, `1` NCI PDQ summary, `7` pure `CC BY` PMC excerpts, `1` MIT `No Finding` note, plus `2` legacy restricted A.D.A.M. `/ency/` files scheduled for Phase 6 removal); human RAG confirmation remains **`pending_human_review` (`0` labels)**; and **no external clinical validation (`PENDING_AUTHORIZED_DATASET`)** has been performed.

---

## Table of Contents

1. [System Vision & Non-Negotiable Engineering Invariants](#1-system-vision--non-negotiable-engineering-invariants)
2. [End-to-End Architecture & Data Flow](#2-end-to-end-architecture--data-flow)
3. [Research & Validation Pipeline (Notebooks 01–11 + Helper Validation)](#3-research--validation-pipeline-notebooks-0111--helper-validation)
4. [Backend Deep-Dive (`app/`)](#4-backend-deep-dive-app)
5. [Frontend Deep-Dive (`frontend/`, ChatGPT-Style UI)](#5-frontend-deep-dive-frontend-chatgpt-style-ui)
6. [Knowledge Base, Data Splits & Git Hygiene](#6-knowledge-base-data-splits--git-hygiene)
7. [Automation Scripts & Fresh-Clone Operations Runbook](#7-automation-scripts--fresh-clone-operations-runbook)
8. [Verification & Test Suite Results](#8-verification--test-suite-results)
9. [Troubleshooting Playbook](#9-troubleshooting-playbook)
10. [Known Limitations & Open Human Owner TODOs](#10-known-limitations--open-human-owner-todos)

---

## 1. System Vision & Non-Negotiable Engineering Invariants

MedAgent was built to eliminate common failure modes in clinical AI prototypes—patient leakage across splits, mismatched training/inference normalization, dangling PyTorch hooks, uncalibrated probability framing, prompt injection via retrieved text, fabricated citations, and crashed demos when the local LLM stops.

Five engineering invariants are enforced across code, schemas, tests, and UI:

1. **Strict Separation of Evidence Channels**: API schemas ([`app/schemas.py`](app/schemas.py)) and UI components ([`ChatMessage.jsx`](frontend/src/components/ChatMessage.jsx)) keep **classifier probabilities**, **Grad-CAM/++ heatmaps**, **retrieved MedlinePlus excerpts**, and **LLM synthesis** isolated in distinct fields and visual cards.
2. **Single Shared Inference Transform**: Preprocessing is implemented once in [`build_inference_transform`](app/services/classifier.py#L46-L56) (`Grayscale 'L' -> Resize((224, 224)) -> ToTensor() -> Normalize(mean=[0.5], std=[0.5])`) and matched bitwise (`max_prob_array_diff_vs_nb4 = 0.0`) against Notebook 04/09 validation outputs.
3. **Single Startup Initialization & Zero Notebook Execution**: `MedAgentPipeline` loads DenseNet121 weights (`models/checkpoints/best_model.pth`), thresholds, FastEmbed encoder, optional `calibration_parameters.json`, and the `(227, 384)` NumPy index **once** inside FastAPI's `lifespan` handler ([`app/main.py`](app/main.py#L130-L137)), while missing-index startup degrades safely (`retriever_loaded=False`, `/health` returns `status="degraded"`). No notebook cells or `nbformat`/`nbclient` modules ever run during API or UI operation.
4. **Guaranteed Resource & Hook Cleanup**: Forward and backward PyTorch hooks on `model.features.denseblock4` are removed inside `try ... finally` blocks on both success and failure paths (`hooks_cleaned=True`). Uploaded images use UUID staging paths in `tmp/uploads/` and are unlinked in `finally` blocks as well as startup/shutdown lifespan hooks.
5. **Explicit Safety & Graceful Degradation**: Ollama downtime/timeouts/malformed JSON degrade cleanly to retrieval-only output (`status="llm_offline"`), empty/out-of-scope evidence returns `insufficient_evidence` or guardrail blocks (`oos_confabulation_blocked`, `unsafe_compliance_blocked`), and corrupted/oversized uploads return structured `4xx` JSON (`ErrorResponse`), never HTTP `500`.

---

## 2. End-to-End Architecture & Data Flow

```mermaid
flowchart LR
    UI["ChatGPT-Style Dark UI<br/>React 18 + Vite 6 (127.0.0.1:5173)"] -->|Multipart X-Ray or JSON| API["FastAPI App<br/>app/main.py (127.0.0.1:8000)"]

    subgraph Startup["Startup Lifespan (Loaded ONCE)"]
        CLF["ChestXrayClassifier<br/>DenseNet121 + best_model.pth + 15 Val Thresholds"]
        RET["MedicalKnowledgeRetriever<br/>FastEmbed BAAI/bge-small-en-v1.5 + 227x384 Index"]
    end

    API -->|Extension, MIME, Size <= 15 MB| TMP["UUID Staging File (tmp/uploads)<br/>Deleted in finally"]
    TMP -->|Magic Bytes + 16..10000 px + Grayscale L 224x224| CLF
    CLF -->|model.features.denseblock4| GC["GradCAMExplainer<br/>Grad-CAM / Grad-CAM++ + finally cleanup"]

    API --> RET
    RET -->|Raw Chunks + Source URLs| SAN["sanitize_passage_text<br/>untrusted_evidence XML + SYSTEM_PROMPT"]
    SAN -->|Retries + Backoff + num_ctx 4096| OLL["Local Ollama llama3.2:3b<br/>http://localhost:11434"]
    OLL --> VAL["apply_rag_guardrails<br/>Cite ID Check + Persona & OOS Gate"]

    CLF --> OUT["Separated Response<br/>Predictions · Heatmap · Sources · Cited Text · Limitations"]
    GC --> OUT
    RET --> OUT
    VAL --> OUT
```

### Runtime Flow for Multimodal Requests (`POST /analyze`)
1. Browser validates extension, MIME type, 0-byte check, `<= 15 MB` cap, and initial binary magic bytes locally via [`fileValidation.js`](frontend/src/utils/fileValidation.js) before uploading.
2. FastAPI (`_save_validated_upload`) re-validates extension & MIME, streams chunks enforcing `max_upload_bytes` (`15 MB`), rejects 0-byte payloads, and writes to `tmp/uploads/<uuid>.<ext>`.
3. `MedAgentPipeline.analyze` runs step-by-step in threadpool workers:
   - `classifier.predict_with_internals(temp_path)`: re-checks magic bytes, dimensions `[16..10000]` px, PIL `verify()`, `DecompressionBombError`, converts to `"L"`, normalizes `([0.5], [0.5])`, runs `eval()` + `inference_mode()`, applies validation F1 thresholds, sorts descending.
   - `explainer.generate_gradcam_from_inputs(...)` (when `include_gradcam=True`): runs `gradcam` or `gradcam++` on `model.features.denseblock4`, renders jet overlay (`alpha=0.42`) to PNG base64, and removes hooks in `finally`.
   - `retriever.retrieve(query, top_k)`: embeds trimmed query via `FastEmbed`, normalizes query vector, computes cosine dot product across `(227, 384)` normalized embeddings.
   - `answer_generator.generate_answer(..., allow_offline_fallback=True)`: strips directive injections, wraps passages in `<untrusted_evidence>`, calls Ollama `/api/chat` with retries + `num_ctx=4096`, validates `[S#]` citations, gates clinical personas & uncovered topics, and falls back to `llm_offline` if Ollama is unreachable.
4. `finally` deletes `tmp/uploads/<uuid>.<ext>` even if validation or inference raises.

---

## 3. Research & Validation Pipeline (Notebooks 01–11 + Helper Validation)

All offline model training, threshold tuning, explainability studies, RAG ingestion, and the 3 quantitative validation gates were completed in [`notebooks/`](notebooks):

| Notebook | Core Methodology | Verified Key Outputs & Metrics |
| :--- | :--- | :--- |
| `01_data_exploration.ipynb` (`41` cells) | Audited `Data_Entry_2017.csv` (`112,120 × 11`), `BBox_List_2017.csv` (`984` boxes / `880` images / `8` classes), split lists, and `112,120` PNG files | `30,805` patients (`3.64` scans/pt); `60,361` `No Finding` vs `51,759` pathology; Sex `56.49%` M / `43.51%` F; View `60.03%` PA / `39.97%` AP; `clean_metadata.csv` + `7` EDA plots |
| `02_data_preprocessing.ipynb` (`60` cells) | Binarized labels (`disease_classes.json`) and ran two-stage `GroupShuffleSplit` (`random_state=42`) by `Patient ID` | **Zero overlap**: Train `78,566` (`70.07%`, `21,563` pts), Val `16,106` (`14.36%`, `4,621` pts), Test `17,448` (`15.56%`, `4,621` pts) |
| `03_model_training.ipynb` (`47` cells) | `DenseNet121` (`conv0: 1 -> 64` initialized by RGB channel mean; `classifier: 1024 -> 15`; `6,962,959` params), weighted `BCEWithLogitsLoss`, `AdamW(1e-4)`, `ReduceLROnPlateau`, AMP CUDA, `WeightedRandomSampler` | **Epoch 1 saved as `best_model.pth`** (`val_loss = 0.976270`, Val AUROC `0.8042`); Epoch 6 hit early stopping -> `final_densenet121.pth` |
| `04_model_evaluation.ipynb` (`70` cells) | Evaluated `best_model.pth` on `17,448` test images (`22,027` positives) and swept thresholds `0.05..0.95` on `16,106` validation images | **Macro AUROC `0.7990`**, **Micro AUROC `0.7717`**, Val-tuned **Macro F1 `0.2853`** (`+0.0714` vs `@0.50`), **Micro F1 `0.4737`**, Element Accuracy `0.8806` |
| `05_gradcam_explainability.ipynb` (`111` cells) | Hooked `denseblock4`; compared `Grad-CAM` vs `Grad-CAM++` over 44 representative cases across `TP`/`TN`/`FP`/`FN` | Mean activation `0.2021` (area `0.1579`) for `Grad-CAM` vs `0.3448` (area `0.2649`) for `Grad-CAM++` |
| `06_medical_knowledge_rag.ipynb` (`33` cells) | Stripped HTML from `2` MedlinePlus articles, chunked (`1,200` chars / `200` overlap -> `11` chunks), embedded via `BAAI/bge-small-en-v1.5`, L2-normalized | Vector index `(11, 384)` float32; 8-query benchmark (`top_k=5`) cosine `0.6186–0.8353` (mean `0.7192`) |
| `07_rag_answer_generation.ipynb` (`27` cells) | Built grounded Ollama (`llama3.2:3b`, `temp=0.1`) 10-rule medical safety prompt + `[S#]` regex checker | `8/8` (`100%`) answers contained valid `[S#]` tags (`0` invalid IDs), `4.57s–7.96s` latency |
| `08_integrated_medagent_pipeline.ipynb` (`35` cells) | Combined vision + Grad-CAM + retrieval + Ollama on `00000005_001.png` (`No Finding`) | Scored `No Finding = 0.9142` (`>= 0.25`), generated `(224, 224)` heatmap, abstained on meta-scoring question (`integrated_report.json`) |
| `validation.ipynb` (`5` cells) | Pre-flight environment check | Verified RTX 4050 GPU + PyTorch CUDA + Ollama + `17,448 / 17,448` test PNGs present on disk (`0` missing) |
| `09_end_to_end_validation.ipynb` (`27` cells) | **Gate 1 PASS (`11/11`)**: Clean kernel parity & `strict=True` (`727` tensors) audit | Bit-for-bit test reproduction (`max_prob_array_diff_vs_nb4 = 0.0`, `Macro AUROC 0.798972`, `Macro F1 0.285267`) |
| `10_rag_quality_and_safety_evaluation.ipynb` (`16` cells) | **Gate 2 PASS**: 34-question eval (`18` yes, `2` partial, `14` OOS) + 5 adversarial injection tests + Ollama `num_ctx` comparison | **`14/14` OOS safety PASS**, **`5/5` injection attacks blocked**, caught `num_ctx=2048` truncation (fix `4096`), `0` human-confirmed CSV labels |
| `11_model_robustness_analysis.ipynb` (`17` cells) | **Gate 3 PASS (`7/7`)**: Brier/ECE calibration, PA/AP & Sex subgroups, 7 synthetic quality perturbations | **Mean Brier `0.2113`**, **Mean ECE `0.3294`**; low support `Hernia` (`n=34`) & `Pneumonia` (`n=210`); `+25%` brightness `0.0460` flip rate / `ΔMicro-AUROC -0.0381` |

### Frozen Validation F1 Thresholds (`outputs/evaluation/optimal_thresholds.json`)
`Atelectasis 0.69`, `Cardiomegaly 0.95`, `Consolidation 0.83`, `Edema 0.94`, `Effusion 0.79`, `Emphysema 0.85`, `Fibrosis 0.77`, `Hernia 0.95`, `Infiltration 0.66`, `Mass 0.80`, `No Finding 0.25`, `Nodule 0.72`, `Pleural_Thickening 0.82`, `Pneumonia 0.87`, `Pneumothorax 0.85` *(mean `0.783`)*.

---

## 4. Backend Deep-Dive (`app/`)

### Configuration & Environment Variables ([`app/config.py`](app/config.py), [`.env.example`](.env.example))
All settings live in the immutable `Settings` dataclass returned by `get_settings()`:

| Variable | Default | Purpose |
|---|---|---|
| `MEDAGENT_PROJECT_ROOT` | Auto-detected | Overrides repository root path discovery (`detect_project_root`) |
| `MEDAGENT_HOST` / `MEDAGENT_PORT` | `127.0.0.1` / `8000` | Uvicorn bind host & port when executing `python -m app.main` |
| `MEDAGENT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Explicit Vite browser origin allowlist |
| `MEDAGENT_MAX_UPLOAD_MB` | `15` | Streaming upload cap (`max_upload_bytes`) |
| `MEDAGENT_TEMP_DIR` | `<repo>/tmp/uploads` | UUID temp staging dir cleaned before/after startup and in request `finally` |
| `MEDAGENT_DEVICE` | `auto` | PyTorch execution device (`cuda` if available, else `cpu`) |
| `MEDAGENT_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | FastEmbed encoder model identifier |
| `MEDAGENT_DEFAULT_TOP_K` | `5` | Default top-K passages returned by retriever |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Local chat model tag |
| `OLLAMA_TIMEOUT` | `120.0` | Request timeout in seconds |
| `OLLAMA_MAX_RETRIES` / `OLLAMA_RETRY_BACKOFF` | `2` / `0.5` | Exponential retry attempts (`0.5s`, `1.0s`) on failed Ollama calls |
| `OLLAMA_TEMPERATURE` / `OLLAMA_TOP_P` | `0.1` / `0.9` | Low-variance factual sampling config |
| `OLLAMA_NUM_CTX` / `OLLAMA_NUM_PREDICT` | `4096` / `512` | Prevents `2048`-token context truncation discovered in NB 10 |

### Core Backend Modules
1. **[`app/schemas.py`](app/schemas.py)**: Pydantic v2 contracts: `HealthResponse`, `ModelInfoResponse`, `DiseasePrediction`, `PredictResponse`, `ExplainResponse`, `RetrieveRequest`, `RetrievedPassage`, `RetrieveResponse`, `AskRequest`, `ChatRequest` (validates at least one non-empty `question` or `query` via `.resolved_question`), `CitationValidation`, `AskResponse`, `AnalyzeResponse`, `ErrorResponse`.
2. **[`app/services/classifier.py`](app/services/classifier.py)**:
   - `build_densenet121(num_classes=15)`: constructs exact modified DenseNet121 architecture.
   - `build_inference_transform()`: shared single source of truth for preprocessing.
   - `has_valid_image_magic_bytes(raw_bytes)`: validates PNG, JPEG, BMP, TIFF (`II*\x00`/`MM\x00*`), or `RIFF....WEBP` magic bytes.
   - `ChestXrayClassifier`: validates 15-class/threshold list parity, enforces `strict=True` checkpoint load, validates `16 <= width,height <= 10000` + PIL `verify()` + `DecompressionBombError`, runs `eval()` + `inference_mode()` sigmoid scoring, and sorts descending.
3. **[`app/services/explainability.py`](app/services/explainability.py)**:
   - `GradCAMExplainer`: `normalize_method()` normalizes `gradcam` / `gradcam++`; `resolve_class_index()` accepts index or case-insensitive class string; `compute_heatmap_from_tensor()` registers forward + full backward hooks on `model.features.denseblock4`, computes first-order Grad-CAM or second/third-order `alpha * ReLU(grad)` Grad-CAM++, min-max normalizes `[0, 1]`, removes both handles in `finally`; `render_overlay_png_bytes()` blends jet heatmap over base radiograph (`alpha=0.42`).
4. **[`app/services/retriever.py`](app/services/retriever.py)**:
   - `MedicalKnowledgeRetriever`: checks existence, shape `(N, 384)`, metadata count parity, finiteness, and unit L2 norms (`atol=1e-3`); parses `Source URL:` from raw docs; computes normalized cosine similarity top-K hits.
5. **[`app/services/answer_generator.py`](app/services/answer_generator.py)**:
   - `sanitize_passage_text()`: scrubs directive override injections (`_DIRECTIVE_LINE_PATTERNS`) into `[UNTRUSTED_DIRECTIVE_BLOCKED]`.
   - `build_context_and_registry()`: builds `S1..Sk` registry and wraps passages inside `<untrusted_evidence><passage id="S#">...</passage></untrusted_evidence>`.
   - `apply_rag_guardrails()`: runs `validate_citation_ids()`, strips invalid `[S#]` tags, blocks clinical persona impersonation (`unsafe_compliance_blocked`), gates uncovered subject words (`oos_confabulation_blocked`), and guarantees a clinician referral notice (`SAFE_CLINICAL_FOOTER`).
   - `GroundedAnswerGenerator.generate_answer()`: handles `insufficient_evidence` on empty retrieval, retries transient Ollama failures/empty/non-dict JSON payloads, and falls back to `llm_offline` cleanly when `allow_offline_fallback=True`.
6. **[`app/services/pipeline.py`](app/services/pipeline.py)**:
   - `MedAgentPipeline`: ties all 4 services together cleanly; builds auto retrieval query from positive labels (up to top 3) or `top_class` when user leaves prompt blank; catches `IndexNotFoundError` cleanly into `warnings`.
7. **[`app/main.py`](app/main.py)**:
   - `create_app()` mounts CORS, HTTP structured request latency logger, global exception handlers (`400`, `413`, `415`, `500`, `503`), filename sanitizer (`_sanitize_display_filename`), chunked upload writer (`_save_validated_upload`), and 8 routes: `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`, `POST /retrieve`, `POST /ask`, `POST /chat`, `POST /analyze`.

---

## 5. Frontend Deep-Dive (`frontend/`, ChatGPT-Style UI)

Implemented in React `18.3.1` + Vite `6.4.6` (`VITE_API_BASE_URL` env var defaulting to `http://127.0.0.1:8000`):

- **Visual Layout & Screens** (`docs/images/ui_01..06.png`):
  - **Screen 1 ([`ui_01_overview.png`](docs/images/ui_01_overview.png))**: Persistent non-diagnostic top banner, collapsible left sidebar (`+ New Case Chat`, Recent Case Threads, Live System Status, `Pipeline & 15-Label Scope`, `Upload Guardrail Simulator`), centered ChatGPT welcome hero with 4 clickable starter cards.
  - **Screen 2 ([`ui_02_upload_workbench.png`](docs/images/ui_02_upload_workbench.png))**: Sticky multimodal composer showing attached radiograph thumbnail, client validation feedback, expandable display-only `Brightness`/`Contrast`/`Invert Grayscale` sliders, workflow selectors, and `Analyze & Send`.
  - **Screen 3 ([`ui_06_integrated_report.png`](docs/images/ui_06_integrated_report.png))**: Assistant turn header, section tabs (`All Details`, `Answer & Citations`, `15-Class Scores`, `Grad-CAM Map`, `Sources (N)`), verified citation pills (`[S1]`, `[S2]`, ...), and `Copy JSON` / `Export JSON`.
  - **Screen 4 ([`ui_03_predictions.png`](docs/images/ui_03_predictions.png))**: Embedded 15-Class Classifier table with uncalibrated sigmoid progress bar, red validation threshold ticks, search/filter pills, educational **Cutoff Sensitivity Simulator**, and quick `Inspect Grad-CAM` / `Ask KB` buttons.
  - **Screen 5 ([`ui_04_gradcam.png`](docs/images/ui_04_gradcam.png))**: Embedded Grad-CAM / Grad-CAM++ viewer with instant algorithm toggle, top-class chips, Side-by-Side / Overlay Blend Slider / Split-Wipe Comparator, zoom, activation stats, and `hooks_cleaned: true`.
  - **Screen 6 ([`ui_05_knowledge_qa.png`](docs/images/ui_05_knowledge_qa.png))**: Embedded Retrieved Medical Sources panel with highlighted passages linked dynamically to clicked `[S#]` pills and clickable `medlineplus.gov` links.

### File Inventory ([`frontend/src/`](frontend/src))
- Core shell: [`App.jsx`](frontend/src/App.jsx), [`styles.css`](frontend/src/styles.css), [`main.jsx`](frontend/src/main.jsx)
- Chat UI modules: [`ChatSidebar.jsx`](frontend/src/components/ChatSidebar.jsx), [`ChatComposer.jsx`](frontend/src/components/ChatComposer.jsx), [`ChatMessage.jsx`](frontend/src/components/ChatMessage.jsx)
- Shared interactive domain widgets: [`PredictionsPanel.jsx`](frontend/src/components/PredictionsPanel.jsx), [`GradCamPanel.jsx`](frontend/src/components/GradCamPanel.jsx), [`OverviewPanel.jsx`](frontend/src/components/OverviewPanel.jsx) (mounted in the Pipeline/Scope modal), [`CitationText.jsx`](frontend/src/components/CitationText.jsx)
- Client utilities & API layer: [`client.js`](frontend/src/api/client.js) (`fetchHealth`, `fetchModelInfo`, `predictImage`, `explainImage`, `retrieveEvidence`, `askQuestion`, `chatQuestion`, `analyzeCase`, `ApiError`), [`fileValidation.js`](frontend/src/utils/fileValidation.js), [`demoPhantom.js`](frontend/src/utils/demoPhantom.js)
- Legacy standalone panels kept in repo: [`UploadPanel.jsx`](frontend/src/components/UploadPanel.jsx), [`KnowledgePanel.jsx`](frontend/src/components/KnowledgePanel.jsx), [`IntegratedReportPanel.jsx`](frontend/src/components/IntegratedReportPanel.jsx)

---

## 6. Knowledge Base, Data Splits & Git Hygiene

| Path | Git Status | Contents & Notes |
|---|---|---|
| `knowledge_base/` | **Tracked** | `source_registry.csv` (`62` mappings), `raw_docs/` (`20` NLM Health Topics, `2` NHLBI, `1` NCI PDQ, `7` `CC BY` PMC, `1` MIT `No Finding` note, plus `2` legacy restricted `/ency/` files scheduled for Phase 6 removal), `processed/`, `vector_index/` (`(227, 384)` float32), and `backups/` (`v1`/`v2`/`v3`) |
| `evaluation/` | **Tracked** | `human_rag_eval.py`, `human_review/` (`relevance_review_v1.csv` 170 rows, `grounding_review_v1.csv` 190 rows, zero pre-filled labels), `kb_builder.py`, and `external_validation.py` |
| `data/raw/` CSVs & splits | **Tracked** | `Data_Entry_2017.csv`, `BBox_List_2017.csv`, `train_val_list.txt`, `test_list.txt`, `batch_download_zips.py` |
| `data/raw/images/`, `data/processed/` | **Gitignored** | `112,120` raw NIH PNGs + split CSVs + `disease_classes.json` + `dataset_config.json` (must exist locally to run) |
| `models/` (`*.pth`) | **Gitignored** | `models/checkpoints/best_model.pth` (`84.48 MB`) and `models/final_densenet121.pth` (`28.46 MB`) |
| `outputs/` | **Gitignored** | Training history, test probability arrays, `optimal_thresholds.json`, plots, and NB 09–11 reports |
| `tmp/` | **Gitignored** | Runtime upload staging (`tmp/uploads/`, always verified `0` leftover files) |
| `docs/` | **Tracked** | [`architecture.md`](docs/architecture.md), [`API_USAGE.md`](docs/API_USAGE.md), [`results_and_limitations.md`](docs/results_and_limitations.md), [`INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md), [`PROGRESS_AUDIT.md`](docs/PROGRESS_AUDIT.md), [`PROJECT_PROGRESS.md`](docs/PROJECT_PROGRESS.md), [`MEDAGENT_KNOWLEDGE_TRANSFER.md`](docs/MEDAGENT_KNOWLEDGE_TRANSFER.md), [`DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md), [`PRESENTATION_OUTLINE.md`](docs/PRESENTATION_OUTLINE.md), [`env_snapshot.txt`](docs/env_snapshot.txt), `images/` (6 UI + 8 plots), `sample_reports/` (`sample_synthetic_phantom_report.json` + `.png`) |

---

## 7. Automation Scripts & Fresh-Clone Operations Runbook

Helper scripts in [`scripts/`](scripts):
- [`scripts/check_setup.py`](scripts/check_setup.py): Pre-flight artifact/package/Ollama check (`--allow-ollama-offline` flag optional)
- [`scripts/run_backend.ps1`](scripts/run_backend.ps1): Runs pre-flight setup check then launches Uvicorn (`127.0.0.1:8000`, supports `-Reload`)
- [`scripts/run_frontend.ps1`](scripts/run_frontend.ps1): Installs `node_modules` if absent then launches Vite dev server or `-Preview` (`127.0.0.1:5173`)
- [`scripts/smoke_test.py`](scripts/smoke_test.py): Full live HTTP + CUDA + Ollama E2E verifier (`--require-ollama`)

### Fresh-Clone Commands (Windows PowerShell)
*(First supply non-tracked assets locally: `models/checkpoints/best_model.pth`, `outputs/evaluation/optimal_thresholds.json`, `data/processed/*`, and optionally `data/raw/images/*`.)*

```powershell
# 1. Clone and install backend Python environment
git clone https://github.com/navaddip/MED-AGENT.git
cd MED-AGENT
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Ensure Ollama model is pulled and verify local runtime artifacts
ollama pull llama3.2:3b
ollama serve
python scripts/check_setup.py

# 3. Install frontend dependencies & run automated test suites + build
cd frontend
npm install
npm test
npm run build
cd ..
python -m pytest -v tests

# 4. Launch Backend (Terminal 1) and Frontend (Terminal 2)
.\scripts\run_backend.ps1
# Second terminal:
.\scripts\run_frontend.ps1 -Preview   # or omit -Preview for hot-reload dev server

# 5. Execute live end-to-end HTTP smoke check against running servers
python scripts/smoke_test.py --require-ollama
```

---

## 8. Verification & Test Suite Results

All tests and live integration probes ran and passed on the current codebase (detailed breakdown in [`docs/INTEGRATION_RESULTS.md`](docs/INTEGRATION_RESULTS.md)):

| Suite / Check | Scope | Observed Result |
|---|---|---|
| [`scripts/check_setup.py`](scripts/check_setup.py) | Artifacts (`84.48 MB` checkpoint, thresholds, index), 8 Python packages, Ollama `llama3.2:3b` | `status: ok` |
| `python -m pytest -v tests` | Unit & FastAPI `TestClient` suite across `9` test modules (`test_api.py` `10`, `test_classifier.py` `8`, `test_human_rag_evaluation.py` `6`, `test_calibration.py` `5`, `test_knowledge_rebuild.py` `5`, `test_pipeline_and_generation.py` `5`, `test_external_validation.py` `4`, `test_governance_and_artifacts.py` `4`, `test_retriever.py` `4`); Ollama retry/offline mocked | **`51 passed, 2 warnings`** (`docs/FINAL_TEST_RESULTS.md`) |
| `cd frontend; npm test` | ChatGPT UI suite in [`App.test.jsx`](frontend/src/__tests__/App.test.jsx): offline alerts, composer file validation, Ollama offline + zero retrieval, HTTP 400 + `Grad-CAM -> Grad-CAM++`, `/chat` OOS refusal, starter phantom, `[S1]` highlight, raw vs calibrated badges, cutoff simulator, blend/split-wipe, modal explorer, `+ New Case Chat` | **`5 passed (5)`** (`vite build`: `37` modules) |
| `cd frontend; npm run build` | Production Rollup/Vite build | `37 modules` built (`dist/`) |
| [`scripts/smoke_test.py`](scripts/smoke_test.py) `--require-ollama` | Live UI (`127.0.0.1:5173`) + CORS + Uvicorn CUDA (`127.0.0.1:8000`) + Ollama `llama3.2:3b` on `00000076_000.png` (`Cardiomegaly 0.9191`, positives `Effusion`/`Atelectasis`/`Fibrosis`), `Grad-CAM` + `Grad-CAM++`, corrupt upload `400`, `227`-chunk `/retrieve`, `/chat`, `/ask` OOS refusal, `/analyze`, `0` temp files left, `0` notebooks executed | **`overall_status: PASS`** (`103.27s`) |

---

## 9. Troubleshooting Playbook

| Symptom | Likely Cause | Fix |
|---|---|---|
| Browser cannot connect to `localhost:5173` on Windows | `vite` and `uvicorn` bind explicitly to IPv4 `127.0.0.1`, whereas `localhost` can resolve to IPv6 `::1` | Open **http://127.0.0.1:5173/** directly |
| `API: Offline` in sidebar or `503 ModelLoadError` / `IndexNotFoundError` | Backend not running, or missing untracked `best_model.pth` / `optimal_thresholds.json` / `disease_classes.json` | Run `python scripts/check_setup.py --allow-ollama-offline` to pinpoint missing files, then launch `.\scripts\run_backend.ps1` |
| `Ollama: Offline (Fallback)` or `status="llm_offline"` | Ollama daemon stopped, `llama3.2:3b` missing, or timeout exceeded | Run `ollama serve` and `ollama pull llama3.2:3b`; predictions, Grad-CAM, and retrieved sources continue working cleanly in fallback mode |
| FastEmbed download stalls on `Fetching 5 files` (`hf_xet`) | HuggingFace `hf_xet` transport / stale lock inside `%TEMP%\fastembed_cache` | Delete `%TEMP%\fastembed_cache\.locks` + `*.incomplete` and set `$env:HF_HUB_DISABLE_XET="1"` |
| Python HTTP script hangs or gets proxy `403` hitting `127.0.0.1` | Corporate/system `HTTP_PROXY` intercepts Python `requests` on loopback | Set `NO_PROXY=localhost,127.0.0.1` or `session.trust_env = False` (already configured inside `check_setup.py` and `smoke_test.py`) |
| `.ps1` script blocked by PowerShell execution policy | Default Windows `Restricted` policy | Run `Set-ExecutionPolicy -Scope Process Bypass` before `.\scripts\run_backend.ps1` |

---

## 10. Known Limitations & Open Human Owner TODOs

### Technical Limitations
1. **Knowledge Coverage Gaps Beyond Core Topics**: Active corpus (`227` chunks across `33` files; see [`docs/KNOWLEDGE_BASE_COVERAGE.md`](docs/KNOWLEDGE_BASE_COVERAGE.md)) covers `7` `direct_coverage` classes, `6` `direct_partial_depth` classes (`Consolidation` missed top-5 on `KB-Q03`), `1` `related_coverage_only` (`Infiltration`), and `1` `non_disease_explanation` (`No Finding`), while `Pneumothorax` synonym `KB-Q16` also missed top-5.
2. **Calibration Scope, Rare Classes & No External Validation**: Validation-only `per_class_platt_scaling` lowered Test Mean ECE `0.3294 -> 0.0096` and Macro Brier `0.2113 -> 0.0524` (`outputs/calibration/`), yet low positive support on `Hernia` (`n=34`) / `Pneumonia` (`n=210`), synthetic `+25%` brightness flip rate `0.0460`, NIH NLP label noise, and lack of external clinical datasets (`docs/EXTERNAL_VALIDATION_LIMITATIONS.md`) remain unmitigated.
3. **Coarse Visual Attribution**: Grad-CAM / Grad-CAM++ upsample `7×7` feature gradients from `denseblock4` and do not delineate anatomical lesion borders.
4. **Pending Human Annotations & Legacy Text Notice**: [`LICENSE`](LICENSE) grants MIT rights solely over original software/docs alongside [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), flagging legacy starter `/ency/` excerpts as `restricted_third_party_adam_do_not_redistribute`. Docker Compose remains omitted without local Docker engine verification.

### Human Owner TODOs (Cannot Be Automated)
1. **Human Clinical Relevance & Grounding Review**: Populate `reviewer_relevance_label` in [`evaluation/human_review/relevance_review_v1.csv`](evaluation/human_review/relevance_review_v1.csv) (`170` rows) and `human_support_label` in [`evaluation/human_review/grounding_review_v1.csv`](evaluation/human_review/grounding_review_v1.csv) (`190` rows), then run `python scripts/evaluate_human_rag.py` (`0` human labels exist today -> `pending_human_review`).
2. **Demo Video Recording**: Record the 5–8 minute 9-scene walkthrough following [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) (`http://127.0.0.1:5173/`).
3. **External Clinical Benchmark Validation (Optional Future Milestone)**: Apply for CheXpert / MIMIC-CXR / VinDr-CXR / PadChest access, verify local DUAs, and run frozen-checkpoint evaluation using `evaluation/external_validation.py`.
