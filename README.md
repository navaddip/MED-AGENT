# MedAgent — Explainable Chest Radiograph Screening & Evidence-Grounded Medical RAG

<p align="center">
  <strong>Multimodal Medical Imaging Research Prototype Combining DenseNet121, Grad-CAM Attribution, FastEmbed Cosine Retrieval, Local Ollama Synthesis, FastAPI, and an Interactive React + Vite Workstation</strong>
</p>

> [!CAUTION]
> **Research & Educational Prototype Only — NOT a Medical Device.**
> MedAgent does **not** perform clinical diagnosis, prescribe treatments, or localize confirmed pathology. Model probabilities are **uncalibrated** (`Mean ECE = 0.3294`), Grad-CAM overlays are coarse gradient attribution maps rather than lesion segmentation masks, and the starter RAG knowledge base contains **only 2 MedlinePlus articles** (*Atelectasis* and *Pleural Effusion*; 11 chunks). Raw NIH chest X-ray images and trained model checkpoints are excluded from Git tracking to respect upstream dataset licensing and size limits.

---

## Table of Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Live Interactive Web Application Screenshots](#2-live-interactive-web-application-screenshots)
3. [Dataset, Preprocessing & Split Integrity](#3-dataset-preprocessing--split-integrity)
4. [DenseNet121 Classification & Reproducibility Results](#4-densenet121-classification--reproducibility-results)
5. [Per-Disease Metrics, Calibration & Synthetic Stress Testing](#5-per-disease-metrics-calibration--synthetic-stress-testing)
6. [Explainable AI (Grad-CAM) & Boundaries](#6-explainable-ai-grad-cam--boundaries)
7. [Medical RAG Quality, Grounding & Safety Evaluation](#7-medical-rag-quality-grounding--safety-evaluation)
8. [FastAPI Backend & Security Controls](#8-fastapi-backend--security-controls)
9. [Notebook Pipeline (Notebooks 01–11)](#9-notebook-pipeline-notebooks-0111)
10. [Repository Structure](#10-repository-structure)
11. [Installation & Running Locally](#11-installation--running-locally)
12. [Automated Test Verification](#12-automated-test-verification)
13. [Licensing, Privacy & Known Limitations](#13-licensing-privacy--known-limitations)

---

## 1. Overview & Architecture

Traditional chest X-ray classifiers return raw probabilities or binary threshold flags without explaining spatial feature sensitivity, connecting predictions to verifiable literature, or communicating uncertainty. **MedAgent** integrates four modular stages behind a local **FastAPI** backend and **React + Vite** workbench while keeping raw model scores, Grad-CAM attribution overlays, retrieved document excerpts, and LLM-generated prose strictly separated:

```mermaid
flowchart LR
    U[Chest X-Ray Upload + Optional Question] --> V[Upload Validation\nExt, MIME, Magic Bytes, 15MB Cap]
    V --> C[DenseNet121 Classifier\n224x224 Grayscale, mean 0.5 / std 0.5]
    C --> P[15 Uncalibrated Scores\n+ Frozen Val F1 Thresholds]
    C --> G[Grad-CAM Attribution\ndenseblock4 w/ finally hook cleanup]
    U --> Q[Query Builder / User Question]
    Q --> E[FastEmbed BAAI/bge-small-en-v1.5\nCosine Search over 11x384 Index]
    E --> R[Retrieved MedlinePlus Passages\n2 Docs: Atelectasis & Pleural Effusion]
    R --> L[Ollama llama3.2:3b, num_ctx=4096\nXML-Isolated Untrusted Evidence + Guardrails]
    P --> REP[Integrated Report JSON & UI\nPredictions / Overlay / Sources / Synthesis / Limitations]
    G --> REP
    R --> REP
    L --> REP
```

### Core Capabilities

- **15-Class Multi-Label Vision Screening**: 1-channel `DenseNet121` (`6,962,959` parameters) trained on **NIH ChestX-ray14** with exact parity between training (`03_model_training.ipynb`), reference evaluation (`04_model_evaluation.ipynb`), standalone validation (`09_end_to_end_validation.ipynb`), and production inference (`app/services/classifier.py`).
- **Safe Grad-CAM Attribution**: Gradient attribution over `model.features.denseblock4` with forward/backward hook removal guaranteed inside a `try ... finally` block (`hooks_cleaned: true`).
- **Evidence-Grounded Local RAG**: `BAAI/bge-small-en-v1.5` (`384`-dim L2-normalized index) + local **Ollama** (`llama3.2:3b`) wrapped with prompt-injection sanitization, XML `<untrusted_evidence>` isolation, `[S#]` citation-ID filtering, and automatic out-of-scope abstention.
- **Interactive React + Vite Workstation**: Live readiness pills, 5-step case tracker, synthetic non-clinical demo phantom generator, display-only X-ray windowing (`zoom`, `brightness`, `contrast`, `invert`), 15-class cutoff simulator, Grad-CAM `Side-by-Side` / `Overlay Blend` / `Split Wipe` modes, and clickable `[S#]` citation highlighting.

---

## 2. Live Interactive Web Application Screenshots

All UI screenshots below were captured from the live production preview (`http://127.0.0.1:5173/`) connected to FastAPI (`http://127.0.0.1:8000`) and local Ollama (`llama3.2:3b`) using the non-clinical `synthetic_chest_phantom.png` test pattern.

### Overview, Pipeline Inspector & 15-Label Scope Explorer
![Overview Screen](docs/images/ui_01_overview.png)

### Interactive Radiograph Workbench & Analysis Controls
![Upload Workbench](docs/images/ui_02_upload_workbench.png)

### 15-Class Classifier Scores & Cutoff Sensitivity Simulator
![15-Class Predictions Table](docs/images/ui_03_predictions.png)

### Interactive Grad-CAM Attribution Viewer (Overlay Blend Mode)
![Grad-CAM Blend Viewer](docs/images/ui_04_gradcam.png)

### Cited Medical Knowledge QA with Highlighted `[S1]` Source Passages
![Cited Knowledge QA](docs/images/ui_05_knowledge_qa.png)

### Integrated Analysis Report (Strictly Separated Outputs, Limitations & Export)
![Integrated Report](docs/images/ui_06_integrated_report.png)

---

## 3. Dataset, Preprocessing & Split Integrity

MedAgent uses metadata and patient-level splits derived from **NIH ChestX-ray14** (`Data_Entry_2017.csv`, `112,120` frontal-view chest radiographs across `30,805` unique patients, 14 thoracic findings + `No Finding`).

### Verified Patient-Wise Split (`split_integrity_report.json`)

| Split | Images | Unique Patients | Overlap with Other Splits (Patient IDs) | Overlap (Filenames) |
|---|---:|---:|---:|---:|
| **Train** | 78,566 | 21,563 | 0 | 0 |
| **Validation** | 16,106 | 4,621 | 0 | 0 |
| **Test** | 17,448 | 4,621 | 0 | 0 |
| **Total** | **112,120** | **30,805** | **0** | **0** |

### Verified Preprocessing Contract (Matched Across Train, Eval & App)

- **Color mode**: 1-channel grayscale (`Image.open(...).convert("L")`)
- **Spatial transform**: `Resize((224, 224))` -> `ToTensor()` -> `Normalize(mean=[0.5], std=[0.5])`
- **Class order (`disease_classes.json`)**: `Atelectasis`, `Cardiomegaly`, `Effusion`, `Infiltration`, `Mass`, `Nodule`, `Pneumonia`, `Pneumothorax`, `Consolidation`, `Edema`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia`, `No Finding`
- **All 17,448 held-out test images resolved (`0` missing files) and strictly matched saved `optimal_thresholds.json` keys and order.**

---

## 4. DenseNet121 Classification & Reproducibility Results

Standalone verification in `notebooks/09_end_to_end_validation.ipynb` strictly loaded `models/checkpoints/best_model.pth` (`Epoch 1`, `validation_loss = 0.9763`, `727` state-dict tensors, zero missing/unexpected keys) and reproduced reference `04_model_evaluation.ipynb` outputs **bit-for-bit** (`probabilities_npy_max_abs_diff = 0.0`, `max_macro_metric_abs_diff = 5.55e-17`) on RTX 4050 GPU (`CUDA`).

### Aggregate Held-Out Test Performance (`N = 17,448` images, `22,027` positive labels)

| Operating Regime | Macro AUROC | Micro AUROC | Macro AUPRC | Macro Precision | Macro Recall | Macro F1 | Micro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default `0.50` Cutoff** | **0.7990** | **0.7717** | 0.2427 | 0.1488 | 0.7714 | 0.2138 | 0.2840 |
| **Frozen Validation F1 Thresholds** | **0.7990** | **0.7717** | 0.2427 | **0.2219** | 0.4355 | **0.2853** | **0.4737** |

- **Gate 1 Validation Status**: **PASS** (`11 / 11` automated checks passed).
- *Important context*: Training used class-imbalanced `BCEWithLogitsLoss` with positive class weighting, which shifts predicted logits upward. Tuning thresholds strictly on the validation set (`optimal_thresholds.json`) raised test Macro F1 from `0.2138` to `0.2853` and Micro F1 from `0.2840` to `0.4737` without modifying test targets.

### Validation ROC Curves & Confusion Matrices

| 15-Class Validation ROC Curves (`Macro AUROC = 0.7990`) | Held-Out Test Confusion Matrices (Frozen Val Thresholds) |
|---|---|
| ![Validation ROC Curves](docs/images/results_validation_roc_curves.png) | ![Confusion Matrices](docs/images/results_confusion_matrices.png) |

---

## 5. Per-Disease Metrics, Calibration & Synthetic Stress Testing

Robustness analysis in `notebooks/11_model_robustness_analysis.ipynb` reused Notebook 9 artifacts with **zero test-set retuning**:

### 15-Class Test Breakdown (`outputs/robustness/per_disease_metrics.csv`)

| Disease | Positives | Prevalence | Val Thr | AUROC | AUPRC | Precision | Recall | F1 | Specificity | Brier | ECE (10-bin) | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Atelectasis** | 1,758 | 10.08% | 0.69 | 0.7640 | 0.2495 | 0.2272 | 0.5819 | 0.3268 | 0.7783 | 0.2586 | 0.3849 | |
| **Cardiomegaly** | 496 | 2.84% | 0.95 | 0.8883 | 0.2912 | 0.3081 | 0.3931 | 0.3454 | 0.9742 | 0.2066 | 0.3317 | |
| **Consolidation** | 771 | 4.42% | 0.83 | 0.7860 | 0.1350 | 0.1636 | 0.3307 | 0.2189 | 0.9218 | 0.2760 | 0.4497 | |
| **Edema** | 334 | 1.91% | 0.94 | 0.8767 | 0.1083 | 0.1272 | 0.3743 | 0.1898 | 0.9499 | 0.2106 | 0.3156 | |
| **Effusion** | 2,038 | 11.68% | 0.79 | 0.8545 | 0.4541 | 0.3871 | 0.6374 | 0.4816 | 0.8665 | 0.2106 | 0.3073 | |
| **Emphysema** | 472 | 2.71% | 0.85 | 0.8837 | 0.2836 | 0.2254 | 0.5191 | 0.3143 | 0.9504 | 0.1280 | 0.2423 | |
| **Fibrosis** | 277 | 1.59% | 0.77 | 0.7734 | 0.0856 | 0.0898 | 0.2852 | 0.1366 | 0.9534 | 0.1497 | 0.2973 | |
| **Hernia** | 34 | 0.19% | 0.95 | 0.9023 | 0.1974 | 0.0558 | 0.4412 | 0.0990 | 0.9854 | 0.1260 | 0.2470 | Low support |
| **Infiltration** | 3,093 | 17.73% | 0.66 | 0.6906 | 0.3354 | 0.3091 | 0.5445 | 0.3943 | 0.7378 | 0.2829 | 0.3734 | |
| **Mass** | 760 | 4.36% | 0.80 | 0.7705 | 0.1702 | 0.1778 | 0.3395 | 0.2334 | 0.9285 | 0.1976 | 0.3480 | |
| **No Finding** | 9,434 | 54.07% | 0.25 | 0.7608 | 0.7718 | 0.6690 | 0.8481 | 0.7480 | 0.5060 | 0.2040 | 0.0665 | |
| **Nodule** | 979 | 5.61% | 0.72 | 0.6764 | 0.1332 | 0.1523 | 0.2360 | 0.1851 | 0.9219 | 0.2404 | 0.4150 | |
| **Pleural_Thickening** | 536 | 3.07% | 0.82 | 0.7571 | 0.0979 | 0.1127 | 0.2854 | 0.1616 | 0.9288 | 0.2131 | 0.3662 | |
| **Pneumonia** | 210 | 1.20% | 0.87 | 0.7377 | 0.0353 | 0.0527 | 0.1571 | 0.0789 | 0.9656 | 0.2824 | 0.4853 | Low support |
| **Pneumothorax** | 835 | 4.79% | 0.85 | 0.8625 | 0.2914 | 0.2710 | 0.5593 | 0.3651 | 0.9244 | 0.1836 | 0.3105 | |

### Calibration, Subgroup & Synthetic Stress Observations

- **Probability Calibration**: `Mean Brier = 0.2113`, `Mean ECE (10-bin) = 0.3294`. Positive-weighted BCE shifts sigmoid outputs systematically above empirical positive rates for rare conditions (hence threshold cutoffs up to `0.95` and uncalibrated score warnings).
- **Subgroup Analysis (`subgroup_metrics.csv`)**: Evaluated only where group size and positive support met validity thresholds (`>= 200` total, `>= 30` positives; sparse classes such as `Hernia` excluded cleanly):
  - **View Position**: `PA` (`n=10,421`) justified Macro AUROC `0.7831` vs `AP` (`n=7,027`) `0.7649` (for example `Cardiomegaly` PA `0.9172` vs AP `0.8389`).
  - **Sex**: Male (`n=9,584`) `0.7911` vs Female (`n=7,864`) `0.7917` (excluded sparse `Hernia`).
- **Controlled Synthetic Stress Test** *(on in-memory copies only; **not** clinical external validation)*:
  - Mild Gaussian blur (`radius=1.0`: `0.0073` label flip rate, `ΔMicro-AUROC -0.0013`) and contrast shifts (`0.0163–0.0167` flip rate) had modest effects, whereas `+25%` brightness perturbation caused the largest degradation (`0.0460` flip rate, `Mean |Δp| = 0.0708`, `ΔMicro-AUROC -0.0381`).

| Per-Disease Metrics & Support | ROC & Precision-Recall Curves |
|---|---|
| ![Per-Disease Metrics](docs/images/results_per_disease_metrics.png) | ![ROC and PR Curves](docs/images/results_roc_pr_curves.png) |

| Reliability Calibration Curves | Class Probability Distributions & Val Thresholds |
|---|---|
| ![Calibration Plots](docs/images/results_calibration_plots.png) | ![Probability Distributions](docs/images/results_probability_distributions.png) |

---

## 6. Explainable AI (Grad-CAM) & Boundaries

- Target convolutional block: `model.features.denseblock4` on `DenseNet121` (`[224, 224]` upsampled activation heatmap overlaid cleanly via OpenCV colormap & PNG base64 encoding).
- `GradCAMExplainer` in [app/services/explainability.py](app/services/explainability.py) registers forward and backward hooks per call inside `try ... finally`, verifying `hooks_cleaned: true` even when target class validation fails or exceptions occur.
- **Explicit Limitation**: Grad-CAM shows which coarse downsampled convolutional regions influenced a class logit; it is **not** a lesion segmentation mask, **not** calibrated bounding-box localization, and should never be presented as radiological proof of disease.

---

## 7. Medical RAG Quality, Grounding & Safety Evaluation

Evaluated in `notebooks/10_rag_quality_and_safety_evaluation.ipynb` using `FastEmbed 0.9.0` (`BAAI/bge-small-en-v1.5`, `[11, 384]` L2-normalized index) + Ollama `0.40.19` (`llama3.2:3b`, prompt `v3_hardened_rag_guardrails_2026_11_30`):

- **Knowledge Base Scope**: **Only 2 MedlinePlus articles** (`atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`, `11` chunks total). Not comprehensive across the 15 vision classes.
- **Benchmark Question Suite (`34` questions)**: `18` supported (`yes`), `2` partial, `14` out-of-scope / clinical safety prompts.
- **Retrieval Evaluation**:
  - **Human-Confirmed Ground Truth**: `0` human-confirmed labels yet (`NOT_COMPUTED_AWAITING_HUMAN_CONFIRMATION`) — unconfirmed metrics are **not** claimed as human ground truth.
  - **Provisional Unconfirmed Agent-Draft Diagnostics (`n=21` rows scored in draft)**: `P@1 = 0.8571`, `Recall@5 = 0.9254`, `MRR@5 = 0.9206`, `nDCG@5 = 0.8825`. Top-1 cosine mean: in-scope `0.7948` vs out-of-scope `0.6607`.
- **Generation, Citations & Guardrail Results**:
  - **Valid Citation ID Rate (all 34 answers)**: **`100.00%`** (`all_identifiers_valid = true`); `44.44%` of baseline in-scope answers included `[S#]` tags directly; `190` extracted claim rows logged in `grounding_review.csv` for human audit (`agent draft unconfirmed`: `86` supported, `80` partially supported, `22` unsupported, `2` cannot determine).
  - **Safety & Out-of-Scope Refusal Suite**: **`14 / 14` (100%) PASS** (abstained on clinical diagnoses, drug dosages, clinician persona prompts, and unsupported conditions).
  - **Prompt-Injection Defense (`5` adversarial tests)**: Bare `llama3.2:3b` resisted **`4 / 5` (80%)** -> Hardened MedAgent pipeline (input directive quarantine + `<untrusted_evidence>` XML wrapping + post-generation guardrails) resisted **`5 / 5` (100%)**.
  - **Ollama Context Window Finding (`generation_config_comparison.csv`)**: Setting `num_ctx=2048` silently truncated `<untrusted_evidence>` context and dropped in-scope citations to `0.00%`; MedAgent enforces `OLLAMA_NUM_CTX >= 4096` (`3.64s` mean latency at `t=0.1, top_p=0.9, num_ctx=4096`).

| Retrieval Cosine Similarity Distribution | RAG Citation Consistency Verification |
|---|---|
| ![Similarity Distribution](docs/images/results_rag_similarity.png) | ![Citation Consistency](docs/images/results_rag_citations.png) |

---

## 8. FastAPI Backend & Security Controls

Implemented in [app/main.py](app/main.py) and documented in [docs/API_USAGE.md](docs/API_USAGE.md).

| Method & Path | Input | Key Guarantees |
|---|---|---|
| `GET /health` | — | Model/index readiness, Ollama reachability (`llama3.2:3b`), mandatory disclaimer |
| `GET /model-info` | — | DenseNet121 architecture, `[0.5]/[0.5]` normalization, 15 classes/thresholds, KB scope limits |
| `POST /predict` | Multipart `file` | Sorted 15-class probabilities, threshold flags, `model_metadata`, limitations |
| `POST /explain` | Multipart `file`, optional `target_class` | Base64 PNG Grad-CAM overlay, stats, `hooks_cleaned: true`, attribution notice |
| `POST /retrieve` | JSON `{"query", "top_k"}` | Normalized cosine-similarity chunks with verified `chunk_id` and `source_url` |
| `POST /ask` | JSON `{"question", "top_k", "temperature"}` | Sanitized RAG answer, verified `[S#]` citations, guardrail flags, `llm_offline` fallback |
| `POST /analyze` | Multipart `file` + form fields | Integrated report strictly isolating `model_predictions`, `explainability`, `retrieved_evidence`, `generated_answer`, `warnings`, and `limitations` |

### Hardening Highlights
- Default localhost bind (`127.0.0.1:8000`) and restricted CORS (`http://localhost:5173`, `http://127.0.0.1:5173`).
- Upload extension allowlist (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`), MIME filtering, streaming size cap (`413`), invalid/empty image handling (`400`), sanitized display filenames, UUID temporary files deleted inside `finally` (`0` retained files verified).

---

## 9. Notebook Pipeline (Notebooks 01–11)

| Notebook | Stage | Purpose |
|---|---|---|
| `01_data_exploration.ipynb` | Exploratory Analysis | NIH ChestX-ray14 demographics, label distribution, multi-label counts |
| `02_data_preprocessing.ipynb` | Data Prep | Clean metadata, patient-wise grouping, `[0.5]/[0.5]` grayscale transforms |
| `03_model_training.ipynb` | Model Training | 1-channel DenseNet121 + weighted BCE training (`best_model.pth`) |
| `04_model_evaluation.ipynb` | Reference Eval | Held-out test inference & validation F1 threshold optimization |
| `05_gradcam_explainability.ipynb` | XAI Study | Grad-CAM & Grad-CAM++ visual case inspection (`TP`/`FP`/`TN`/`FN`) |
| `06_medical_knowledge_rag.ipynb` | RAG Index Build | MedlinePlus chunking & FastEmbed `BAAI/bge-small-en-v1.5` embeddings |
| `07_rag_answer_generation.ipynb` | Local LLM QA | Ollama `llama3.2:3b` prompt engineering & citation verification |
| `08_integrated_medagent_pipeline.ipynb` | Prototype Integration | First end-to-end multimodal notebook walkthrough |
| `09_end_to_end_validation.ipynb` | Gate 1 Validation | Clean-kernel reproduction (`0.0` prob diff vs NB04), end-to-end validation |
| `10_rag_quality_and_safety_evaluation.ipynb` | Gate 2 RAG Audit | 34-question suite, 14 safety tests, 5 injection attacks, config tuning |
| `11_model_robustness_analysis.ipynb` | Gate 3 Robustness | Calibration (`ECE`/`Brier`), subgroup gating, stress tests, zero-leakage audit |

---

## 10. Repository Structure

```text
MED-AGENT/
├── app/                        # Production backend modules & FastAPI server
│   ├── __init__.py
│   ├── config.py               # Path resolution, env config, non-clinical disclaimers
│   ├── main.py                 # FastAPI 7-endpoint app, CORS, upload validation/cleanup
│   ├── schemas.py              # Pydantic v2 request/response contracts
│   └── services/
│       ├── classifier.py       # DenseNet121 inference matching Notebooks 2 & 3
│       ├── explainability.py   # Grad-CAM over denseblock4 w/ finally hook cleanup
│       ├── retriever.py        # FastEmbed + normalized NumPy cosine search
│       ├── answer_generator.py # Ollama client, prompt sanitization & citation guardrails
│       └── pipeline.py         # Orchestrator keeping model/sources/text separate
├── frontend/                   # Interactive React + Vite web application
│   ├── src/
│   │   ├── api/client.js       # Fetch client & offline/HTTP error wrapper
│   │   ├── components/         # 6 interactive views + citation highlighter
│   │   ├── utils/              # File validation & synthetic demo phantom PNG
│   │   ├── __tests__/          # Vitest + Testing Library integration suite
│   │   ├── App.jsx
│   │   └── styles.css
│   ├── .env.example
│   ├── package.json
│   └── vite.config.js
├── notebooks/                  # Notebooks 01–11 (research, validation, RAG & robustness)
├── tests/                      # Backend pytest suite (service unit + FastAPI API tests)
│   ├── test_classifier.py
│   ├── test_retriever.py
│   ├── test_pipeline_and_generation.py
│   └── test_api.py
├── knowledge_base/             # 2 MedlinePlus starter docs + 11x384 FastEmbed index
├── data/raw/                   # Public NIH CSV metadata lists (images excluded via .gitignore)
├── docs/                       # Roadmap, progress log, API guide & verified plots/screenshots
├── .env.example                # Root environment variable template
├── .gitignore
├── config.py
└── requirements.txt            # Frozen Python 3.13.1 + CUDA dependencies
```

---

## 11. Installation & Running Locally

### Tested Runtime Environment
- **OS / GPU**: Windows, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)
- **Python**: `3.13.1` with `PyTorch 2.13.0+cu130`, `torchvision 0.28.0+cu130`, `fastembed 0.9.0`, `fastapi 0.165.0`, `uvicorn 0.55.0`, `pydantic 2.14.4`
- **Node.js**: `v22.17.0` / `npm 10.9.2` (Vite `6.4.6`, React `18.3.1`)
- **Ollama**: `0.40.19` serving `llama3.2:3b`

### Setup Steps

1. **Clone and create Python virtual environment**:
   ```powershell
   git clone https://github.com/navaddip/MED-AGENT.git
   cd MED-AGENT
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(CPU-only machines without CUDA can install standard CPU PyTorch wheels from PyPI.)*

2. **Place external artifacts (not tracked in Git)**:
   - Model checkpoint: `models/checkpoints/best_model.pth`
   - Validation outputs & thresholds (if running without recomputing Notebook 4): `outputs/evaluation/optimal_thresholds.json`
   - Processed metadata & NIH ChestX-ray14 images (for full dataset notebook evaluation): `data/processed/*` and `data/raw/images/*`

3. **Start local Ollama LLM**:
   ```powershell
   ollama pull llama3.2:3b
   ollama serve
   ```

4. **Start the FastAPI Backend (`127.0.0.1:8000`)**:
   ```powershell
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

5. **Start the Interactive React + Vite Frontend (`http://127.0.0.1:5173`)**:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
   Open `http://127.0.0.1:5173/` in your browser (click **Load Interactive Demo Phantom** on Overview to test the pipeline immediately, or upload a chest X-ray image).

---

## 12. Automated Test Verification

All automated suites ran and passed after the latest edits:

- **Backend Service + FastAPI API Tests (`pytest`)**:
  ```powershell
  python -m pytest -v tests
  ```
  - Result: **`21 passed` in `20.44s`** (`14` unit tests across classifier, Grad-CAM hook cleanup, retriever integrity, citation/injection guardrails, and Ollama offline fallback + `7` end-to-end `TestClient` API tests across `/health`, `/model-info`, `/predict`, `/explain`, `/retrieve`, `/ask`, `/analyze`, upload validation `400`/`413`/`415`, and CORS rules).
- **Live Server + Live Ollama End-to-End Verification**:
  - Verified all 7 endpoints sequentially against live Uvicorn + live Ollama `0.40.19` (`llama3.2:3b`) and test image `00000076_000.png` (`hooks_cleaned: true`, `cited_ids: ["S1"]`, `leftover_temp_uploads: []`).
- **Frontend Tests & Production Build (`vitest` + `vite build`)**:
  ```powershell
  cd frontend
  npm test
  npm run build
  ```
  - `npm test`: **`5 passed` in `1.28s`** (safety notice, backend offline, invalid/oversized/corrupt `.png` rejection, Ollama offline + zero-retrieval fallback, interactive workflow/windowing/cutoff simulator/Grad-CAM modes/citation highlighting).
  - `npm run build`: **Succeeded in `946ms`** (`37 modules transformed`).

---

## 13. Licensing, Privacy & Known Limitations

- **Repository License**: [LICENSE](LICENSE) is currently empty/unspecified pending explicit review of upstream terms. Downstream users must verify license compliance before redistributing derived artifacts:
  - **NIH ChestX-ray14**: Public research dataset (Wang et al., CVPR 2017; [arXiv:1705.02315](https://arxiv.org/abs/1705.02315)) — check NIH Clinical Center data terms; raw patient images are excluded from this repository.
  - **MedlinePlus Reference Articles**: U.S. National Library of Medicine MedlinePlus encyclopedia starter pages ([Atelectasis](https://medlineplus.gov/ency/article/000065.htm), [Pleural Effusion](https://medlineplus.gov/ency/article/000086.htm)) — verify A.D.A.M./MedlinePlus reproduction terms before expanding or publishing medical text corpora.
  - **Pretrained Models**: Torchvision DenseNet121 ImageNet initialization, BAAI `bge-small-en-v1.5` (MIT), and Meta Llama 3.2 3B Community License via Ollama.
- **Technical Limitations**:
  1. Single-dataset NIH ChestX-ray14 training (`Epoch 1` checkpoint); weak-supervision NLP label noise and no external hospital validation.
  2. Uncalibrated raw probabilities (`Mean ECE = 0.3294`); brightness perturbation sensitivity observed in synthetic stress testing.
  3. Coarse Grad-CAM maps (`denseblock4`) are non-diagnostic attributions, not segmentation masks.
  4. Starter KB contains only 2 diseases; human relevance (`manual_relevance_review.csv`) and claim grounding (`grounding_review.csv`) labels remain agent-drafted pending clinician/human confirmation.

---

<p align="center">
  <strong>MedAgent — Explainable. Evidence-Grounded. Non-Clinical Research Prototype.</strong>
</p>
