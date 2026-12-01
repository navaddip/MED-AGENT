# MedAgent Repository Audit & Engineering Tracker (`PROGRESS_AUDIT.md`)

> **Audit Basis**: Direct file and output inspection of `c:\Users\HP\MED-AGENT` conducted prior to any additional code edits (`2026-12-02`).
> **Sources of Truth Used**:
> - Notebook 09 (`outputs/validation/` — actual folder name for end-to-end validation outputs)
> - Notebook 10 (`outputs/rag_quality/` — actual folder name for RAG quality & safety outputs)
> - Notebook 11 (`outputs/robustness/` — model robustness, calibration, subgroup & split integrity outputs)

---

## 1. Confirmed Technical Source of Truth (From Notebooks 09–11)

- **Checkpoint**: `models/checkpoints/best_model.pth` (Epoch 1 DenseNet121, `validation_loss = 0.976270`, 1-channel `conv0: 1 -> 64`, `classifier: 1024 -> 15`, `6,962,959` params).
- **Exact Preprocessing (`outputs/validation/transform_audit.json`)**:
  `Image.open(...).convert("L")` -> `Resize((224, 224))` -> `ToTensor()` -> `Normalize(mean=[0.5], std=[0.5])` (no test augmentation).
- **Class List & Frozen Thresholds**: `data/processed/disease_classes.json` (15 classes) paired strictly with `outputs/evaluation/optimal_thresholds.json` (validation-derived F1 cutoffs; test thresholds never re-tuned).
- **Known Failure Modes Documented in NB 09–11**:
  1. Uncalibrated raw sigmoid probabilities (`Mean Brier = 0.2113`, `Mean ECE = 0.3294`); low support on `Hernia` (`n=34`) and `Pneumonia` (`n=210`).
  2. Synthetic brightness sensitivity (`+25%` brightness yields `0.0460` flip rate, `ΔMicro-AUROC -0.0381`).
  3. RAG starter KB has **only 2 MedlinePlus articles** (`atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`; `(11, 384)` normalized vectors); `num_ctx=2048` truncates evidence (`OLLAMA_NUM_CTX >= 4096` required); human relevance (`manual_relevance_review.csv`) and grounding (`grounding_review.csv`) labels remain unconfirmed (`0` human labels).

---

## 2. Step-by-Step Task Audit Checklist

### Step 0: Audit
- [x] **DONE** — Inspected workspace, Notebooks 09–11 outputs (`outputs/validation/`, `outputs/rag_quality/`, `outputs/robustness/`), and recorded this audit (`docs/PROGRESS_AUDIT.md`).

---

### Phase 2: Backend (FastAPI)

> **Architecture Note**: The working, tested FastAPI backend already resides in `app/` (`app/main.py`, `app/config.py`, `app/schemas.py`, `app/services/`) with tests in `tests/`. Per Step 0 instructions (*"Never overwrite or duplicate existing working work"*), we keep `app/` and `tests/` rather than duplicating into a second `backend/` tree, while completing all partial/missing Phase 2 capabilities inside `app/`.

- [x] **DONE (`skipped: already complete`)** — Core backend config, schemas, startup lifespan initialization (`MedAgentPipeline` loaded once at startup, never per request), and core modular services (`app/config.py`, `app/schemas.py`, `app/services/classifier.py`, `app/services/retriever.py`, `app/services/pipeline.py`, `app/main.py`).
- [x] **DONE (`skipped: already complete`)** — Shared preprocessing helper (`build_inference_transform` in `app/services/classifier.py`, matching `Normalize([0.5], [0.5])` and 224×224 grayscale `'L'`).
- [x] **DONE (`skipped: already complete`)** — Endpoints `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`, `POST /retrieve`, `POST /ask`, `POST /analyze` (`app/main.py`).
- [x] **DONE (`skipped: already complete`)** — Safe UUID temp upload staging + cleanup in `finally`, CORS restricted to Vite origins (`http://localhost:5173`, `http://127.0.0.1:5173`), consistent `ErrorResponse` handlers (`400`, `413`, `415`, `500`, `503`), prompt-injection sanitization, XML `<untrusted_evidence>` wrapping, and `[S#]` citation checks (`app/services/answer_generator.py`).
- [ ] **PARTIAL** — **Input validation (magic bytes & image dimensions)**: `app/main.py` checks extension, MIME type, empty file, and byte cap, and `classifier.py` runs `PIL.Image.verify()`; explicit magic-byte signature validation + min/max pixel dimension guard (blocking tiny `<16×16` or extreme decompression-bomb dimensions as `400 InvalidImageError`) should be added to `app/services/classifier.py`.
- [ ] **PARTIAL** — **Ollama retries, empty-content degradation & structured logging**: `app/services/answer_generator.py` performs a single HTTP attempt without retry/backoff, and raises `LLMServiceUnavailableError` on empty LLM content even when `allow_offline_fallback=True` instead of falling back cleanly to retrieval-only evidence; structured API/service logging (without image bytes or PHI) is only basic in `app/main.py`.
- [ ] **MISSING** — **`Grad-CAM++` support in explainability service & `/explain` endpoint**: `app/services/explainability.py` currently implements `Grad-CAM` only, whereas the specification and Notebook 05 include both `Grad-CAM` and `Grad-CAM++`.
- [ ] **MISSING** — **`POST /chat` endpoint**: Prompt specifies `POST /chat` returning RAG answer with citations, URLs, and validated citation IDs (`app/main.py` currently exposes `/ask` and `/analyze`; add `POST /chat` cleanly alongside `/ask`).
- [ ] **SKIPPED / HUMAN REVIEW REQUIRED** — **Expand knowledge base**: Notebook 10 documented coverage gaps (2/15 diseases). Expanding the corpus requires external web scraping, verifying third-party A.D.A.M./MedlinePlus reproduction terms, and rebuilding the vector index (which would alter the verified `(11, 384)` Notebook 10 baseline). Left untouched for explicit license & content selection by repository owner.

---

### Phase 3: Frontend (`frontend/`, React + Vite)
- [x] **DONE (`skipped: already complete`)** — React + Vite app in `frontend/` with env-driven `VITE_API_BASE_URL` (`frontend/.env.example`, `frontend/src/api/client.js`).
- [x] **DONE (`skipped: already complete`)** — Overview with live backend/model/index/Ollama status (`OverviewPanel.jsx`), X-ray upload & preview with client validation + replace/remove (`UploadPanel.jsx`), 15-class predictions table/bars with threshold & decision (`PredictionsPanel.jsx`), interactive Grad-CAM viewer (`GradCamPanel.jsx`), medical knowledge QA with citations & clickable source URLs (`KnowledgePanel.jsx`), separated Integrated Report (`IntegratedReportPanel.jsx`), prominent non-diagnostic banners, and loading/offline/insufficient-evidence/error states (`frontend/src/App.jsx`).
- [ ] **PARTIAL** — **Dark medical-research dashboard theme & Grad-CAM++ toggle**: `frontend/src/styles.css` currently uses a light theme (`#f3f6fb` / `#ffffff`) instead of the requested *"Dark, professional medical-research dashboard"*, and `GradCamPanel.jsx` / `UploadPanel.jsx` need a `Grad-CAM` vs `Grad-CAM++` selector once `Grad-CAM++` is added to `/explain`.

---

### Phase 4: Testing & Integration (`pytest` + Vitest + Live Verification)
- [x] **DONE (`skipped: already complete`)** — Unit and API tests covering model load/inference, class/threshold parity, Grad-CAM hook cleanup, RAG retrieval, citation validation, injection blocking, Ollama offline handling, and `TestClient` checks across all 7 existing routes (`tests/test_classifier.py`, `tests/test_retriever.py`, `tests/test_pipeline_and_generation.py`, `tests/test_api.py` — `21 passed`; `frontend/src/__tests__/App.test.jsx` — `5 passed`).
- [ ] **PARTIAL** — **Additional tests for preprocessing parity, magic bytes/dimensions, `Grad-CAM++`, `/chat`, Ollama retry & malformed output fallback**: Add dedicated test cases in `tests/` and `frontend/src/__tests__/App.test.jsx`.
- [ ] **MISSING** — **End-to-end smoke script & `docs/INTEGRATION_RESULTS.md`**: Create `scripts/smoke_test.py` (verifying fresh startup, `/health`, `/model-info`, `/predict`, `/explain` for Grad-CAM & Grad-CAM++, `/retrieve`, `/chat` & `/ask`, `/analyze`, and zero leftover temp files without running notebooks) and record real test results in `docs/INTEGRATION_RESULTS.md`.

---

### Phase 5: Packaging & Documentation
- [x] **DONE (`skipped: already complete`)** — Root `.env.example`, pinned UTF-8 `requirements.txt`, updated `.gitignore`, `docs/API_USAGE.md`, and detailed `README.md` with accurate GitHub clone URL (`https://github.com/navaddip/MED-AGENT.git`), real NB 01–11 metrics, empty `LICENSE` reconciliation, plots, and live UI screenshots (`docs/images/`). *(Will refresh `README.md` screenshots/commands after dark theme & Phase 2–4 additions.)*
- [ ] **SKIPPED (Cannot Verify)** — **`docker-compose.yml`**: `docker` is not installed on this machine (`docker` command not found), so GPU + Ollama Docker Compose cannot be verified. Per instructions (*"Add docker-compose.yml ONLY if you can verify it works with the GPU and Ollama setup. Otherwise skip it and note why"*), skipped cleanly.
- [ ] **MISSING** — **`scripts/` launch & setup helpers**: `scripts/run_backend.ps1`, `scripts/run_frontend.ps1`, `scripts/check_setup.py`, and `scripts/smoke_test.py`.
- [ ] **MISSING** — **`docs/architecture.md`**: Dedicated technical architecture reference.
- [ ] **MISSING** — **`docs/results_and_limitations.md`**: Consolidated quantitative results & failure-mode reference sourced from NB 09–11 outputs.
- [ ] **MISSING** — **Sample X-ray analysis reports**: Safe tracked JSON/Markdown example reports in `docs/sample_reports/` (generated from real backend runs on `synthetic_chest_phantom.png` + non-PII `outputs/validation/end_to_end_example.json` schema audit).
- [ ] **MISSING** — **Presentation outline & demo video script**: `docs/PRESENTATION_OUTLINE.md` and `docs/DEMO_SCRIPT.md` (recording the actual video remains a **TODO for human owner**).

---

### Human Owner TODOs (Not Fakeable by Automation)
1. **Manual Relevance & Grounding Confirmation**: Review and populate `human_confirmed_relevant` in `outputs/rag_quality/manual_relevance_review.csv` and `human_confirmed_grounding_label` in `outputs/rag_quality/grounding_review.csv`.
2. **Knowledge Base Expansion & Copyright Review**: Select licensed clinical/patient-education sources (beyond the 2 MedlinePlus starter articles) and approve their terms of use before re-indexing.
3. **Interactive Chrome Walkthrough & Demo Video Recording**: Record the 3–5 minute live demo video following `docs/DEMO_SCRIPT.md`.
4. **License File Consolidation**: Populate root `LICENSE` after reconciling NIH ChestX-ray14, MedlinePlus, Llama 3.2, and FastEmbed dependency licenses.
