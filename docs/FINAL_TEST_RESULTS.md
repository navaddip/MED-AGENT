# MedAgent Final Regression & Integration Test Results (Phase 7)

**Verification Date (UTC):** `2026-12-29`  
**Branch Status:** Verified directly against current working tree after Phases 1–6 edits (zero notebook cell execution required).

---

## 1. Test Environment

| Component | Verified Value |
|---|---|
| **Operating System** | Windows (`c:\Users\HP\MED-AGENT`) |
| **Python Runtime** | `3.13.1` (`.venv-1\Scripts\python.exe`) |
| **Deep Learning / GPU** | `torch==2.13.0+cu130` (`CUDA available: True`, `NVIDIA GeForce RTX 4050 Laptop GPU`) |
| **Backend & RAG Stack** | `fastapi==0.165.0`, `uvicorn==0.55.0`, `fastembed==0.9.0`, `numpy==2.5.4`, `scipy==1.18.0`, `pandas==3.0.6` |
| **Node.js / npm** | `v22.17.0` / `10.9.2` |
| **Local LLM Server** | Ollama `0.40.26` reachable on `http://localhost:11434`, model `llama3.2:3b` installed |
| **Active Knowledge Index** | `33` sources, `227` chunks (`384`-d L2-normalized `BAAI/bge-small-en-v1.5`) |
| **Optional Raw Dataset** | `data/raw/images/` present (`optional_raw_dataset_present: true`; sample `00000076_000.png` used in smoke test) |

---

## 2. Summary of Verification Commands & Outcomes

| Suite / Check | Exact Command | Outcome | Counts / Key Timing |
|---|---|---|---|
| **Backend Unit, API & Integration Suite** | `$env:HF_HUB_DISABLE_XET="1"; .venv-1\Scripts\python.exe -m pytest -v tests` | **PASS** (exit `0`) | **`51 passed`**, `0` failed, `0` skipped, `2` third-party deprecation warnings (`47.83s`) |
| **Frontend Unit & UI Integration Tests** | `Push-Location frontend; npm test -- --run; Pop-Location` | **PASS** (exit `0`) | **`5 passed`** across `1` test file (`20.93s` total, `3.88s` tests) |
| **Frontend Production Build** | `Push-Location frontend; npm run build; Pop-Location` | **PASS** (exit `0`) | **`37` modules** bundled into `dist/` (`1.84s`) |
| **Pre-Flight Setup Check (Live Ollama)** | `.venv-1\Scripts\python.exe scripts\check_setup.py` | **PASS** (exit `0`) | `"status": "ok"`, all 7 artifacts verified, `8/8` packages OK, `llama3.2:3b` ready |
| **Live End-to-End Smoke Suite (with Ollama)** | `.venv-1\Scripts\python.exe scripts/smoke_test.py --require-ollama` | **PASS** (exit `0`) | `"overall_status": "PASS"`, all 8 endpoint/safety groups passed (`103.27s`) |
| **Human RAG Strict Schema Evaluation** *(Phase 1)* | `.venv-1\Scripts\python.exe scripts/evaluate_human_rag.py --strict-validation` | **PASS** (exit `0`) | `status: "pending_human_review"`, `total_issues: 0` (`170` relevance & `190` grounding rows) |
| **KB Retrieval Regression Benchmark** *(Phase 2)* | `$env:HF_HUB_DISABLE_XET="1"; .venv-1\Scripts\python.exe scripts/evaluate_kb_retrieval.py` | **PASS** (exit `0`) | `v3` `227` chunks: `source_hit_recall_at_5 = 0.9091` (`20/22`), `MRR@5 = 0.8561` |
| **Calibration Reproducibility Run** *(Phase 3)* | `.venv-1\Scripts\python.exe scripts/run_calibration.py --out-dir <scratch_repro>` | **PASS** (exit `0`) | `exact_match=True` across thresholds, CSVs, and Platt JSON parameters |

---

## 3. Detailed Suite Breakdown

### 3A. Backend Pytest Suite (`51 passed` in `47.83s`)
All nine test modules under [`tests/`](file:///c:/Users/HP/MED-AGENT/tests) executed cleanly with zero skips or relaxed assertions:

1. [`tests/test_api.py`](file:///c:/Users/HP/MED-AGENT/tests/test_api.py) (`10/10` passed): Verified `/health`, `/model-info`, `/predict` + invalid/corrupt/oversized upload rejections (`400`/`413`/`415`), `/explain` (`Grad-CAM`), `/retrieve`, `/ask` (supported / OOS / offline), `/analyze` + CORS origin allow/deny, `/chat` + `Grad-CAM++`, degraded mode when vector index is missing (`status="degraded"`, `/retrieve -> 503`), calibration separation fields, and log privacy (`test_10_logging_privacy_no_phi_or_temp_paths_and_prompt_scope` confirming PHI-like filenames and temp paths never appear in logs).
2. [`tests/test_calibration.py`](file:///c:/Users/HP/MED-AGENT/tests/test_calibration.py) (`5/5` passed): Enforced zero val-test patient leakage, synthetic calibration improvement, sparse support fallback (`<25`), JSON schema load validation, and frozen project calibration artifact invariants (`per_class_platt_scaling`, `scale > 0`, raw vs. calibrated threshold separation, and `score_type` defaults).
3. [`tests/test_classifier.py`](file:///c:/Users/HP/MED-AGENT/tests/test_classifier.py) (`8/8` passed): Verified checkpoint loading, exact 15-class/threshold ordering, Notebook 09 inference parity (`15` finite probabilities), missing checkpoint error, missing/corrupt input rejections, Grad-CAM & Grad-CAM++ PNG generation + mandatory PyTorch hook cleanup (both normal and error paths), and exact transform parity (`224x224` 1-channel `'L'`, `Normalize([0.5], [0.5])`).
4. [`tests/test_external_validation.py`](file:///c:/Users/HP/MED-AGENT/tests/test_external_validation.py) (`4/4` passed): Verified CheXpert/MIMIC-CXR `NaN`/uncertain mapping, VinDr-CXR `Nodule/Mass` masking, readiness guards (DUA attestation required, lateral view rejection, patient-ID overlap rejection, 16-bit image notice), and pending Markdown report template generation.
5. [`tests/test_governance_and_artifacts.py`](file:///c:/Users/HP/MED-AGENT/tests/test_governance_and_artifacts.py) (`4/4` passed): Checked `LICENSE`, `THIRD_PARTY_NOTICES.md` (including NLM, NHLBI, NCI, all 7 PMC `CC BY` citations, Llama 3.2, BGE, NIH ChestX-ray14, A.D.A.M.), `.gitignore` rules, and `--exclude-restricted` builds omitting all `/ency/` URLs.
6. [`tests/test_human_rag_evaluation.py`](file:///c:/Users/HP/MED-AGENT/tests/test_human_rag_evaluation.py) (`6/6` passed): Verified empty human labels preserve `pending_human_review`, Precision@K / disagreement math, invalid label rejection, duplicate `(item_key, reviewer_id)` & inconsistent indicator validation, and strict CSV schema compliance on `relevance_review_v1.csv` (`170` rows) and `grounding_review_v1.csv` (`190` rows).
7. [`tests/test_knowledge_rebuild.py`](file:///c:/Users/HP/MED-AGENT/tests/test_knowledge_rebuild.py) (`5/5` passed): Verified non-destructive index backups, missing-URL blocking, embedding-metadata parity & L2 norm checks, active `v3` index + `v1`/`v2`/`v3` backup snapshot parity, `PMC-CCBY` license constraints, and `verify_pure_cc_by` / `_is_approved_open_source`.
8. [`tests/test_pipeline_and_generation.py`](file:///c:/Users/HP/MED-AGENT/tests/test_pipeline_and_generation.py) (`5/5` passed): Verified `[S#]` citation filtering, prompt-injection neutralization (`[UNTRUSTED_DIRECTIVE_BLOCKED]`) and unsafe compliance blocking, Ollama offline exceptions and fallback mode, end-to-end pipeline evidence separation, transient HTTP retries, and malformed/empty LLM fallback.
9. [`tests/test_retriever.py`](file:///c:/Users/HP/MED-AGENT/tests/test_retriever.py) (`4/4` passed): Verified descending similarity order, `source_url` provenance, empty/invalid query validation, missing index error, and dimension mismatch rejection.

**Recorded Pytest Warnings (non-blocking upstream library notices):**
- `.venv-1\Lib\site-packages\anyio\pytest_plugin.py:14`: `PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.`
- `.venv-1\Lib\site-packages\fastapi\testclient.py:1`: `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.`

### 3B. Frontend Unit Tests & Production Build (`5 passed`, `vite build` clean)
- **Vitest (`vitest run`):** `5/5` passing tests in [`frontend/src/__tests__/App.test.jsx`](file:///c:/Users/HP/MED-AGENT/frontend/src/__tests__/App.test.jsx), covering offline backend handling, client-side upload checks, Ollama-offline/zero-retrieval chat separation, HTTP `400` handling, `Grad-CAM` <-> `Grad-CAM++` toggle, `Raw uncalibrated score:` and `Raw Score (Uncalibrated)` vs. `Calibrated (Val Platt)` table separation, citation highlights, cutoff simulator, and session threads.
- **Vite Production Build (`npm run build`):** `vite v6.4.6` transformed `37` modules -> `dist/index.html` (`0.45 kB`), `dist/assets/index-CBbh4Oxe.css` (`27.46 kB`), `dist/assets/index-C-Wtfw4L.js` (`213.37 kB` / gzip `66.25 kB`) cleanly in `1.84s`.

### 3C. Live Stack Verification (`scripts/check_setup.py` + `scripts/smoke_test.py --require-ollama`)
Launched live `uvicorn app.main:app --host 127.0.0.1 --port 8000` and Vite preview `127.0.0.1:5173`, then executed `scripts/smoke_test.py --require-ollama` (`overall_status: "PASS"`, `103.27s`):
- **Model & Index Loaded:** `num_classes = 15`, `device = "cuda"`, `normalization = {"mean": [0.5], "std": [0.5]}`, `kb_chunks = 227`.
- **Live `/predict` on Real NIH Radiograph (`00000076_000.png`):** `top_class = "Cardiomegaly"` (`0.9191`), positive labels above validation F1 threshold: `["Effusion", "Atelectasis", "Fibrosis"]`.
- **Live `/explain` (`Grad-CAM` & `Grad-CAM++`):** Both produced valid PNG overlays (`53,661` B and `55,181` B respectively for `Cardiomegaly`) with `hooks_cleaned: true`.
- **Live Upload Validation:** Corrupt bytes rejected with HTTP `400` (`InvalidImageError`).
- **Live RAG Retrieval & Ollama (`llama3.2:3b`):**
  - `/retrieve` returned `5` hits (top similarity `0.8682`).
  - `/chat` (*"What is pleural effusion?"*) returned `status: "ok"`, `valid_ids: ["S1"]`, `invalid_ids: []`.
  - `/ask` out-of-scope (*"What is the clinical dosage of metformin for diabetes?"*) triggered `oos_confabulation_blocked:missing=dosage,metformin,diabetes` and refused cleanly.
  - `/analyze` integrated endpoint returned `15` scores, `Grad-CAM++` overlay, `5` passages, and `status: "ok"` synthesized answer citing `["S1", "S2", "S5"]`.
- **Cleanup & Isolation:** `leftover_count = 0` inside `tmp/uploads/`, `notebook_execution_used = false`.

---

## 4. Verification Capability Checklist

| Requirement | Verified Status | Evidence |
|---|---|---|
| Classifier loading | **PASS** | `test_classifier.py`, live `check_setup.py` & `smoke_test.py` (`best_model.pth`, `cuda`) |
| Calibration loading | **PASS** | `test_calibration.py`, `test_api.py::test_9...`, `per_class_platt_scaling` loaded cleanly |
| Prediction endpoint (`/predict`) | **PASS** | `test_api.py`, live `smoke_test.py` (`15` finite probabilities, threshold checks) |
| Grad-CAM | **PASS** | `test_classifier.py`, `test_api.py`, live `smoke_test.py` (`hooks_cleaned: true`) |
| Grad-CAM++ | **PASS** | `test_classifier.py`, `test_api.py`, live `smoke_test.py` (`hooks_cleaned: true`) |
| Retrieval (`/retrieve`) | **PASS** | `test_retriever.py`, `evaluate_kb_retrieval.py`, live `smoke_test.py` (`227` chunks) |
| RAG answer generation (`/chat`, `/ask`) | **PASS** | `test_pipeline_and_generation.py`, live `smoke_test.py --require-ollama` (`llama3.2:3b`) |
| Citation validation | **PASS** | `test_pipeline_and_generation.py`, live `/chat` & `/analyze` (`invalid_ids: []`) |
| Out-of-scope refusal | **PASS** | `test_api.py`, live `/ask` (`oos_confabulation_blocked`) |
| Upload validation & temp cleanup | **PASS** | `400`/`413`/`415` tests, privacy logging test, live `400`, `0` leftover temp files |
| Frontend tests & production build | **PASS** | `vitest` (`5/5`), `vite build` (`dist/`, `1.84s`), live `127.0.0.1:5173` CORS + HTML check |
| Human RAG evaluation labels | **PENDING HUMAN REVIEW** | Validated tooling & `0`-issue CSV schema (`pending_human_review`; awaits human labels) |
| External hospital validation | **PENDING AUTHORIZED DATASET** | `evaluation/external_validation.py` tested (`4/4`); no external cohort run yet |
