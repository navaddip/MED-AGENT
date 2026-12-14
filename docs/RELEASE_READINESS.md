# MedAgent Release-Readiness & Hardening Checklist (Phase 6)

**Verification Date:** 2026-12-14  
**Scope:** Backend (`app/`), Frontend (`frontend/`), Local Inference & Guardrails, Fresh-Clone Reproducibility.

---

## 1. Functional, Clinical-Safety, and Robustness Verification Matrix

| Verification Item | Verified Behavior & Code Evidence | Automated / Manual Status |
|---|---|---|
| **Uncalibrated vs. calibrated scores explicitly labeled & separated** | `app/services/classifier.py` preserves raw uncalibrated sigmoid `probability` (`score_type="raw_uncalibrated_sigmoid"`) and baseline thresholds (`optimal_thresholds.json`), reporting validation-fitted Platt `calibrated_probability`, `calibrated_threshold`, and `calibrated_positive` separately; `PredictionsPanel.jsx` displays `Raw Score (Uncalibrated)` vs. `Calibrated (Val Platt)` columns | **PASS** (`tests/test_api.py`, `frontend/src/__tests__/App.test.jsx`) |
| **Grad-CAM explicitly described as coarse attribution** | `app/config.py` (`GRADCAM_DISCLAIMER`), `app/services/explainability.py`, `GradCamPanel.jsx`, and `ChatMessage.jsx` all display non-segmentation / coarse attribution disclaimers | **PASS** (`pytest`, `vitest`) |
| **Evidence sources visually & structurally separated from generated LLM text** | `MedAgentPipeline.analyze()` and `ChatMessage.jsx` isolate `model_predictions`, `explainability`, `retrieved_evidence`, and `generated_answer` into independent API fields and collapsible UI sections | **PASS** (`tests/test_pipeline_and_generation.py`, `App.test.jsx`) |
| **Unsupported / out-of-scope queries abstain safely** | Prompt templates, low-similarity checks, and `oos_confabulation_blocked` guardrails return `insufficient_evidence` + clinician warning | **PASS** (`tests/test_api.py`, `smoke_test.py`) |
| **LLM offline / timeout fallback mode works** | `GroundedAnswerGenerator.generate_answer(..., allow_offline_fallback=True)` returns `status="llm_offline"`, retrieved source passages, and explicit notice | **PASS** (`tests/test_pipeline_and_generation.py`, `App.test.jsx`) |
| **Missing vector index mode degrades safely** | `MedAgentPipeline.__init__` catches `IndexNotFoundError` and falls back to `load_on_init=False`; `GET /health` returns `status="degraded"`, `retriever_loaded=false`; `/predict` returns `200`; `/analyze` completes vision + Grad-CAM with warning; `/retrieve` returns `503 IndexNotFoundError` | **PASS** (`tests/test_api.py::test_9_missing_index_mode_and_calibration_separation`) |
| **Corrupted / unsupported / oversized uploads rejected cleanly** | Magic-byte header check + PIL verify + dimension bounds reject bad payloads (`400`/`415`); streaming size cap (`MEDAGENT_MAX_UPLOAD_MB=15`) aborts oversized files (`413`) | **PASS** (`tests/test_api.py`, `frontend/src/utils/fileValidation.js`, `smoke_test.py`) |
| **Temporary uploads deleted cleanly** | `_save_validated_upload` uses random `uuid4` temp filenames cleaned up via `finally` blocks and startup/shutdown lifespan hooks | **PASS** (asserted `_assert_no_temp_uploads` across every API test & `smoke_test.py`) |
| **No sensitive image data written to logs** | HTTP middleware logs only `method`, `path`, `status`, and `latency_ms`; internal UUID upload paths stripped from JSON responses | **PASS** (`app/main.py`) |
| **Frontend gracefully handles backend outage** | When `/health` is unreachable, banner & composer clearly display `API: Offline` / error banner while keeping existing UI interactive without crashing | **PASS** (`App.jsx`, `ChatSidebar.jsx`) |
| **Desktop & mobile responsive layout + keyboard/a11y contrast** | Responsive sidebar collapse drawer on `< 960px`, skip/ARIA landmark labels (`role="log"`, `role="tablist"`, `aria-expanded`, high-contrast `#f4f7fb` / `#0d1117` palette) | **PASS** (`frontend/src/styles.css`, `vitest`, headless browser QA) |
| **Zero database or unnecessary auth complexity** | Stateless inference + React state/local session history without unrequested SQL/user auth overhead | **PASS** (`app/main.py`) |

---

## 2. Fresh-Clone Reproducibility Procedure (Zero Notebook Execution Required)

Verified steps to configure and run MedAgent from a fresh `git clone https://github.com/navaddip/MED-AGENT.git`:

1. **Create Python environment & install dependencies:**
   ```powershell
   python -m venv .venv-1
   .venv-1\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. **Install frontend dependencies:**
   ```powershell
   cd frontend
   npm ci
   cd ..
   ```
3. **Place/acquire non-Git runtime assets (see `docs/DATA_GOVERNANCE.md`):**
   - Trained DenseNet121 checkpoint: `models/checkpoints/best_model.pth`
   - Processed config/thresholds (already tracked): `data/processed/disease_classes.json`, `outputs/evaluation/optimal_thresholds.json`
   - Knowledge index (already tracked or regenerable without notebooks):
     ```powershell
     python scripts/fetch_nlm_health_topics.py
     python scripts/rebuild_knowledge_index.py
     ```
   - Optional Ollama LLM for text synthesis: `ollama pull llama3.2:3b` (backend degrades cleanly when offline)
4. **Validate environment Readiness:**
   ```powershell
   python scripts/check_setup.py --allow-ollama-offline
   ```
5. **Run all automated backend & frontend tests:**
   ```powershell
   python -m pytest -v tests
   cd frontend; npm test; npm run build; cd ..
   ```
6. **Launch backend & frontend:**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/run_backend.ps1
   powershell -ExecutionPolicy Bypass -File scripts/run_frontend.ps1
   ```
   *(Optional validation: `python scripts/smoke_test.py --require-ollama`)*
