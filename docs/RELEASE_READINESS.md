# MedAgent Release-Readiness & Hardening Checklist (Phase 6)

**Verification Date:** 2026-12-29  
**Scope:** Backend (`app/`), Frontend (`frontend/`), Guardrails & Privacy Logging, Calibration & Attribution Separation, Fresh-Clone Reproducibility.

---

## 1. Functional, Clinical-Safety, Privacy, and Robustness Verification Matrix

| Verification Item | Verified Behavior & Code Evidence | Automated / Manual Status |
|---|---|---|
| **Uncalibrated vs. calibrated scores explicitly labeled & separated** | `app/services/classifier.py` preserves raw uncalibrated sigmoid `probability` (`score_type="raw_uncalibrated_sigmoid"`) and baseline thresholds (`optimal_thresholds.json`), reporting validation-fitted Platt `calibrated_probability`, `calibrated_threshold`, and `calibrated_positive` separately; `ExplainResponse` also sets `score_type="raw_uncalibrated_sigmoid"`; `PredictionsPanel.jsx`, `IntegratedReportPanel.jsx`, and `GradCamPanel.jsx` clearly label raw vs. `Calibrated (Val Platt)` scores | **PASS** (`tests/test_api.py`, `tests/test_calibration.py`, `frontend/src/__tests__/App.test.jsx`) |
| **Grad-CAM explicitly described as coarse attribution** | `app/config.py` (`GRADCAM_DISCLAIMER`), `app/services/explainability.py`, `GradCamPanel.jsx`, and `ChatMessage.jsx` display coarse gradient attribution / non-segmentation disclaimers | **PASS** (`pytest`, `vitest`) |
| **Evidence sources visually & structurally separated from generated LLM text** | `MedAgentPipeline.analyze()` and `ChatMessage.jsx` isolate `model_predictions`, `explainability`, `retrieved_evidence`, and `generated_answer` into separate API keys and tabbed/collapsible UI sections; `[S#]` links highlight matching source cards with clickable upstream URLs | **PASS** (`tests/test_pipeline_and_generation.py`, `App.test.jsx`) |
| **Expanded KB prompt alignment & prompt-injection defense** | `app/services/answer_generator.py` (`SYSTEM_PROMPT`) removed the obsolete 2-topic starter restriction, wraps evidence inside `<untrusted_evidence>`, neutralizes injection lines (`sanitize_passage_text`), validates/strips unknown `[S#]` tags, and enforces topic-overlap + clinical footer guardrails | **PASS** (`tests/test_pipeline_and_generation.py`, `test_10_logging_privacy...`) |
| **Unsupported / out-of-scope queries abstain safely** | Empty evidence, low/mismatched term overlap, and `oos_confabulation_blocked` guardrails return `insufficient_evidence` + clinician referral notice | **PASS** (`tests/test_api.py`, `tests/test_pipeline_and_generation.py`) |
| **LLM offline / timeout fallback mode works** | `GroundedAnswerGenerator.generate_answer(..., allow_offline_fallback=True)` retries transient failures and falls back safely to `status="llm_offline"`, returning retrieved passages cleanly | **PASS** (`tests/test_pipeline_and_generation.py`, `App.test.jsx`) |
| **Missing vector index mode degrades safely** | `MedAgentPipeline.__init__` catches `IndexNotFoundError`; `/health` reports `status="degraded"`, `/predict` returns `200`, `/analyze` returns vision + Grad-CAM + warning, `/retrieve` returns `503 IndexNotFoundError` | **PASS** (`tests/test_api.py::test_9_missing_index_mode_and_calibration_separation`) |
| **Corrupted / unsupported / oversized uploads rejected cleanly** | Magic-byte header check, MIME/extension validation (`415`), PIL verify & bounds (`400`), and streaming size limit (`413`, `15 MB`) prevent `500` errors on bad uploads | **PASS** (`tests/test_api.py`, `frontend/src/utils/fileValidation.js`) |
| **Temporary uploads deleted cleanly** | `_save_validated_upload` uses random `uuid4` temp filenames cleaned up inside `finally` blocks and startup/shutdown lifespan hooks | **PASS** (`_assert_no_temp_uploads` across all API tests) |
| **Privacy & logging hygiene (no PII or temp paths in logs)** | Middleware logs only `method`, `path`, `status`, and `latency_ms`; `classifier.py` keeps only filename basenames internally; verified via `test_10_logging_privacy_no_phi_or_temp_paths_and_prompt_scope` that PHI-like upload filenames and temp dirs never appear in logs | **PASS** (`tests/test_api.py`) |
| **Frontend handles backend errors & outage gracefully** | Unreachable `/health` displays `API: Offline` alert banner cleanly without crashing React tree; HTTP `400`/`413`/`415`/`503` surface structured error alerts | **PASS** (`App.jsx`, `frontend/src/__tests__/App.test.jsx`) |
| **Desktop & mobile responsive layout + keyboard/a11y contrast** | Responsive sidebar collapse drawer (`@media (max-width: 960px)` & `900px`), `:focus-visible` outlines, `.sr-only` labels, ARIA `tablist`/`tab`/`log`/`status` roles, high-contrast dark theme | **PASS** (`frontend/src/styles.css`, `vitest`) |
| **Zero unnecessary DB or auth complexity** | Stateless inference + React state/local session history without unrequested SQL/user auth overhead | **PASS** (`app/main.py`) |

---

## 2. Fresh-Clone Reproducibility Procedure (Zero Notebook Execution Required)

Verified steps to configure and run MedAgent from a fresh `git clone https://github.com/navaddip/MED-AGENT.git`:

1. **Create Python environment & install dependencies:**
   ```powershell
   python -m venv .venv-1
   .venv-1\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Add `torch`/`torchvision` matching CPU or CUDA per `README.md`, and `requirements-dev.txt` for tests/notebooks.)*
2. **Install frontend dependencies:**
   ```powershell
   cd frontend
   npm ci
   cd ..
   ```
3. **Place/acquire non-Git runtime assets (see [`docs/DATA_GOVERNANCE.md`](file:///c:/Users/HP/MED-AGENT/docs/DATA_GOVERNANCE.md) & [`docs/MODEL_WEIGHTS_DISTRIBUTION.md`](file:///c:/Users/HP/MED-AGENT/docs/MODEL_WEIGHTS_DISTRIBUTION.md)):**
   - Trained DenseNet121 checkpoint (gitignored): `models/checkpoints/best_model.pth`
   - Generated label map & validation thresholds (gitignored; produced via NB02/NB04): `data/processed/disease_classes.json`, `outputs/evaluation/optimal_thresholds.json`
   - Open knowledge index (`31` open sources, `216` chunks — zero legacy `/ency/` files):
     ```powershell
     python scripts/fetch_nlm_health_topics.py
     python scripts/fetch_kb_expansion_sources.py
     python scripts/rebuild_knowledge_index.py
     ```
   - Optional Ollama LLM for text synthesis: `ollama pull llama3.2:3b` (backend degrades cleanly when offline)
4. **Validate environment readiness:**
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
   *(Optional live check with Ollama running: `python scripts/smoke_test.py --require-ollama`)*
