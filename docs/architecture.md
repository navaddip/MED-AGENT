# MedAgent Technical Architecture (`architecture.md`)

> **Scope**: Research and educational multimodal chest radiograph prototype combining a 15-class DenseNet121 classifier, Grad-CAM / Grad-CAM++ visual attribution, FastEmbed vector retrieval, and grounded local Ollama synthesis. **Not a medical device or clinical diagnosis tool.**

---

## 1. End-to-End System Diagram

```mermaid
flowchart LR
    U["User / Researcher Browser<br/>React + Vite Dark UI (127.0.0.1:5173)"] -->|Multipart PNG/JPG/TIFF or JSON| API["FastAPI App<br/>app/main.py (127.0.0.1:8000)"]

    subgraph Startup["Startup Lifespan (Loaded ONCE)"]
        M["DenseNet121 Classifier<br/>models/checkpoints/best_model.pth<br/>15 classes + frozen val F1 thresholds"]
        IDX["FastEmbed Index<br/>BAAI/bge-small-en-v1.5<br/>NumPy Cosine Vector Index (11x384)"]
    end

    API --> VAL["Upload Guardrails<br/>Extension, Magic Bytes, Size <=15MB,<br/>16..10000px, DecompressionBomb Guard"]
    VAL --> TMP["UUID Staging Temp File<br/>tmp/uploads/<uuid>.<ext><br/>Cleaned in finally"]

    TMP --> PREP["Shared Transform<br/>Grayscale 'L' -> Resize(224,224)<br/>-> ToTensor -> Normalize([0.5],[0.5])"]
    PREP --> M
    PREP --> GC["Grad-CAM / Grad-CAM++<br/>model.features.denseblock4<br/>try/finally hook cleanup"]

    API --> RET["Vector Retriever<br/>Cosine Similarity Top-K"]
    IDX --> RET

    RET --> GUARD["Prompt Sanitization &<br/><untrusted_evidence> XML Wrapping"]
    GUARD --> LLM["Ollama Local LLM<br/>llama3.2:3b (num_ctx=4096)<br/>Retries + Offline Fallback"]
    LLM --> CITE["Citation & Guardrail Validator<br/>Validates [S1..Sk] IDs"]

    M --> RES["Strictly Separated JSON / UI Panels<br/>1) Screening Scores | 2) Grad-CAM Map<br/>3) Retrieved Passages | 4) Cited Answer"]
    GC --> RES
    RET --> RES
    CITE --> RES
```

---

## 2. Backend Module Layout (`app/`)

The runnable backend lives under [app/](../app/main.py) (reusing existing modular services rather than duplicating code):

| Module | Responsibility | Key Invariants |
| :--- | :--- | :--- |
| [app/config.py](../app/config.py) | Environment & path configuration (`Settings`, `get_settings`) | `normalize_mean=(0.5,)`, `normalize_std=(0.5,)`, `ollama_num_ctx=4096`, `ollama_max_retries=2`, `max_upload_bytes=15MB`, CORS restricted to localhost Vite ports |
| [app/schemas.py](../app/schemas.py) | Pydantic v2 request/response contracts (`HealthResponse`, `ModelInfoResponse`, `PredictResponse`, `ExplainResponse`, `RetrieveResponse`, `AskRequest`, `ChatRequest`, `AskResponse`, `AnalyzeResponse`, `ErrorResponse`) | Three evidence categories (`model_predictions`, `explainability`, `retrieved_evidence`, `generated_answer`) never collapsed into one block |
| [app/services/classifier.py](../app/services/classifier.py) | DenseNet121 construction, single-load weight loading, image validation (`has_valid_image_magic_bytes`, dimensions `16..10000 px`), shared `build_inference_transform`, sigmoid inference | Exact training-time parity verified against `outputs/validation/transform_audit.json` (`max_prob_array_diff_vs_nb4 = 0.0`) |
| [app/services/explainability.py](../app/services/explainability.py) | `GradCAMExplainer` supporting both `gradcam` and `gradcam++` on `model.features.denseblock4` | Forward/backward PyTorch hooks always removed in `try/finally` (`hooks_cleaned=True`), overlay rendered as PNG base64 |
| [app/services/retriever.py](../app/services/retriever.py) | Loads normalized `(11, 384)` embeddings, chunk metadata, and `BAAI/bge-small-en-v1.5` once at startup | Checks embedding shape/norm integrity at boot; returns ranked passages with `source_url` |
| [app/services/answer_generator.py](../app/services/answer_generator.py) | Query validation, prompt-injection sanitization, `<untrusted_evidence>` wrapping, Ollama HTTP call with exponential backoff retries, citation ID validation, offline fallback | Handles `insufficient_evidence`, `llm_offline`, and invalid `[S#]` stripping gracefully without HTTP 500 |
| [app/services/pipeline.py](../app/services/pipeline.py) | `MedAgentPipeline` lifecycle coordinator combining classifier, explainer, retriever, and generator | Loaded once in FastAPI lifespan handler; attaches disclaimers & warnings to every analysis payload |
| [app/main.py](../app/main.py) | FastAPI routes, CORS middleware, structured request latency logging, exception handlers, UUID temp upload cleanup | Routes: `GET /health`, `GET /model-info`, `POST /predict`, `POST /explain`, `POST /retrieve`, `POST /ask`, `POST /chat`, `POST /analyze` |

---

## 3. Frontend Architecture (`frontend/src/`)

Built with React + Vite using an env-configured API base URL (`VITE_API_BASE_URL`, defaulting to `http://127.0.0.1:8000`) and a dark medical-research visual theme (`#070d19` canvas, `#0e1729` cards):

1. [OverviewPanel.jsx](../frontend/src/components/OverviewPanel.jsx): Live status pills, non-diagnostic safety banner, interactive 4-stage pipeline inspector, and 15-label scope explorer.
2. [UploadPanel.jsx](../frontend/src/components/UploadPanel.jsx): Client-side extension/magic-byte/size validation, synthetic chest phantom generator, zoom/brightness/contrast/invert display windowing, `Grad-CAM` / `Grad-CAM++` selector, and `Predict Only` / `Grad-CAM Only` / `Run Integrated Analysis` triggers.
3. [PredictionsPanel.jsx](../frontend/src/components/PredictionsPanel.jsx): Full 15-class table comparing uncalibrated sigmoid score vs locked validation F1 threshold, filter/sort controls, educational cutoff sensitivity simulator, and quick jump to Grad-CAM or KB.
4. [GradCamPanel.jsx](../frontend/src/components/GradCamPanel.jsx): Side-by-side, opacity blend slider, and split-wipe comparator with class switcher, `Grad-CAM` / `Grad-CAM++` toggle, and hook cleanup badge.
5. [KnowledgePanel.jsx](../frontend/src/components/KnowledgePanel.jsx): Evidence-grounded QA panel supporting clickable `[S#]` inline pills that highlight verbatim chunks and open clickable `medlineplus.gov` links.
6. [IntegratedReportPanel.jsx](../frontend/src/components/IntegratedReportPanel.jsx): Strictly separated 4-section view + JSON clipboard/file export.

---

## 4. Security, Safety & Graceful Degradation Boundaries

- **Upload Safety**: Rejects disallowed extensions (`415`), empty/corrupted/mismatched magic bytes (`400`), dimensions outside `16..10000 px` (`400`), and uploads `> 15 MB` (`413`).
- **Evidence Isolation**: Retrieved text passes regex sanitization and XML `<untrusted_evidence>` tagging to mitigate indirect prompt injection (`5/5` injection tests blocked in NB 10).
- **Failure Resilience**: If Ollama stops or returns empty/malformed payloads after retries, retrieval-only evidence is preserved (`status="llm_offline"`). Missing topic support or zero evidence returns explicit insufficient-evidence responses rather than guessing.
