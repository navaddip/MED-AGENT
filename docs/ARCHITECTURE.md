# MedAgent Architecture & API Reference

> **Scope:** MedAgent pairs **two independent workflows**—a 15-class `DenseNet121` chest radiograph classifier (`Grad-CAM` / `Grad-CAM++` on `model.features.denseblock4`) and a text-only `FastEmbed` + `Ollama` medical RAG pipeline. It is **not** a Vision-Language Model (VLM), does not use LangGraph or Gradio, and is an educational/research prototype only.

---

## 1. End-to-End Request Flow

```mermaid
flowchart LR
    XRAY["Chest X-ray Upload"] --> API["FastAPI (`app/main.py`)"]
    API --> VAL["Upload Guardrails<br/>(Magic bytes, 16..10000px, <=15MB, UUID tmp cleanup)"]
    VAL --> CLS["DenseNet121 Classifier<br/>(Grayscale 224x224, Normalize([0.5],[0.5]))"]
    CLS --> GC["Grad-CAM / Grad-CAM++<br/>(`model.features.denseblock4`, hook cleanup)"]
    API --> EMB["FastEmbed Query Embedding<br/>(`BAAI/bge-small-en-v1.5`)"]
    EMB --> RET["NumPy Similarity Retrieval<br/>(`(216, 384)` open index, 31 sources)"]
    RET --> CTX["Retrieved Medical Context<br/>(`<untrusted_evidence>` XML + sanitizer)"]
    CTX --> LLM["Ollama Local LLM<br/>(`llama3.2:3b`, `num_ctx=4096`, retries/offline fallback)"]
    LLM --> CITE["Cited Educational Response<br/>(`[S1..Sk]` validator & guardrails)"]
    CLS --> UI["React 18 + Vite Frontend<br/>(Separated prediction, attribution & evidence panels)"]
    GC --> UI
    CTX --> UI
    CITE --> UI
```

---

## 2. Backend Modules (`app/`) & Lifespan Guarantees

All heavy artifacts load **once per process** in FastAPI's lifespan handler (`MedAgentPipeline`):

| Module | Responsibility | Key Invariants |
|---|---|---|
| [`app/config.py`](../app/config.py) | Environment & path resolution (`Settings`) | Canonical normalization `(0.5,)` / `(0.5,)`; `max_upload_bytes=15MB`; local CORS allowlist; `ollama_num_ctx=4096` |
| [`app/schemas.py`](../app/schemas.py) | Pydantic v2 API response contracts | Isolates `model_predictions`, `explainability`, `retrieved_evidence`, and `generated_answer` in distinct fields; preserves `score_type="raw_uncalibrated_sigmoid"` separately from Platt `calibrated_probability` |
| [`app/services/classifier.py`](../app/services/classifier.py) | DenseNet121 weights, shared transform, upload validation | `conv0` (`1->64`), `classifier` (`1024->15`); `max_prob_array_diff_vs_nb4 = 0.0` vs. `outputs/validation/transform_audit.json`; loads `best_model.pth` (`optimal_thresholds.json`) and optional `outputs/calibration/calibration_parameters.json` |
| [`app/services/explainability.py`](../app/services/explainability.py) | First-order `Grad-CAM` & `Grad-CAM++` | Registers hooks on `model.features.denseblock4` and removes them deterministically in `try ... finally` (`hooks_cleaned=True`) |
| [`app/services/retriever.py`](../app/services/retriever.py) | Open-KB cosine similarity search | Validates embedding matrix shape `(N, 384)`, unit norms (`~1.0`), and metadata alignment across `31` open sources (`216` chunks) |
| [`app/services/answer_generator.py`](../app/services/answer_generator.py) | Prompt-injection defense, Ollama client, citation checks | Strips directive lines, wraps chunks inside `<untrusted_evidence>`, strips fabricated `[S#]` citations, enforces OOS abstention, degrades cleanly on `llm_offline` |
| [`app/services/pipeline.py`](../app/services/pipeline.py) | Lifecycle & integrated `/analyze` coordinator | Allows degraded startup (`status="degraded"`) if vector index is missing so classifier endpoints still function cleanly |
| [`app/main.py`](../app/main.py) | HTTP routes, CORS, request logging, upload temp cleanup | Logs `method`, `path`, `status`, `latency_ms` only (never upload paths or PHI); deletes `tmp/uploads/<uuid>.<ext>` in `finally` |

---

## 3. HTTP Endpoints & Configuration Variables

| Endpoint | Method | Purpose | Degraded / Validation Behavior |
|---|---|---|---|
| `/health` | `GET` | Liveness, loaded checkpoint/index, Ollama reachability | Reports `"degraded"` when index or LLM is unavailable instead of crashing |
| `/model-info` | `GET` | Architecture, `15` classes, raw vs. Platt calibration config, `31`-doc / `216`-chunk KB summary | Includes research-only limitations & normalization specs |
| `/predict` | `POST` | Multipart radiograph inference across all 15 labels | `415` unsupported extension/MIME, `400` bad magic bytes/dimensions/corrupt PNG, `413` `>15 MB` |
| `/explain` | `POST` | Multipart `gradcam` or `gradcam++` PNG overlay (`target_class`, `method`) | Returns `attribution_note` disclaiming lesion segmentation |
| `/retrieve` | `POST` | JSON semantic search (`{"query": "...", "top_k": 5}`) | `503 IndexNotFoundError` if index absent; `400`/`422` on blank query |
| `/ask`, `/chat` | `POST` | Grounded medical RAG QA (`question` or `/chat` `query` alias) | `status="llm_offline"` preserves retrieved passages; OOS triggers `insufficient_evidence` |
| `/analyze` | `POST` | Integrated image + explainability + RAG + cited explanation | Returns separated evidence blocks + disclaimers + warnings |

### Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MEDAGENT_HOST` / `MEDAGENT_PORT` | `127.0.0.1` / `8000` | Uvicorn bind host and port |
| `MEDAGENT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `MEDAGENT_MAX_UPLOAD_MB` | `15` | Upload streaming byte limit |
| `MEDAGENT_DEVICE` | `auto` | Inference device (`auto`, `cpu`, `cuda`) |
| `MEDAGENT_DEFAULT_TOP_K` | `5` | Default retrieved chunks (`1..20`) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | External or local Ollama daemon URL |
| `OLLAMA_MODEL` / `OLLAMA_NUM_CTX` | `llama3.2:3b` / `4096` | LLM tag and minimum evidence context window |
| `OLLAMA_TIMEOUT` / `OLLAMA_MAX_RETRIES` | `120.0` / `2` | HTTP timeout (s) and exponential backoff retries |

Structured API errors consistently return `{"detail": "...", "error_type": "..."}` (`400`, `413`, `415`, `422`, `500`, `503`).

---

## 4. Frontend Workspace (`frontend/src/`)

Built with React 18 + Vite (`VITE_API_BASE_URL`, default `http://127.0.0.1:8000`) as a **ChatGPT-style multi-session dark workspace**:
- `App.jsx` & `ChatSidebar.jsx`: Multi-thread case sessions, service readiness telemetry (`API`, `DenseNet121`, `KB chunks`, `Ollama`), synthetic guardrail simulator, and architecture modal (`OverviewPanel.jsx`).
- `ChatComposer.jsx`: Magic-byte/size validated X-ray attachment, built-in synthetic chest phantom loader, client display windowing (bright/invert/zoom without mutating model tensor input), `Grad-CAM`/`Grad-CAM++` selector, and mode selector (`analyze`, `predict`, `explain`, `chat`, `retrieve`).
- `ChatMessage.jsx`, `PredictionsPanel.jsx`, `GradCamPanel.jsx`, `CitationText.jsx`: Keep **Raw Uncalibrated Scores** (`optimal_thresholds.json`), **Calibrated (Val Platt)** probabilities (`calibrated_thresholds.json`), coarse gradient heatmaps (Side-by-Side / Opacity Blend / Split-Wipe), verbatim `[S1..Sk]` chunks with clickable source URLs, and cited LLM prose strictly isolated.
