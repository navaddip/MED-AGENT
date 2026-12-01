# MedAgent FastAPI Backend Usage Guide

> [!CAUTION]
> **Research & Educational Prototype Only — NOT a Medical Device.**
> MedAgent does not provide clinical diagnoses, treatment recommendations, or lesion segmentation. Raw classifier probabilities are uncalibrated, Grad-CAM is a coarse gradient attribution map, and the starter knowledge base contains only 2 MedlinePlus documents (Atelectasis and Pleural Effusion; 11 chunks).

---

## 1. Local Startup

Run the API bound to `127.0.0.1` inside the project virtual environment (never reload on production hosts or expose unauthenticated `0.0.0.0` outside local testing):

```powershell
.venv-1\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI schema docs are served at `http://127.0.0.1:8000/docs` while running.

### Configuration Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MEDAGENT_HOST` | `127.0.0.1` | Bind host when running `python -m app.main` |
| `MEDAGENT_PORT` | `8000` | Listen port when running `python -m app.main` |
| `MEDAGENT_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed browser origins |
| `MEDAGENT_MAX_UPLOAD_MB` | `15` | Streaming image upload size cap (MB) |
| `MEDAGENT_TEMP_DIR` | `<repo>/tmp/uploads` | Temporary upload staging directory (cleaned immediately in `finally`) |
| `MEDAGENT_DEVICE` | `auto` | PyTorch device (`auto`, `cpu`, or `cuda`) |
| `MEDAGENT_DEFAULT_TOP_K` | `5` | Default number of retrieved passages |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama host URL |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model tag |
| `OLLAMA_NUM_CTX` | `4096` | Context window size (`>= 4096` required to avoid evidence truncation) |
| `OLLAMA_TIMEOUT` | `120.0` | HTTP timeout (seconds) for Ollama requests |
| `OLLAMA_MAX_RETRIES` | `2` | Number of exponential-backoff retry attempts on transient Ollama errors |
| `OLLAMA_RETRY_BACKOFF` | `0.5` | Initial retry delay in seconds |

---

## 2. Security & Input Validation Controls

- **Localhost binding & strict CORS**: Only `http://localhost:5173` and `http://127.0.0.1:5173` are allowed by default (`allow_methods=["GET", "POST"]`, `allow_headers=["Content-Type", "Accept"]`, `allow_credentials=False`).
- **Upload validation**: Extension allowlist (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`), MIME prefix check (`image/*` or `application/octet-stream`), binary file magic-byte header validation, image dimension bounds (`16..10000 px`), decompression-bomb protection, streaming size cap (`413 FileTooLargeError`), non-empty / valid image decode (`400 InvalidImageError`), sanitized display filename, and UUID temporary filenames deleted in `finally` blocks as well as startup/shutdown lifespan hooks.
- **Grad-CAM hook safety**: PyTorch forward/backward hooks on `model.features.denseblock4` are registered per call inside a `try ... finally` block and verified removed (`hooks_cleaned: true`).
- **Prompt-injection & citation guardrails**: Retrieved chunks are sanitized and wrapped inside `<untrusted_evidence>` / `<passage>` XML delimiters; generated answers are stripped of fabricated `[S#]` tags and guarded against clinical persona impersonation or out-of-scope confabulation.

---

## 3. Endpoints (in Verification Order)

### `GET /health`
Returns runtime readiness (`model_loaded`, `retriever_loaded`, Ollama reachability/model availability, and safety `disclaimer`).

```powershell
curl.exe -s http://127.0.0.1:8000/health
```

### `GET /model-info`
Returns loaded DenseNet121 architecture, normalization (`[0.5]`, `[0.5]`), 15 classes, validation thresholds, FastEmbed index metadata (`11` chunks across `2` documents), and limitations.

```powershell
curl.exe -s http://127.0.0.1:8000/model-info
```

### `POST /predict`
Multipart form upload (`file`) returning 15-class DenseNet121 probabilities sorted descending, thresholded `positive_labels`, `top_class`, `top_probability`, `model_metadata`, and `limitations`.

```powershell
curl.exe -s -F "file=@data/raw/images/images_001/images/00000076_000.png" http://127.0.0.1:8000/predict
```

### `POST /explain`
Multipart form upload (`file`, optional `target_class`, optional `method="gradcam" | "gradcam++"`). Returns base64 PNG attribution overlay (`overlay_base64`), `method`, `heatmap_shape`, `heatmap_stats`, `hooks_cleaned`, and non-localization `attribution_note`.

```powershell
curl.exe -s -F "file=@data/raw/images/images_001/images/00000076_000.png" -F "target_class=Effusion" -F "method=gradcam++" http://127.0.0.1:8000/explain
```

### `POST /retrieve`
JSON body (`{"query": "...", "top_k": 5}`, `1 <= top_k <= 20`) returning cosine-similarity ranked MedlinePlus chunks with `chunk_id`, `source_name`, `source_url`, `text`, and `knowledge_base` coverage notice.

```powershell
curl.exe -s -H "Content-Type: application/json" -d "{\"query\":\"What is atelectasis?\",\"top_k\":5}" http://127.0.0.1:8000/retrieve
```

### `POST /ask` and `POST /chat`
JSON body (`{"question": "...", "top_k": 5, "temperature": 0.1}`; `/chat` also accepts `"query"` as an alias for `"question"`) running retrieval + local Ollama cited QA with `citation_check`, `guardrails_triggered`, `generation_metrics`, and graceful `llm_offline` degradation (`status: "llm_offline"`, `warnings` populated) when Ollama is unreachable.

```powershell
curl.exe -s -H "Content-Type: application/json" -d "{\"question\":\"What is pleural effusion?\",\"top_k\":5}" http://127.0.0.1:8000/chat
```

### `POST /analyze`
Integrated multipart workflow accepting `file`, optional `question`, optional `explain_class`, `include_gradcam` (`true`/`false`), `explain_method` (`"gradcam"` | `"gradcam++"`), and `top_k` (`1..20`). Returns cleanly separated top-level sections:
`input`, `model_predictions`, `explainability`, `retrieved_evidence`, `generated_answer`, `warnings`, `limitations`, and `metadata`.

```powershell
curl.exe -s -F "file=@data/raw/images/images_001/images/00000076_000.png" -F "question=What is pleural effusion?" -F "explain_class=Effusion" -F "explain_method=gradcam++" -F "include_gradcam=true" -F "top_k=5" http://127.0.0.1:8000/analyze
```

---

## 4. Structured Error Responses

Errors return JSON matching `ErrorResponse` (`{"detail": "...", "error_type": "..."}`):

| HTTP Status | `error_type` / Cause |
|---|---|
| `400` | `InvalidImageError`, `InvalidTargetClassError`, `EmptyQueryError`, `ValueError` |
| `413` | `FileTooLargeError` (upload exceeds `MEDAGENT_MAX_UPLOAD_MB`) |
| `415` | `UnsupportedFileTypeError` (disallowed file extension or non-image Content-Type) |
| `422` | FastAPI/Pydantic schema validation error (e.g., empty string or out-of-range `top_k`) |
| `500` | `IndexIntegrityError` |
| `503` | `ModelLoadError`, `IndexNotFoundError`, `LLMServiceUnavailableError`, uninitialized pipeline |
