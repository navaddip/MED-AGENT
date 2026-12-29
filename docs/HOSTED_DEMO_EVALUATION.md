# MedAgent Hosted Demo & Deployment Feasibility Assessment

**Current Public Deployment Status:** **`NOT DEPLOYED` (Local Workstation & Docker Container Ready Only)**

MedAgent does **not** fake a live public demo using mocked APIs, static canned predictions, or stubbed LLM responses. Any hosted instance must execute the genuine `DenseNet121 + Grad-CAM + FastEmbed + Ollama` stack safely.

---

## 1. Resource, Cost, and Architectural Constraints

| Component | Runtime Footprint | Constraint on Common Free Cloud Tiers |
|---|---|---|
| **React 18 + Vite UI** (`frontend/dist/`) | ~`200 KB` gzipped static assets | Easily hostable on Cloudflare Pages, Vercel, or Netlify |
| **FastAPI + PyTorch CPU + DenseNet121 + FastEmbed** | ~`1.2–1.6 GB` container RAM + CPU latency (~`1–2 s/image`) | Exceeds `512 MB` free-tier containers (e.g., Render Free) and ~`250 MB` serverless bundle limits |
| **Local Ollama (`llama3.2:3b`, Q4_K_M, `num_ctx=4096`)** | `~2.0 GB` model file + **`2.8–4.0 GB` RAM/VRAM** | Cannot run alongside PyTorch inside small shared PaaS containers; requires separate host/sidecar or GPU instance |
| **Public Upload Security & Privacy** | Arbitrary internet user image uploads | Must prevent PHI uploads, enforce `15 MB` streaming caps, rate-limit `/analyze`, and scrub temp files immediately |

---

## 2. Realistic Deployment Topologies

1. **Recommended Demonstration Mode — Local Full-Stack (RTX GPU + Ollama) or Docker + External Host Ollama:**
   - Runs at full interactive speed (`< 2 s` vision + Grad-CAM++, `< 6 ms` retrieval, local GPU `llama3.2:3b` synthesis) with zero cloud cost and complete privacy control (no patient images leave localhost).
   - Docker container invocation (once built on a Docker host and paired with external Ollama):
     ```powershell
     docker build -t medagent-backend:latest .
     docker run -d --name medagent-api -p 127.0.0.1:8000:8000 `
       -e OLLAMA_BASE_URL=http://host.docker.internal:11434 `
       -e MEDAGENT_CORS_ORIGINS=http://127.0.0.1:5173 `
       -v "${PWD}\models:/app/models:ro" `
       -v "${PWD}\data\processed:/app/data/processed:ro" `
       -v "${PWD}\outputs:/app/outputs:ro" `
       medagent-backend:latest
     ```
2. **Funded Cloud Split Topology (If Provisioned Later):**
   - **Frontend (`VITE_API_BASE_URL`):** Deployed cleanly as a static Vite build on Cloudflare Pages / Vercel with `MEDAGENT_CORS_ORIGINS` locked strictly to that exact domain.
   - **Backend (`Dockerfile` + Dedicated 8–16 GB RAM CPU/GPU VM or Cloud Run + Ollama Sidecar):** Requires reverse-proxy IP rate-limiting (e.g., Caddy/Nginx `5 req/min/IP`), TLS termination, `MAX_UPLOAD_MB <= 15`, ephemeral `/tmp` cleanups in `finally`, and prominent banner prohibiting real identifiable clinical radiographs.

---

## 3. Security & Guardrail Readiness for Any Networked Instance
Already enforced in [`app/main.py`](../app/main.py) before exposing any network port:
- Magic-byte verification, `16..10000 px` dimension bounds, Pillow decompression-bomb guards, and `15 MB` streaming body limit (`400`/`413`/`415`, never `500`).
- Zero retention of uploaded images (`tmp/uploads/<uuid>.<ext>` removed inside `finally`) and basename-only request logs.
- Strict runtime degradation (`status="llm_offline"` if Ollama container scales to zero).
