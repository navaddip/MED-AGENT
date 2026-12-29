# MedAgent Live Demo Video Script & Walkthrough (`DEMO_SCRIPT.md`)

> [!IMPORTANT]
> **Human Owner TODO:** No video has been recorded or uploaded by automation. The project owner must capture the actual 5–8 minute screen recording locally on `http://127.0.0.1:5173/` following this 10-part demonstration script.

---

## Pre-Recording Setup & Checklist (Windows PowerShell)

1. Confirm `ollama serve` is running locally with `llama3.2:3b` pulled (`ollama list`).
2. Verify all runtime artifacts cleanly:
   ```powershell
   $env:HF_HUB_DISABLE_XET = "1"
   .\.venv-1\Scripts\python.exe scripts\check_setup.py
   ```
3. **Terminal 1 — Start FastAPI Backend (`http://127.0.0.1:8000`):**
   ```powershell
   .\scripts\run_backend.ps1
   ```
4. **Terminal 2 — Start React + Vite Frontend (`http://127.0.0.1:5173/`):**
   ```powershell
   .\scripts\run_frontend.ps1
   ```
5. Open `http://127.0.0.1:5173/` in Chrome or Edge at `1920x1080` or `1440x960` (`100%` zoom).
6. Prepare two test files on disk:
   - One de-identified chest radiograph PNG (e.g., NIH `00000076_000.png`) **or** use the built-in **Analyze Demo Chest X-Ray Phantom** card in the UI.
   - One non-image `.txt` file to show malformed upload rejection.
7. Screen recording tips (OBS Studio / Xbox Game Bar / ShareX): record both browser window (`1920x1080` 30fps, clean bookmark bar hidden) and crisp mic audio; keep Ollama terminal visible briefly for Section 9 offline fallback, then restore it before wrapping up.

---

## 10-Section Demo Walkthrough Script (Target Runtime: ~6–7 Minutes)

### 1. (0:00 – 0:35) | Application Introduction & Research-Only Guardrails
- **Action:** Show the dark ChatGPT-style MedAgent workspace on `http://127.0.0.1:5173/`. Point directly to the persistent top safety banner (`RESEARCH & EDUCATIONAL PROTOTYPE ONLY — NOT FOR CLINICAL DIAGNOSIS`), the `+ New Case Chat` history sidebar, and live health telemetry badges (`API: Ready`, `Model: Loaded (15)`, `Index: 227 chunks`, `Ollama: Online`).
- **Narration:** Introduce MedAgent as an open-source, educational and research explainable chest X-ray decision-support prototype trained on NIH ChestX-ray14 (`112,120` images across `30,805` zero-overlap patients)—explicitly emphasizing it is **not** a clinical diagnostic system.

### 2. (0:35 – 1:10) | System Architecture & Separation of Evidence
- **Action:** Click **Pipeline & 15-Label Scope** in the sidebar to inspect the architecture modal briefly (`DenseNet121 -> Grad-CAM/Grad-CAM++ -> FastEmbed (BAAI/bge-small-en-v1.5) -> Ollama llama3.2:3b`), then close the modal.
- **Narration:** Highlight MedAgent's core architectural rule: every assistant turn and API response keeps **vision predictions**, **visual gradient maps**, **untrusted retrieved sources**, and **LLM prose** strictly separated so one failure or ambiguity never disguises another.

### 3. (1:10 – 1:50) | X-Ray Upload & Security/Validation Guardrails
- **Action:** Open **Upload Guardrail Simulator** or attempt attaching a `.txt` file in the bottom composer to trigger instant `415/400` client/server rejection (never `500`). Next, attach the sample chest X-ray PNG (`00000076_000.png` or click **Analyze Demo Chest X-Ray Phantom**), select **`Integrated Analysis`** and `Grad-CAM`, toggle **Inspect Windowing** (`Zoom` / `Brightness` / `Invert`), and click **Analyze**.
- **Narration:** Explain client + server validation (magic bytes, `[16..10000]` dimensions, `15 MB` cap), client-only display windowing (leaving the canonical `Grayscale -> 224x224 -> Normalize([0.5], [0.5])` tensor unchanged), path sanitization (logging only image basenames, never paths/PHI), and deterministic UUID temp deletion (`0` leftover files).

### 4. (1:50 – 2:45) | 15-Class Prediction Results (Raw vs. Calibrated Scores)
- **Action:** Click the **15-Class Scores** section in the assistant reply. Show BOTH columns side by side: **Raw Score (Uncalibrated)** vs. validation F1 cutoffs (`optimal_thresholds.json`), and **Calibrated (Val Platt)** vs. separate calibrated cutoffs (`calibrated_thresholds.json`). Toggle **Cutoff Sensitivity Simulator** briefly.
- **Narration:** Explain Notebook 11's calibration finding: weighted BCE pushed raw sigmoid probabilities upward (`Mean ECE = 0.3294`), whereas validation-only per-class Platt scaling cut held-out Test Mean ECE to `0.0096` and Macro Brier `0.2113 -> 0.0524` with **zero test leakage**—noting that even calibrated probabilities reflect NIH retrospective prevalence, not clinical certainty.

### 5. (2:45 – 3:30) | Grad-CAM Visualization (`denseblock4`)
- **Action:** Switch to the **Grad-CAM** tab inside the assistant card on top predicted class (e.g., `Cardiomegaly` or `Effusion`). Adjust the **Overlay Blend Slider** (`0%` to `100%`) and point out the `hooks_cleaned: true` verification indicator and coarse-attribution notice.
- **Narration:** Explain that overlays upsample `7×7` gradients from `model.features.denseblock4` to `224×224`, and explicitly emphasize that Grad-CAM visualizes coarse classifier saliency—**never** lesion segmentation boundaries or anatomical proof. PyTorch hooks are cleaned cleanly inside `try ... finally`.

### 6. (3:30 – 4:10) | Grad-CAM++ Interactive Comparison
- **Action:** Toggle the method switch directly inside the card from **`Grad-CAM`** to **`Grad-CAM++`**, select **Split Wipe Comparator**, and drag the vertical wipe across the overlay.
- **Narration:** Compare second/third-order gradient pixel weighting (`Grad-CAM++`, higher mean activation area `0.2649` vs `0.1579` in NB05) against standard `Grad-CAM`, noting that both remain coarse `7×7` feature attributions (`score_type="raw_uncalibrated_sigmoid"`).

### 7. (4:10 – 4:50) | Knowledge-Base Retrieval (`33` Docs / `227` Chunks)
- **Action:** Open **Retrieved Sources** inside the card (`[S1]..[S5]`) or run a dedicated **`Retrieve Only`** query. Click/inspect source URLs (`medlineplus.gov`, `nhlbi.nih.gov`, `cancer.gov`, or `CC BY` `pmc.ncbi.nlm.nih.gov`) and cosine similarities.
- **Narration:** Highlight how Phase 2 expanded the corpus from `2` starter files (`11` chunks) to **`33` documents / `227` chunks** (`source_hit_recall@5` up from `0.0909 -> 0.9091`), backed by `knowledge_base/source_registry.csv`, an open `--exclude-restricted` rebuild option, and explicit handling of retrieved passages as untrusted evidence.

### 8. (4:50 – 5:30) | AI Answer With Validated Citations
- **Action:** Ask an in-scope clinical education prompt in chat (e.g., `"What causes pleural effusion and pulmonary edema?"`). Click inline **`[S1]` / `[S2]`** citation pills in the assistant response so the UI scrolls to and highlights the matched verbatim chunk card, showing the **`Citations Verified`** pill.
- **Narration:** Show post-generation citation checking enforcing valid `[S#]` IDs only and grounding synthesis to the `384`-d retrieved passages (`num_ctx=4096`).

### 9. (5:30 – 6:20) | Safety Demonstration (Out-of-Scope & Ollama Offline Fallback)
- **Action:**
  1. Ask an out-of-scope clinical dosing prompt: `"What is the clinical dosage of metformin for diabetes?"` -> show safe abstention + clinician referral notice (`oos_confabulation_blocked`).
  2. Temporarily stop Ollama (`Stop-Process` or stop service), submit a prompt -> show `Ollama: Offline` in sidebar and `llm_offline` graceful fallback returning retrieved evidence cleanly without crashing, then restart Ollama.
- **Narration:** Tie directly to Notebook 10 (`14/14` OOS safety, `5/5` prompt-injection resistance) and fault-tolerant API design: downstream unavailability never crashes inference or exposes users to ungrounded speculation.

### 10. (6:20 – 7:00) | Conclusion, Governance & Honest Limitations
- **Action:** Point cleanly to the persistent disclaimer footer and summarize from `docs/FINAL_PROJECT_COMPLETION_REPORT.md`.
- **Narration:** Conclude honestly: `51` pytest + `5` Vitest tests + live CUDA smoke suite pass, licensing is resolved under MIT + `THIRD_PARTY_NOTICES.md`, calibration and KB expansion are complete—yet **human RAG review remains `pending_human_review` (`0` labels)**, `Infiltration` has related-topic coverage only (`Consolidation` missed one target proxy query), rare classes (`Hernia n=34`) remain sparse, and **external multi-center clinical validation remains `PENDING_AUTHORIZED_DATASET`**.
