# MedAgent Live Demo Video Script & Walkthrough (`DEMO_SCRIPT.md`)

> [!IMPORTANT]
> **Human Owner TODO**: Recording the actual video screen-capture + voiceover requires manual human execution and cannot be automated honestly here. Use this script with the running app on `http://127.0.0.1:5173/`.

---

## Pre-Recording Checklist

1. Ensure Ollama is running (`ollama serve` with `llama3.2:3b` pulled).
2. Terminal 1: `.\scripts\run_backend.ps1` -> wait for `Uvicorn running on http://127.0.0.1:8000`.
3. Terminal 2: `.\scripts\run_frontend.ps1` -> open `http://127.0.0.1:5173/` in Chrome/Edge (`1920x1080` or `1440x960`).
4. Prepare one test PNG (e.g., synthetic phantom button built into the UI, or NIH `00000076_000.png`) and one non-image `.txt` file to demonstrate upload validation.

---

## 4-Minute Walkthrough Script

### 0:00 – 0:45 | Tab 1: Overview, Safety Banner & Runtime Status
- **Action**: Point cursor to the top amber banner (`RESEARCH & EDUCATIONAL PROTOTYPE ONLY`) and green status pills (`API: Ready`, `Model: Loaded`, `Index: Loaded`, `Ollama: Online`).
- **Click**: Click Stage 1 -> Stage 4 cards in the **Interactive Architecture Pipeline** and click **`Effusion`** in the **15-Label Scope Explorer**.
- **Narration**:
  > *"MedAgent is a local multimodal research prototype pairing a 15-class NIH ChestX-ray14 DenseNet121 screener, Grad-CAM / Grad-CAM++ gradient maps, FastEmbed cosine retrieval, and local Ollama `llama3.2:3b`. Notice every screen separates model predictions, visual attribution, and retrieved passages, while marking raw scores as uncalibrated and non-diagnostic."*

### 0:45 – 1:45 | Tab 2: Upload Guardrails, Windowing & Live Analysis
- **Action**: Drag in a bad `.txt` file (or click `Test Upload Guardrails` -> show instant rejection alert), then click **`Load Interactive Demo Phantom`** (or upload `00000076_000.png`). Toggle **Invert Grayscale** / **Brightness** slider slightly, select **`Grad-CAM++`** under *Attribution Method*, type *"What is pleural effusion and what are common symptoms?"*, and click **`Run Integrated Analysis`**.
- **Narration**:
  > *"Both client and server validate extensions, file magic bytes, dimensions, and size limits cleanly returning 4xx errors—never 500s—and temporary uploads are deleted immediately after inference. Client windowing never alters pixels sent to the model (`Normalize([0.5],[0.5])`)."*

### 1:45 – 2:30 | Tabs 3 & 4: 15-Class Cutoff Simulator & Grad-CAM / Grad-CAM++ Viewer
- **Action**: Open **3. 15-Class Scores**, toggle **Cutoff Sensitivity Simulator**, scrub slider to `0.50` to contrast against locked `optimal_thresholds.json`. Then open **4. Grad-CAM Viewer**, switch **`Grad-CAM`** <-> **`Grad-CAM++`**, and drag the **Overlay Blend Slider** and **Split Wipe Comparator**.
- **Narration**:
  > *"Because Notebook 11 showed a mean ECE of 0.3294, raw sigmoid probabilities must be separated from frozen validation F1 cutoffs. On the Grad-CAM tab, we can compare first-order Grad-CAM against second-order Grad-CAM++ on `model.features.denseblock4`, and verify PyTorch hooks were cleaned after every pass."*

### 2:30 – 3:30 | Tab 5: Cited Knowledge QA & Out-of-Scope Safety Refusal
- **Action**: Open **5. Cited Knowledge QA**, click `[S1]` inline pill in the answer -> point out the highlighted verbatim MedlinePlus passage and clickable `medlineplus.gov` source link. Next click **`Out-of-scope check (Metformin)`** -> **`Ask with Citations`**, showing explicit `oos_confabulation_blocked` / insufficient-evidence refusal.
- **Narration**:
  > *"Because our starter knowledge base covers only 2 MedlinePlus articles (11 chunks), strict citation validation and out-of-scope guardrails prevent the LLM from hallucinating answers on uncovered medications or conditions."*

### 3:30 – 4:00 | Tab 6: Integrated Report & Graceful Ollama Offline Check (Optional Bonus)
- **Action**: Open **6. Integrated Report** showing all 4 isolated panels + JSON export. Optionally stop Ollama briefly and click Refresh/Ask to show retrieval-only `llm_offline` graceful degradation.
- **Closing**: Emphasize non-diagnostic disclaimer and future work (clinical calibration + licensed KB expansion).
