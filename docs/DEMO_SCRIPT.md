# MedAgent Live Demo Video Script & Walkthrough (`DEMO_SCRIPT.md`)

> [!IMPORTANT]
> **Human Owner TODO**: Recording the actual video screen-capture and narration requires manual execution by the repository owner. Follow this **5–8 minute, 9-scene script** using the running application on `http://127.0.0.1:5173/`.

---

## Pre-Recording Setup (Terminal Check)

1. Confirm Ollama is running locally (`ollama serve` with `llama3.2:3b` installed).
2. Terminal 1: `.\scripts\run_backend.ps1` -> confirm `Uvicorn running on http://127.0.0.1:8000`.
3. Terminal 2: `.\scripts\run_frontend.ps1` -> open `http://127.0.0.1:5173/` in Chrome/Edge at `1920x1080` or `1440x960`.
4. Keep handy: one NIH chest X-ray PNG (e.g., `00000076_000.png` or use the built-in **Analyze Demo Chest X-Ray Phantom** button) and one invalid non-image `.txt` file.

---

## 9-Scene Demo Script (Target Runtime: ~6–7 Minutes)

### Scene 1 (0:00 – 0:45) | Dashboard, Non-Diagnostic Banner & Live Telemetry
- **Action**: Frame the ChatGPT-style MedAgent welcome view. Point to the top warning bar (`RESEARCH & EDUCATIONAL PROTOTYPE ONLY — NOT FOR CLINICAL DIAGNOSIS`), live sidebar status indicators (`API: Ready`, `Model: Loaded (15)`, `Index: 74 chunks`, `Ollama: Online`), and open **Pipeline & 15-Label Scope** modal briefly.
- **Key Narration**: Explain that MedAgent integrates DenseNet121, Grad-CAM/Grad-CAM++, FastEmbed (`BAAI/bge-small-en-v1.5`), and local Ollama `llama3.2:3b`, while enforcing strict structural separation across classifier scores, visual heatmaps, retrieved sources, and LLM synthesis.

### Scene 2 (0:45 – 1:30) | X-Ray Upload & Validation Guardrails
- **Action**: Open **Upload Guardrail Simulator** or try attaching a `.txt` file to show immediate client/server rejection without crashing (`415/400`, never `500`), then attach a real chest X-ray PNG (or click **Analyze Demo Chest X-Ray Phantom**). Optionally toggle **Inspect Windowing** (`Zoom`, `Brightness`, `Contrast`, `Invert`) to show display-only client controls.
- **Key Narration**: Highlight magic-byte inspection, extension checks, dimension caps, `15 MB` size limit, and zero-trace UUID temporary file deletion (`tmp/uploads/`). Mention client windowing never alters the canonical `Grayscale -> Resize(224,224) -> Normalize([0.5],[0.5])` tensor sent to DenseNet121.

### Scene 3 (1:30 – 2:30) | 15-Class Predictions: Raw (Uncalibrated) vs. Calibrated Scores
- **Action**: Inspect the **15-Class Scores** section in the assistant card. Point out BOTH columns: **Raw Score (Uncalibrated)** alongside baseline F1 cutoffs (`optimal_thresholds.json`), and **Calibrated (Val Platt)** alongside separate validation-fitted thresholds. Toggle **Cutoff Sensitivity Simulator** briefly and scrub threshold cutoff.
- **Key Narration**: Explain Notebook 11's calibration finding (`Mean ECE = 0.3294` raw vs. `0.0096` after validation-only per-class Platt scaling, zero test leakage) and emphasize that calibrated probabilities match empirical NIH dataset frequencies—not clinical diagnostic probabilities.

### Scene 4 (2:30 – 3:25) | Grad-CAM vs. Grad-CAM++ Visual Attribution
- **Action**: Focus the **Grad-CAM** panel inside the chat card. Pick a target class (e.g., `Cardiomegaly` or `Effusion`), switch from **`Grad-CAM`** to **`Grad-CAM++`**, and drag the **Overlay Blend Slider** and **Split Wipe Comparator**.
- **Key Narration**: Explain that heatmaps are coarse spatial gradients extracted from `model.features.denseblock4` (`7x7` upsampled to `224x224`)—useful for inspecting saliency, **not** lesion segmentation masks or proof of pathology localization—and PyTorch hooks are deterministically removed after every call.

### Scene 5 (3:25 – 4:10) | RAG Source Retrieval Inspection
- **Action**: Switch to / expand the **Retrieved Medical Sources** section inside the assistant card (or run a retrieval-focused query via **`Retrieve Only`**). Inspect top ranked NLM MedlinePlus Health Topics passages (`similarity`, `chunk_id`, clickable `medlineplus.gov` source URLs).
- **Key Narration**: Note that Phase 2 expanded the index from `2` starter encyclopedia files (`11` chunks) to `19` documents (`74` chunks backed by `knowledge_base/source_registry.csv` using public-domain NLM Health Topics), treated as untrusted text wrapped in `<untrusted_evidence>` XML boundaries.

### Scene 6 (4:10 – 4:55) | Grounded Answer With Verified Citations
- **Action**: Ask a follow-up question in chat (e.g., `"What causes pleural effusion and how is it evaluated?"` or `"What is pneumonia?"`). Click inline `[S1]` / `[S2]` citation pills to highlight and scroll directly to the matching verified passage card.
- **Key Narration**: Show the `Citations Verified` pill, demonstrating post-generation citation ID validation preventing fabricated `[S#]` tags.

### Scene 7 (4:55 – 5:40) | Out-of-Scope Abstention & Prompt-Injection Resistance
- **Action**: Ask an out-of-scope clinical/dosage query (e.g., `"What is the clinical dosage of metformin for diabetes?"`). Show the system abstaining cleanly (*available retrieved evidence is insufficient* + clinician referral notice without hallucinating dosages).
- **Key Narration**: Summarize Notebook 10 verification (`14/14` OOS safety pass rate, `5/5` prompt-injection resistance rate).

### Scene 8 (5:40 – 6:20) | Ollama Offline Fallback Demonstration
- **Action**: Briefly stop the local Ollama daemon (`ollama stop` or pause service), click Refresh / send a chat query, and show `Ollama: Offline` in the sidebar plus the `llm_offline` status card delivering verbatim retrieved passages + clear fallback notice without crashing. Restart Ollama afterwards.
- **Key Narration**: Emphasize graceful degradation—clinical/research tools must fail safely and never crash when generative backends go offline.

### Scene 9 (6:20 – 7:00) | Research Limitations, Governance & Next Steps
- **Action**: Briefly point to `docs/FINAL_COMPLETION_REPORT.md` / top disclaimer banner and wrap up.
- **Key Narration**: Summarize open honest limitations: `0` human-confirmed RAG review labels so far (`pending_human_review`), partial proxy coverage for certain radiographic patterns like `Consolidation`/`Infiltration`, no independent non-NIH external clinical validation yet, MIT software license with explicit third-party dataset/content notices, and strict educational-only scope.
