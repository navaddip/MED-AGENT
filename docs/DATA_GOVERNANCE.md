# MedAgent Data Governance & Asset Acquisition Guide

This document defines privacy, data-splitting, artifact non-redistribution, and fresh-clone acquisition rules for MedAgent.

---

## 1. De-Identification & PHI Handling
- **Source Dataset:** All training, validation, and testing images originate from the publicly de-identified **NIH ChestX-ray14** dataset (`112,120` frontal chest radiographs; `30,805` synthetic numeric `Patient ID`s with names/dates removed by NIH Clinical Center).
- **Runtime Upload Privacy:**
  - User-uploaded radiographs are stored strictly inside `tmp/uploads/` using randomized UUID filenames (`uuid4`) and deleted inside a `finally` block immediately after inference/explanation finishes.
  - Application logs (`uvicorn`, structured API responses) must **never** persist raw image bytes, base64 payloads, original patient identifiers, or personally identifiable filenames.
  - No database, user-account table, or persistent clinical archive is created by MedAgent.

---

## 2. Dataset Split Integrity & Anti-Leakage Controls
- **Patient-Wise Splitting:** `data/processed/train_metadata.csv` (`78,566` scans / `21,563` patients), `validation_metadata.csv` (`16,106` scans / `4,621` patients), and `test_metadata.csv` (`17,448` scans / `4,621` patients) enforce strict zero patient overlap (`outputs/robustness/split_integrity_report.json`: `train_val = 0`, `train_test = 0`, `val_test = 0` overlaps).
- **Frozen Model & Validation-Only Tuning:**
  - Raw classification thresholds (`outputs/evaluation/optimal_thresholds.json`) were fitted strictly on validation predictions.
  - Calibration scaling parameters and calibrated thresholds (`outputs/calibration/`) are fitted strictly on `validation_metadata.csv` with programmatic overlap assertions (`_assert_validation_split_only`) prohibiting test patient overlap.
  - Held-out test logits/targets (`outputs/validation/test_logits.npy`, `test_targets.npy`) are accessed strictly once for final frozen evaluation.

---

## 3. Excluded Repository Assets & How Authorized Users Obtain Them

Large binaries, raw patient radiographs, and trained checkpoints are excluded from Git via `.gitignore`:

| Local Asset | Why Excluded from Git | Authorized Acquisition Procedure |
|---|---|---|
| `data/raw/images/` (`~42 GB` PNGs) | Large size + NIH Clinical Center primary source governance | Download directly from NIH Box (`https://nihcc.app.box.com/v/ChestXray-NIHCC`) and extract `images_001`..`images_012` under `data/raw/images/`. Cite Wang et al. (CVPR 2017). |
| `models/checkpoints/best_model.pth` (`~84.5 MB`) & `models/final_densenet121.pth` | Binary size exceeds Git best practices + trained on NIH ChestX-ray14 | Obtain via instructor/release checkpoint bundle or train reproducibly via Notebooks `02_data_preprocessing.ipynb` -> `03_model_training.ipynb` -> `04_model_evaluation.ipynb`. |
| `.venv-1/`, `frontend/node_modules/` | Reproducible virtual environment / npm packages | Recreate via `pip install -r requirements.txt` and `cd frontend && npm ci`. |
| Ollama `llama3.2:3b` weights | Third-party Meta Llama 3.2 Community License binary | Install Ollama (`https://ollama.com`) and run `ollama pull llama3.2:3b`. |
| FastEmbed cache (`BAAI/bge-small-en-v1.5`) | ONNX weights downloaded on demand | Automatically cached at runtime on first startup (`HF_HUB_DISABLE_XET=1` recommended if HuggingFace XET gateway is restricted). |
| `knowledge_base/raw_docs/*.txt` (Public-domain vs Legacy) | Legacy `ency/` files require A.D.A.M. permission if redistributed | Public-domain NLM Health Topics can be re-fetched reproducibly anytime using `python scripts/fetch_nlm_health_topics.py` + `python scripts/rebuild_knowledge_index.py`. |

---

## 4. Untrusted Content & Retrieval Governance
- All text stored in or retrieved from `knowledge_base/` is treated as **untrusted external text** inside `GroundedAnswerGenerator` (`app/services/answer_generator.py`), wrapped in `<untrusted_evidence>` XML boundaries, scanned for instruction-override patterns, and verified by strict post-generation citation checking.
- Human RAG ground-truth labels (`evaluation/human_review/`) remain empty (`pending_human_review`) until verified human annotators supply real labels; automated LLM-as-judge labels are explicitly disallowed as substitutes.
