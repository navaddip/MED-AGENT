# MedAgent Data Governance & Asset Acquisition Guide

This document defines privacy, data-splitting, artifact non-redistribution controls, open-content hygiene, and fresh-clone acquisition rules for MedAgent.

---

## 1. De-Identification & PHI Handling
- **Source Dataset:** All training, validation, and testing images originate from the publicly de-identified **NIH ChestX-ray14** dataset (`112,120` frontal chest radiographs; `30,805` numeric `Patient ID`s with names and dates removed by the NIH Clinical Center).
- **Runtime Upload Privacy:**
  - User-uploaded radiographs are saved strictly under `tmp/uploads/` using randomized UUID filenames (`uuid4`) and deleted inside a `finally` block immediately after inference/explanation finishes.
  - Application logs and JSON responses never log raw image bytes, base64 payloads, internal temporary UUID paths, or personally identifiable metadata.
  - No database, user-account table, or persistent clinical archive is created by MedAgent.

---

## 2. Dataset Split Integrity & Anti-Leakage Controls
- **Patient-Wise Splitting:** `data/processed/train_metadata.csv` (`78,566` scans / `21,563` patients), `validation_metadata.csv` (`16,106` scans / `4,621` patients), and `test_metadata.csv` (`17,448` scans / `4,621` patients) enforce strict zero patient overlap (`outputs/robustness/split_integrity_report.json`: `train_val = 0`, `train_test = 0`, `val_test = 0` overlaps; runtime guard `verify_patient_splits_disjoint`).
- **Validation-Only Fitting:**
  - Raw F1 thresholds (`outputs/evaluation/optimal_thresholds.json`) and Platt calibration parameters (`outputs/calibration/calibration_parameters.json`, `calibrated_thresholds.json`) are fitted **strictly on validation data** (`_assert_validation_split_only`).
  - Held-out test logits/targets (`outputs/validation/test_logits.npy`, `test_targets.npy`) are accessed strictly once for final frozen evaluation.

---

## 3. Excluded Repository Assets & How Authorized Users Obtain Them

Large binaries, raw patient radiographs, and trained checkpoints are excluded from Git via [`.gitignore`](../.gitignore):

| Local Asset | Why Excluded from Git | Authorized Acquisition Procedure |
|---|---|---|
| `data/raw/images/` (`~42 GB` PNGs) | Large size + NIH Clinical Center primary source governance | Download from NIH Box (`https://nihcc.app.box.com/v/ChestXray-NIHCC`) and extract `images_001`..`images_012` under `data/raw/images/`. Cite Wang et al. (CVPR 2017). |
| `models/checkpoints/best_model.pth` (`~84.5 MB`) & `models/final_densenet121.pth` | Binary size + NIH ChestX-ray14 derivative weight governance | Train reproducibly via `notebooks/02_data_preprocessing.ipynb` → `notebooks/03_model_training.ipynb` (or `scripts/train_densenet_experiments.py`) → `notebooks/04_model_evaluation.ipynb`; see [`MODEL_WEIGHTS_DISTRIBUTION.md`](MODEL_WEIGHTS_DISTRIBUTION.md). |
| `.venv/`, `frontend/node_modules/` | Local reproducible environments | Create venv and install `requirements.txt` (`+` optional PyTorch/CUDA) and run `cd frontend && npm ci`. |
| Ollama `llama3.2:3b` weights | Meta Llama 3.2 Community License binary | Install Ollama (`https://ollama.com`) and run `ollama pull llama3.2:3b`. |
| FastEmbed cache (`BAAI/bge-small-en-v1.5`) | ONNX weights downloaded on demand | Cached automatically on first run (`HF_HUB_DISABLE_XET=1` recommended when XET storage is blocked). |
| Open Knowledge Corpus (`31` docs / `216` chunks) | Tracked in clean open form; also reproducible via scripts | Rebuilt via `python scripts/fetch_nlm_health_topics.py`, `python scripts/fetch_kb_expansion_sources.py`, and `python scripts/rebuild_knowledge_index.py --no-backup`. |

---

## 4. Open-Content Removal of Legacy Restricted Material
- Two previously included starter encyclopedia files (`atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt` from A.D.A.M., Inc. / Ebix `/ency/`) and their derived baseline snapshot (`backups/vector_index_baseline/`) were **removed from the current working tree, `source_registry.csv`, `processed/`, and `vector_index/`** in Phase 6 (`docs/CONTENT_GOVERNANCE_AUDIT.md`).
- The active knowledge base now contains strictly **`31` verified public-domain (`NLM`, `NHLBI`, `NCI`), `CC BY 2.0/4.0`, and `MIT` files (`216` chunks)**.
- Note: Removing files from HEAD does **not** rewrite historical Git commits (`cd42ea8`..`5bc9b55`); see [`CONTENT_GOVERNANCE_AUDIT.md`](CONTENT_GOVERNANCE_AUDIT.md) for the owner-gated `git filter-repo` procedure.

---

## 5. Untrusted Content & Human Review Governance
- Retrieved passages are treated as **untrusted external context** inside `GroundedAnswerGenerator` (`app/services/answer_generator.py`), wrapped in `<untrusted_evidence>` XML boundaries, scrubbed for prompt-injection directives, and checked by strict `[S#]` citation validation.
- Human RAG annotation sheets under `evaluation/human_review/` (`relevance_review_v2.csv`, `grounding_review_v2.csv`) remain blank (`status: pending_human_review`) until qualified human reviewers supply real annotations; LLM-generated labels are prohibited.
