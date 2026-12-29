# MedAgent Data Governance & Asset Acquisition Guide

This document defines privacy, data-splitting, artifact non-redistribution controls, open-release hygiene, and fresh-clone acquisition rules for MedAgent.

---

## 1. De-Identification & PHI Handling
- **Source Dataset:** All training, validation, and testing images originate from the publicly de-identified **NIH ChestX-ray14** dataset (`112,120` frontal chest radiographs; `30,805` numeric `Patient ID`s with names and dates removed by the NIH Clinical Center).
- **Runtime Upload Privacy:**
  - User-uploaded radiographs are saved strictly under `tmp/uploads/` using randomized UUID filenames (`uuid4`) and deleted inside a `finally` block immediately after inference/explanation finishes.
  - Application logs and JSON responses must **never** log raw image bytes, base64 payloads, original filenames containing patient identifiers, or personally identifiable metadata. (`app/main.py` strips internal temporary UUID paths and preserves only display validation bounds.)
  - No database, user-account table, or persistent clinical archive is created by MedAgent.

---

## 2. Dataset Split Integrity & Anti-Leakage Controls
- **Patient-Wise Splitting:** `data/processed/train_metadata.csv` (`78,566` scans / `21,563` patients), `validation_metadata.csv` (`16,106` scans / `4,621` patients), and `test_metadata.csv` (`17,448` scans / `4,621` patients) enforce strict zero patient overlap (`outputs/robustness/split_integrity_report.json`: `train_val = 0`, `train_test = 0`, `val_test = 0` overlaps).
- **Frozen Model & Validation-Only Tuning:**
  - Raw classification thresholds (`outputs/evaluation/optimal_thresholds.json`) and Platt calibration parameters (`outputs/calibration/calibration_parameters.json`, `calibrated_thresholds.json`) are fitted **strictly on validation data** with programmatic overlap assertions (`_assert_validation_split_only`).
  - Held-out test logits/targets (`outputs/validation/test_logits.npy`, `test_targets.npy`) are accessed strictly once for final frozen evaluation.

---

## 3. Excluded Repository Assets & How Authorized Users Obtain Them

Large binaries, raw patient radiographs, and trained checkpoints are excluded from Git via `.gitignore`:

| Local Asset | Why Excluded from Git | Authorized Acquisition Procedure |
|---|---|---|
| `data/raw/images/` (`~42 GB` PNGs) | Large size + NIH Clinical Center primary source governance | Download from NIH Box (`https://nihcc.app.box.com/v/ChestXray-NIHCC`) and extract `images_001`..`images_012` under `data/raw/images/`. Cite Wang et al. (CVPR 2017). |
| `models/checkpoints/best_model.pth` (`~84.5 MB`) & `models/final_densenet121.pth` | Binary size + NIH ChestX-ray14 derivative research weight scope | Obtain via authorized project release bundle or train reproducibly via Notebooks `02_data_preprocessing.ipynb` -> `03_model_training.ipynb` -> `04_model_evaluation.ipynb`. |
| `.venv-1/`, `frontend/node_modules/` | Local reproducible environments | Recreate via `pip install -r requirements.txt` and `cd frontend && npm ci`. |
| Ollama `llama3.2:3b` weights | Meta Llama 3.2 Community License binary | Install Ollama (`https://ollama.com`) and run `ollama pull llama3.2:3b`. |
| FastEmbed cache (`BAAI/bge-small-en-v1.5`) | ONNX weights downloaded on demand | Cached automatically on first run (`HF_HUB_DISABLE_XET=1` recommended on restricted XET networks). |
| Public Knowledge Corpus (`knowledge_base/raw_docs/`) | Reproducible public-domain NLM/NIH + pure `CC BY` excerpts | Refetch cleanly via `python scripts/fetch_nlm_health_topics.py` + `python scripts/fetch_kb_expansion_sources.py`. |

---

## 4. Restricted Legacy `/ency/` Non-Redistribution Policy & Git Hygiene

> **Audit Finding (Phase 5):** Two pre-existing starter files (`knowledge_base/raw_docs/atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`) originate from the copyrighted third-party **A.D.A.M., Inc. / Ebix** Medical Encyclopedia (`/ency/`), which prohibits redistribution or reuse without written permission. Their extracted chunk text also remains embedded inside legacy baseline artifacts (`knowledge_base/backups/vector_index_baseline/`, `knowledge_base/processed/`, and active `knowledge_base/vector_index/` unless rebuilt with `--exclude-restricted`).

Because both starter `/ency/` files and legacy index snapshots are currently present in historical Git commits on `main`, observe these rules:
1. **Repository Local Policy:** Do **not** bundle or redistribute `atelectasis_medlineplus.txt`, `pleural_effusion_medlineplus.txt`, or `vector_index_baseline/` in public release archives or external research packages.
2. **Open-Distribution Index Rebuild:** Always build clean redistributable KB artifacts using:
   ```powershell
   .venv-1\Scripts\python.exe scripts/rebuild_knowledge_index.py --exclude-restricted
   ```
   This reads `knowledge_base/source_registry.csv`, automatically omits all `restricted_*` rows (`LEGACY-ENCY-01..02`), and indexes only the 31 verified public-domain (`NLM`, `NHLBI`, `NCI`), `CC BY 2.0/4.0`, and MIT educational sources (`0` `/ency/` URLs).
3. **Owner Pre-Release Git Untracking Steps (Human Review Required):** If preparing a clean public repository mirror/release:
   - Untrack the restricted raw files and derived chunks with explicit owner confirmation (`git rm --cached knowledge_base/raw_docs/atelectasis_medlineplus.txt knowledge_base/raw_docs/pleural_effusion_medlineplus.txt` and `git rm -r --cached knowledge_base/backups/vector_index_baseline/`), rebuild `knowledge_base/vector_index/` with `--exclude-restricted`, update `tests/test_retriever.py` line 42 (`atelectasis_medlineplus.txt` -> `collapsed_lung_nlm_topic.txt`), and consider history cleaning (`git filter-repo`) if historical `/ency/` blobs must be purged from public Git history.

---

## 5. Untrusted Content & Human Review Governance
- All passages retrieved from `knowledge_base/` are treated as **untrusted external context** inside `GroundedAnswerGenerator` (`app/services/answer_generator.py`), delimited by `<untrusted_evidence>` XML tags, scrubbed for prompt-injection directives, and checked by strict `[S#]` citation validation.
- Human RAG ground-truth columns under `evaluation/human_review/` (`relevance_review_v1.csv`, `grounding_review_v1.csv`) stay blank (`status: pending_human_review`) until human reviewers supply real annotations; LLM-generated synthetic judgments are prohibited.
