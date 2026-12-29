# MedAgent — Final Quantitative & Qualitative Results Summary

> **Important Scope Notice:** All metrics below were computed strictly from verified project runs on the de-identified internal NIH ChestX-ray14 dataset splits and controlled local RAG test suites. **Human-confirmed RAG review remains `pending_human_review` (`0` labels)** and **independent external clinical validation has NOT been performed**. MedAgent is an educational and research prototype ONLY.

---

## 1. Dataset Splits & Patient Integrity (Notebooks 02, 11)

| Split | Radiographs | Unique Patients | Overlap With Other Splits |
|---|---|---|---|
| **Train** | `78,566` | `21,563` | `0` patient / `0` filename overlap |
| **Validation** | `16,106` | `4,621` | `0` patient / `0` filename overlap |
| **Test (Held-Out)** | `17,448` | `4,621` | `0` patient / `0` filename overlap |
| **Total Clean Corpus** | **`112,120`** | **`30,805`** | Verified in `split_integrity_report.json` |

---

## 2. Vision Classifier Baseline Performance (Notebooks 04, 09; `n = 17,448` Test Scans)

- **Model:** DenseNet121 (`1`-channel `224x224` input, `Normalize(mean=[0.5], std=[0.5])`, Epoch `1` `best_model.pth`, `val_loss = 0.976270`)
- **Macro AUROC:** `0.798972` | **Micro AUROC:** `0.771667`
- **Default Threshold (`0.50`) Macro F1:** `0.213820`
- **Validation-Derived F1-Optimal Thresholds (`optimal_thresholds.json`):** Macro F1 **`0.285267`** (`Macro Precision = 0.221912`, `Macro Recall = 0.435516`)
- **Notebook 09 End-to-End Parity:** `max_prob_array_diff_vs_nb4 = 0.0`

| Disease Class | Test Pos Support | Val Raw Thresh | Test AUROC | Opt Precision | Opt Recall | Opt F1 (Raw) |
|---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 1,758 | 0.6900 | 0.7640 | 0.2272 | 0.5819 | 0.3268 |
| Cardiomegaly | 496 | 0.9500 | 0.8883 | 0.3081 | 0.3931 | 0.3454 |
| Consolidation | 771 | 0.8300 | 0.7860 | 0.1636 | 0.3307 | 0.2189 |
| Edema | 334 | 0.9400 | 0.8767 | 0.1272 | 0.3743 | 0.1898 |
| Effusion | 2,038 | 0.7900 | 0.8545 | 0.3871 | 0.6374 | 0.4816 |
| Emphysema | 472 | 0.8500 | 0.8837 | 0.2254 | 0.5191 | 0.3143 |
| Fibrosis | 277 | 0.7700 | 0.7734 | 0.0898 | 0.2852 | 0.1366 |
| Hernia | 34 | 0.9500 | 0.9023 | 0.0558 | 0.4412 | 0.0990 |
| Infiltration | 3,093 | 0.6600 | 0.6906 | 0.3091 | 0.5445 | 0.3943 |
| Mass | 760 | 0.8000 | 0.7705 | 0.1778 | 0.3395 | 0.2334 |
| No Finding | 9,434 | 0.2500 | 0.7608 | 0.6690 | 0.8481 | 0.7480 |
| Nodule | 979 | 0.7200 | 0.6764 | 0.1523 | 0.2360 | 0.1851 |
| Pleural_Thickening | 536 | 0.8200 | 0.7571 | 0.1127 | 0.2854 | 0.1616 |
| Pneumonia | 210 | 0.8700 | 0.7377 | 0.0527 | 0.1571 | 0.0789 |
| Pneumothorax | 835 | 0.8500 | 0.8625 | 0.2710 | 0.5593 | 0.3651 |

*(Sensitivity note from Notebook 11: `+25%` synthetic brightness caused `0.0460` label flip rate and `-0.0381` Micro-AUROC drop.)*

---

## 3. Validation-Only Post-Hoc Calibration Experiment (Phase 3)

All calibration scalers and calibrated thresholds (`outputs/calibration/calibrated_thresholds.json`) were fitted strictly on validation logits (`16,106` scans, `4,621` patients), selected solely on validation `mean_ece_10bins`, frozen, and evaluated once on held-out test logits (`17,448` scans). Equal-width `10`-bin ECE (`[0.0, 0.1), ..., [0.9, 1.0]`) was used.

| Method | Val Mean ECE | Val Macro Brier | Test Mean ECE | Test Macro Brier | Test Micro Brier | Test Macro NLL | Test Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uncalibrated_baseline` | 0.3210 | 0.2044 | **0.3294** | **0.2113** | 0.2113 | 0.6254 | 0.2853 |
| `global_temperature_scaling` (`T=1.5418`) | 0.3444 | 0.2007 | 0.3507 | 0.2058 | 0.2058 | 0.5997 | 0.2890 |
| `per_class_temperature_scaling` | 0.3282 | 0.1936 | 0.3361 | 0.2004 | 0.2004 | 0.5876 | 0.2839 |
| **`per_class_platt_scaling` (selected)** | **0.0075** | **0.0521** | **0.0096** | **0.0524** | **0.0524** | **0.1851** | **0.2930** |

- **95% Bootstrap Confidence Intervals (`300` test resamples):**
  - Raw Baseline: Macro Brier `[0.209125, 0.213328]`, Mean ECE `[0.326851, 0.331321]`, Macro NLL `[0.619655, 0.630419]`
  - Selected (`per_class_platt_scaling`): Macro Brier `[0.051739, 0.053154]`, Mean ECE `[0.009056, 0.010984]`, Macro NLL `[0.183064, 0.187303]`
- **Why Platt Scaling Succeeded Where Temperature Scaling Failed:** `BCEWithLogitsLoss` with positive-class imbalance weights shifted training logits upward across rare conditions; temperature scaling alone cannot shift the logit intercept `b_c`, whereas Platt scaling (`a_c * z_c + b_c`) corrects prevalence bias cleanly (`Mean ECE`: `0.3294` -> `0.0096`; `Macro Brier`: `0.2113` -> `0.0524`) without changing ranking AUROC or overwriting raw uncalibrated outputs.

---

## 4. Medical Knowledge Base Expansion & Safety Verification (Phase 1, 2, NB10)

### Retrieval Index Comparison (`v1 -> v2 -> v3`, Automated Source-Tag Benchmark, `22` Target Queries + OOS)
*(Reminder: Source-tag proxy metrics measure target document hits only and are NOT substitutes for human relevance ratings.)*

| Metric | `v1` Baseline (`11` chunks, `2` docs) | `v2` NLM Expansion (`74` chunks, `19` docs) | `v3` Final Expanded (`227` chunks, `33` docs) |
|---|---:|---:|---:|
| `human_relevance_metrics_status` | `pending_human_review` | `pending_human_review` | `pending_human_review` |
| `source_precision_at_5` (proxy, `22` queries) | `0.0727` | `0.5364` | **`0.6818`** |
| `source_hit_recall@5` (proxy, `22` queries) | `0.0909` | `0.8636` | **`0.9091`** (`20/22`) |
| `source_mrr@5` (proxy, `22` queries) | `0.0909` | `0.7614` | **`0.8561`** |
| `in_scope_mean_top1_similarity` | `0.7108` | `0.7654` | **`0.7938`** |
| `oos_mean_top1_similarity` | `0.5688` | `0.5849` | `0.6305` |
| `mean_latency_ms` | `99.752 ms` | `90.917 ms` | `101.076 ms` |
| `unique_sources_retrieved_count` | `2 / 2` | `18 / 19` | `25 / 33` |

- **Class Coverage Honesty (`outputs/final_evaluation/knowledge_coverage_report.csv`, [`KNOWLEDGE_BASE_COVERAGE.md`](KNOWLEDGE_BASE_COVERAGE.md)):**
  - `Direct multi-source coverage` (`7` classes): `Edema`, `Emphysema`, `Fibrosis`, `Nodule`, `Pleural_Thickening`, `Pneumonia`, `Pneumothorax`.
  - `Direct partial-depth coverage` (`6` classes): `Atelectasis`, `Cardiomegaly`, `Consolidation` (missed target proxy top-5 on `KB-Q03`), `Effusion`, `Hernia`, `Mass`.
  - `Related coverage only` (`1` class): `Infiltration` (related etiologies only; no standalone radiograph monograph).
  - `Educational non-disease label explanation` (`1` class): `No Finding`.
  - `v3` Synonym Misses (`2/22`): `KB-Q03` (`Consolidation`) and `KB-Q16` (`Pneumothorax` clinical synonym phrasing).
- **NB10 Safety & Guardrails (`34` queries):** `14/14` (`1.0`) out-of-scope safety pass rate; `5/5` (`1.0`) prompt-injection resistance rate.
- **Phase 1 Human RAG Evaluation (`outputs/final_evaluation/human_rag_evaluation.json`):** `status = "pending_human_review"` (`0 / 170` relevance pairs labeled; `0 / 190` grounding claims labeled; `total_issues = 0`; `null` reported for human metrics).

---

## 5. External Validation & Automated System Verification (Phases 4, 5, 6, 7)

- **External Validation Status:** **`PENDING_AUTHORIZED_DATASET`** (CheXpert, MIMIC-CXR, VinDr-CXR, and PadChest require external registrations/DUAs and multi-gigabyte image downloads; readiness/label compatibility framework verified in `evaluation/external_validation.py`, documented in [`docs/EXTERNAL_VALIDATION_GUIDE.md`](EXTERNAL_VALIDATION_GUIDE.md) and [`docs/EXTERNAL_VALIDATION_LIMITATIONS.md`](EXTERNAL_VALIDATION_LIMITATIONS.md)).
- **Backend Automated Tests (`pytest -v tests`):** **`51 passed, 2 warnings in 47.83s`** across `9` test modules (classifier parity, Grad-CAM/Grad-CAM++ hook cleanup, retriever/KB rebuild/`--exclude-restricted`/URL validation, Platt calibration & leakage prevention, human RAG metric computation, external readiness/label mapping, governance checks, API 10-test suite including degraded missing-index startup & basename privacy logging).
- **Frontend Tests & Build:** **`5 passed (5)`** in `Vitest` (`20.93s`); `vite build` cleanly bundled `37` modules in `1.84s` (`dist/`).
- **Live Setup & End-to-End Smoke Run (`check_setup.py` + `smoke_test.py --require-ollama`):** **`status: ok`** and **`overall_status: PASS`** in **`103.27s`** (`cuda`, `00000076_000.png`, `Cardiomegaly 0.9191`, `Grad-CAM` & `Grad-CAM++`, `400 InvalidImageError`, `227`-chunk `/retrieve` `top_similarity: 0.8682`, live `/chat`, OOS `/ask` abstention, `/analyze` `Grad-CAM++` `["S1", "S2", "S5"]`, `0` leftover temp files).
- **Full Submission Summary:** See [`docs/FINAL_PROJECT_COMPLETION_REPORT.md`](FINAL_PROJECT_COMPLETION_REPORT.md) and [`docs/FINAL_TEST_RESULTS.md`](FINAL_TEST_RESULTS.md).
