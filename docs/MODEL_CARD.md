# MedAgent Model, Calibration & Quantitative Evaluation Card

> [!WARNING]
> **Educational & Research Prototype Only:** All quantitative figures below derive from internal retrospective splits of **NIH ChestX-ray14** (`112,120` images across `30,805` unique patients) and controlled local RAG test suites. **External multi-center clinical validation has NOT been performed**, and **human RAG clinical review remains `pending_human_review` (`0` human labels)**. MedAgent is not cleared or suitable for medical diagnosis.

---

## 1. Model Overview & Dataset Splits

- **Architecture:** `torchvision.models.densenet121` (`1`-channel `conv0` input, `15`-logit multi-label linear head; `6,962,959` parameters; target layer `model.features.denseblock4`).
- **Canonical Preprocessing (`app/services/classifier.py::build_inference_transform`):** Grayscale (`"L"`) -> `Resize((224, 224))` -> `ToTensor()` -> `Normalize(mean=[0.5], std=[0.5])`.
  - Verified bit-for-bit in `outputs/validation/transform_audit.json` (NB09): `max_prob_array_diff_vs_nb4 = 0.0`.
- **Patient-Wise Splits (`outputs/robustness/split_integrity_report.json`):**

| Split | Radiographs | Unique Patients | Cross-Split Overlap | Purpose |
|---|---:|---:|---|---|
| **Train** (`train_metadata.csv`) | `78,566` | `21,563` | `0` patient / `0` filename | Classifier weight optimization |
| **Validation** (`validation_metadata.csv`) | `16,106` | `4,621` | `0` patient / `0` filename | Thresholding, Platt calibration & model selection |
| **Held-Out Test** (`test_metadata.csv`) | `17,448` | `4,621` | `0` patient / `0` filename | Frozen single post-freeze evaluation |
| **Total Corpus** | **`112,120`** | **`30,805`** | Verified Zero Leakage | — |

---

## 2. Held-Out Test Performance (Baseline `best_model.pth`, `n = 17,448`)

From `outputs/evaluation/{evaluation_summary.json, optimized_metrics.csv}` (`Epoch 1` production checkpoint selected by historical `val_loss = 0.976270`):
- **Test Macro AUROC:** **`0.7990`** (`0.798972`) | **Test Micro AUROC:** **`0.7717`** (`0.771667`) | **Test Macro AUPRC:** `0.2427`
- **Fixed `0.50` Threshold Macro F1:** `0.2138` (`Macro Precision = 0.1488`, `Macro Recall = 0.7714`)
- **Validation-Derived `optimal_thresholds.json` Macro F1:** **`0.2853`** (`0.285267`)

| Disease Class | Test Pos Support | Val Raw Thr | Val Cal Thr | Test AUROC | Test AUPRC | Opt Raw F1 (`optimal_thresholds.json`) | Platt `(scale, bias)` | Cal ECE (10 bins) | Cal F1 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Atelectasis | 1,758 | 0.69 | 0.16 | 0.7640 | 0.2495 | 0.3268 | `(0.8162, -2.4294)` | 0.0075 | 0.3343 |
| Cardiomegaly | 496 | 0.95 | 0.14 | 0.8883 | 0.2912 | 0.3454 | `(0.6249, -3.6980)` | 0.0073 | 0.3450 |
| Consolidation | 771 | 0.83 | 0.13 | 0.7860 | 0.1350 | 0.2189 | `(0.9050, -3.3878)` | 0.0070 | 0.2158 |
| Edema | 334 | 0.94 | 0.11 | 0.8767 | 0.1083 | 0.1898 | `(0.5726, -3.6887)` | 0.0084 | 0.1903 |
| Effusion | 2,038 | 0.79 | 0.23 | 0.8545 | 0.4541 | 0.4816 | `(0.8677, -2.3634)` | 0.0105 | 0.4814 |
| Emphysema | 472 | 0.85 | 0.12 | 0.8837 | 0.2836 | 0.3143 | `(0.7393, -3.2692)` | 0.0090 | 0.3133 |
| Fibrosis | 277 | 0.77 | 0.09 | 0.7734 | 0.0856 | 0.1366 | `(0.8572, -3.4283)` | 0.0079 | 0.1388 |
| **Hernia** *(rare)* | **34** | 0.95 | 0.23 | 0.9023 | 0.1974 | 0.0990 | `(0.5480, -4.2403)` | 0.0086 | 0.2174 |
| Infiltration | 3,093 | 0.66 | 0.22 | 0.6906 | 0.3354 | 0.3943 | `(0.6872, -1.7645)` | 0.0149 | 0.3961 |
| Mass | 760 | 0.80 | 0.17 | 0.7705 | 0.1702 | 0.2334 | `(0.7533, -2.8468)` | 0.0126 | 0.2332 |
| No Finding | 9,434 | 0.25 | 0.36 | 0.7608 | 0.7718 | 0.7480 | `(0.7568, +0.2564)` | 0.0127 | 0.7480 |
| Nodule | 979 | 0.72 | 0.11 | 0.6764 | 0.1332 | 0.1851 | `(0.8575, -2.7727)` | 0.0081 | 0.1859 |
| Pleural_Thickening | 536 | 0.82 | 0.11 | 0.7571 | 0.0979 | 0.1616 | `(0.7769, -3.2674)` | 0.0088 | 0.1614 |
| **Pneumonia** *(rare)* | **210** | 0.87 | 0.05 | 0.7377 | **0.0353** | 0.0789 | `(0.4781, -3.9280)` | 0.0094 | 0.0663 |
| Pneumothorax | 835 | 0.85 | 0.16 | 0.8625 | 0.2914 | 0.3651 | `(0.7305, -2.9651)` | 0.0115 | 0.3679 |

---

## 3. Validation-Only Calibration & Rare-Class Limitations

During training, `WeightedRandomSampler` + `BCEWithLogitsLoss(pos_weight = neg/pos)` inflated raw sigmoid probabilities above empirical NIH prevalences (`Mean ECE = 0.3294`, `Macro/Micro Brier = 0.2113`). Fitting parameters strictly on validation logits (`n = 16,106`, patient-overlap assertions enforced in `app/services/calibration.py`) and evaluating once on held-out test logits (`outputs/calibration/calibration_comparison.csv`, `300`-resample bootstrap CIs):

| Method | Val Mean ECE | Val Macro Brier | Test Mean ECE | Test Macro Brier | Test Macro NLL | Test Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| `uncalibrated_baseline` | `0.3210` | `0.2044` | **`0.3294`** (`[0.3269, 0.3313]`) | **`0.2113`** (`[0.2091, 0.2133]`) | `0.6254` | `0.2853` |
| `global_temperature_scaling` (`T = 1.5418`) | `0.3444` | `0.2007` | `0.3507` | `0.2058` | `0.5997` | `0.2890` |
| `per_class_temperature_scaling` | `0.3282` | `0.1936` | `0.3361` | `0.2004` | `0.5876` | `0.2839` |
| **`per_class_platt_scaling` (selected)** | **`0.0075`** | **`0.0521`** | **`0.0096`** (`[0.0091, 0.0110]`) | **`0.0524`** (`[0.0517, 0.0532]`) | **`0.1851`** | **`0.2930`** |

- **Raw vs. Calibrated Strict Separation:** The API & UI always report raw sigmoids (`score_type="raw_uncalibrated_sigmoid"`, `optimal_thresholds.json`) alongside separate validation-fitted Platt probabilities (`calibrated_probability`, `calibrated_thresholds.json`), never overwriting raw scores.
- **Rare-Class Warning (`Hernia` / `Pneumonia`):** Low ECE (`0.0086` / `0.0094`) on sparse labels (`0.19%` / `1.20%` test prevalence) primarily reflects predicting near-zero over the ~`99%` negative background rather than high detection skill (`Pneumonia` test AUPRC = **`0.0353`**, raw Precision = `0.0527`, calibrated F1 = `0.0663`). `Hernia` fails subgroup adequacy across every AP/PA/sex/age slice (`n+ < 30`). Calibration captures NIH retrospective prevalence—never cross-hospital risk.

---

## 4. Training Selection Investigation, Phase 4 Comparison & Notebook 03 Repair

Historical `outputs/training_history.csv` showed `val_loss` rising monotonically (`0.976270` at Ep1 -> `1.175566` at Ep6) while validation Macro AUROC improved (`0.804155` at Ep1 -> `0.816993` at Ep5, `0.815557` at Ep6). Selecting by `val_loss` froze Epoch 1 as `models/checkpoints/best_model.pth`, leaving Epoch 6 (`models/final_densenet121.pth`) unused on disk.

Under matched threshold grid evaluation (`outputs/training_experiments/existing_checkpoints_comparison.json`, validation-only thresholds & Platt fitting), Epoch 6 slightly improves aggregate test scores but reveals a rare-class trade-off (`best_model.pth` kept untouched in production):

| Held-Out Test Metric (`N = 17,448`) | `best_model.pth` (Ep 1, `val_loss` pick) | `final_densenet121.pth` (Ep 6, near `val_auc` peak) | Delta (`Ep6 - Ep1`) |
|---|---:|---:|---:|
| Validation Macro / Micro AUROC | `0.8042` / `0.7802` | `0.8156` / `0.8425` | `+0.0114` / `+0.0623` |
| Held-Out Test Macro / Micro AUROC | `0.7990` / `0.7717` | `0.8021` / `0.8354` | `+0.0031` / `+0.0637` |
| Test Raw / Calibrated Macro F1 *(0.01..0.99 sweep)* | `0.2791` / `0.2930` | `0.3159` / `0.3170` | `+0.0368` / `+0.0240` |
| Test Calibrated Micro F1 | `0.4807` | `0.5073` | `+0.0266` |
| Test Raw / Calibrated Mean ECE (10 bins) | `0.3294` / `0.0096` | `0.2029` / `0.0078` | `-0.1265` / `-0.0018` |
| Per-Class Trade-Off (`existing_checkpoints_per_class.csv`) | `Hernia=0.9023`, `Pneumonia=0.7377` | Improved `11/15` (`Mass +0.0372`, `Nodule +0.0334`), **dropped `Hernia` to `0.8145`, `Pneumonia` to `0.7116`** | Rare vs. common trade-off |

- **Modular Trainer & RTX 4050 Verification (`training/densenet_trainer.py`, `scripts/train_densenet_experiments.py`):** Added validation Macro AUROC checkpointing, AMP support, and seed reproducibility. Full `1024x1024` disk PNG benchmarked at `~65.0s / 2,048` images (`~25 hrs` for 3 full 10-epoch sweeps on RTX 4050 6GB), so all three learning rates (`1e-4`, `5e-5`, `1e-5`) were verified in `2`-epoch AMP smoke runs (`2162 MB` peak VRAM; reproducible full-sweep CLI commands recorded in [`outputs/training_experiments/EXPERIMENT_REPORT.md`](../outputs/training_experiments/EXPERIMENT_REPORT.md)).
- **Notebook 03 Repair:** Rewrote [`notebooks/03_model_training.ipynb`](../notebooks/03_model_training.ipynb) (`10` self-contained repo-root-safe cells resolving the prior `NameError: EarlyStopping`, missing helpers, and `Path.cwd().parent` assumptions) and executed top-to-bottom under bounded smoke verification (`NB03_OUT_SUBDIR=nb03_smoke`, `42s`, `0` errors).

---

## 5. Robustness, Explainability, Knowledge Base & External Validation Limits

- **Subgroup Performance (`outputs/robustness/subgroup_metrics.csv`, min `N >= 200`, `n+ >= 30`):** `PA` (`n = 10,421`, justified Macro AUROC `0.7831`) outperforms `AP` (`n = 7,027`, `0.7649`; `Cardiomegaly` `0.9172` PA vs. `0.8389` AP); `Age_0_30` justified Macro AUROC (`0.8149`, `n = 3,292`) declines in `Age_71_plus` (`0.7263`, `n = 1,048`).
- **Synthetic Intensity Sensitivity (`image_quality_sensitivity.csv`, `N = 200` in-memory transforms):** `+25%` brightness caused `4.60%` label flip rate and `-0.0381` Micro AUROC drop; `-25%` brightness caused `3.83%` flips and `-0.0271` drop; Gaussian blur (`r = 2.0`) caused `2.20%` flips (`-0.0082`).
- **Grad-CAM / Grad-CAM++ (`model.features.denseblock4`):** Produces upsampled `7x7` gradient saliency over **raw uncalibrated logits**. Quantitative bounding-box IoU against `BBox_List_2017.csv` was not evaluated; attribution is **never** segmentation or causal proof. *(Representative visualizations preserved in [`docs/images/gradcam_sample_overlay.png`](images/gradcam_sample_overlay.png) and [`docs/images/gradcam_vs_gradcam_plusplus.png`](images/gradcam_vs_gradcam_plusplus.png).)*
- **Open Knowledge Base & RAG (`31` Open Sources, `216` Chunks):** Removing 2 restricted A.D.A.M./Ebix `/ency/` files yielded an open corpus with `source_precision@5 = 0.6455`, **`source_hit_recall@5 = 0.9545` (`21/22`)**, **`source_mrr@5 = 0.8879`**, mean query latency `5.805 ms` isolated (`114.475 ms` under concurrent CPU load), and NB10 safety results `14/14` OOS safety / `5/5` prompt-injection resistance. However, `Infiltration` has related-topic coverage only, and **human RAG review remains `pending_human_review`** (`0 / 185` relevance pairs, `0 / 345` grounding claims labeled; see [`HUMAN_RAG_EVALUATION_RESULTS.md`](HUMAN_RAG_EVALUATION_RESULTS.md)).
- **External Validation:** **`PENDING_AUTHORIZED_DATASET`** ([`EXTERNAL_VALIDATION_LIMITATIONS.md`](EXTERNAL_VALIDATION_LIMITATIONS.md)). Zero external hospital scans have been tested.
