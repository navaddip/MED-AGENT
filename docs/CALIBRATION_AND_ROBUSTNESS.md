# MedAgent Calibration, Rare-Class Reliability, and Model Robustness Analysis

**Scope & Status:**  
- Classifier checkpoint evaluated: `models/checkpoints/best_model.pth` (Epoch 1 DenseNet121, 1-channel `224x224`, `Normalize([0.5], [0.5])`, 15 multi-label outputs). **Unmodified.**  
- Calibration parameters: `outputs/calibration/calibration_parameters.json` (`selected_method: "per_class_platt_scaling"`). **Validation-fitted only; untouched.**  
- Raw vs. calibrated threshold files: `outputs/evaluation/optimal_thresholds.json` (raw F1 thresholds) stored strictly separately from `outputs/calibration/calibrated_thresholds.json` (Platt-calibrated validation F1 thresholds).  
- Reproducibility check (Phase 3): Re-running `scripts/run_calibration.py` from cached `outputs/calibration/{val_logits.npy, val_targets.npy}` and `outputs/validation/{test_logits.npy, test_targets.npy}` into an isolated directory reproduced `calibrated_thresholds.json`, `calibration_comparison.csv`, `per_class_calibration_comparison.csv`, and all numeric parameters/bootstrap CIs in `calibration_parameters.json` bit-for-bit (`exact_match=True`).

> **Critical Clinical Disclaimer:** Post-hoc probability calibration rescales uncalibrated network outputs toward empirical NIH ChestX-ray14 validation label frequencies. **Improved ECE or Brier score does NOT establish clinical validity, diagnostic safety, or robustness to external hospitals or unmeasured patient populations.**

---

## 1. Split Integrity & Strict Validation-Only Calibration Pipeline

All threshold selection and post-hoc scaling strictly preserve patient-level separation recorded in [`outputs/robustness/split_integrity_report.json`](file:///c:/Users/HP/MED-AGENT/outputs/robustness/split_integrity_report.json):

| Split | Scans | Unique Patients | Overlaps Across Splits | Role in Calibration / Robustness |
|---|---:|---:|---|---|
| **Train** (`train_metadata.csv`) | `78,566` | `21,563` | `0` patient / `0` file overlaps | DenseNet121 weight training only |
| **Validation** (`validation_metadata.csv`) | `16,106` | `4,621` | `0` overlap with Train or Test | Fits Platt scaling, temperatures, and raw/calibrated thresholds |
| **Held-Out Test** (`test_metadata.csv`) | `17,448` | `4,621` | `0` overlap with Train or Val | Frozen single evaluation after method selection |
| **Total** | **`112,120`** | **`30,805`** | **Verified Zero Leakage** | — |

Safeguards enforced in [`app/services/calibration.py`](file:///c:/Users/HP/MED-AGENT/app/services/calibration.py) and [`scripts/run_calibration.py`](file:///c:/Users/HP/MED-AGENT/scripts/run_calibration.py):
- `_assert_validation_split_only(val_patient_ids, test_patient_ids)` raises `ValueError` on any patient overlap before fitting scaling parameters or optimizing thresholds.
- Method selection (`per_class_platt_scaling`) uses validation `mean_ece_10bins` (tie-breaker: validation `macro_nll`) only.
- Rare-class fallback guard: `min_positive_support = 25` falls back to identity/global prior if a class has fewer than 25 validation positives (every NIH ChestX-ray14 class exceeded 25 validation positives, with `Hernia` closest at `35`).

---

## 2. Why Raw Scores Had Mean ECE = 0.3294 and Calibration Method Comparison

During training, `BCEWithLogitsLoss` applied positive-class weighting (`pos_weight = negative / positive`) to counter severe label sparsity (`0.2%–17.7%` pathology prevalence). While this preserves ranking discrimination (held-out test **Macro AUROC = 0.7990**, **Macro AUPRC = 0.2427**), it pushes raw logits upward, shifting raw `sigmoid` probabilities systematically above empirical pathology frequencies and yielding high raw F1 thresholds (`0.6600–0.9500` across the 14 pathologies; `0.2500` for `No Finding`).

### Methodology & Brier / ECE Definitions
- **ECE (`mean_ece_10bins`):** Equal-width 10-bin Expected Calibration Error over bins `[0.0, 0.1), ..., [0.9, 1.0]`, weighted by bin count within each class and macro-averaged equally across all 15 outputs.
- **Macro vs. Micro Brier:** Because every test scan carries all 15 binary labels (`N = 17,448` constant across classes), macro Brier over 15 classes equals micro Brier over all `17,448 x 15` binary entries identically (`0.211342` raw, `0.052444` calibrated).

### Aggregate Comparison (`outputs/calibration/calibration_comparison.csv`)

| Method | Val Mean ECE | Val Macro Brier | Test Mean ECE | Test Macro / Micro Brier | Test Macro NLL | Test Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| `uncalibrated_baseline` | `0.3210` | `0.2044` | `0.3294` | `0.2113` | `0.6254` | `0.2853` |
| `global_temperature_scaling` (`T = 1.541809`) | `0.3444` | `0.2007` | `0.3507` | `0.2058` | `0.5997` | `0.2890` |
| `per_class_temperature_scaling` | `0.3282` | `0.1936` | `0.3361` | `0.2004` | `0.5876` | `0.2839` |
| **`per_class_platt_scaling` (Selected)** | **`0.0075`** | **`0.0521`** | **`0.0096`** | **`0.0524`** | **`0.1851`** | **`0.2930`** |

- **95% Bootstrap CIs (300 test resamples):**
  - Raw Baseline: Macro Brier `[0.209125, 0.213328]`, Mean ECE `[0.326851, 0.331321]`, Macro NLL `[0.619655, 0.630419]`.
  - Selected Platt Scaling: Macro Brier `[0.051739, 0.053154]`, Mean ECE `[0.009056, 0.010984]`, Macro NLL `[0.183064, 0.187303]`.
- **Why temperature scaling did not reduce 10-bin ECE while Platt scaling did:** Temperature scaling `sigmoid(z / T)` fixes the inflection point at logit `0` (`p = 0.5`), leaving systematic positive-weight logit offset uncorrected (pushing `Infiltration` and `Pneumonia` temperatures up to the upper bound `T = 20.0`). Per-class Platt scaling `sigmoid(a * z + b)` fits a negative intercept bias `b` for the 14 low-prevalence pathologies (`-4.240316` to `-1.764477`, and `+0.256363` for `54.1%`-prevalent `No Finding`), realigning score scale to validation prevalence without changing monotonic rank order (`AUROC` unchanged because all fitted slopes `a > 0`).

---

## 3. Class-Wise Calibration Results and Rare-Class Limitations (`Hernia`, `Pneumonia`)

From [`outputs/calibration/per_class_calibration_comparison.csv`](file:///c:/Users/HP/MED-AGENT/outputs/calibration/per_class_calibration_comparison.csv) and [`outputs/robustness/per_disease_metrics.csv`](file:///c:/Users/HP/MED-AGENT/outputs/robustness/per_disease_metrics.csv) (`n = 17,448` held-out test images):

| Class | Val Pos | Test Pos | Test Prev | Raw AUROC | Test AUPRC | Platt `(scale, bias)` | Raw Thr -> Cal Thr | Raw Brier -> Cal Brier | Raw ECE -> Cal ECE | Raw F1 -> Cal F1 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `Atelectasis` | 1,611 | 1,758 | 10.08% | 0.7640 | 0.2495 | `(0.8162, -2.4294)` | 0.69 -> 0.16 | 0.2586 -> 0.0831 | 0.3849 -> 0.0075 | 0.3268 -> 0.3343 |
| `Cardiomegaly` | 389 | 496 | 2.84% | 0.8883 | 0.2912 | `(0.6249, -3.6980)` | 0.95 -> 0.14 | 0.2066 -> 0.0234 | 0.3317 -> 0.0073 | 0.3454 -> 0.3450 |
| `Consolidation` | 668 | 771 | 4.42% | 0.7860 | 0.1350 | `(0.9050, -3.3878)` | 0.83 -> 0.13 | 0.2760 -> 0.0400 | 0.4497 -> 0.0070 | 0.2189 -> 0.2158 |
| `Edema` | 339 | 334 | 1.91% | 0.8767 | 0.1083 | `(0.5726, -3.6887)` | 0.94 -> 0.11 | 0.2106 -> 0.0178 | 0.3156 -> 0.0084 | 0.1898 -> 0.1903 |
| `Effusion` | 1,841 | 2,038 | 11.68% | 0.8545 | 0.4541 | `(0.8677, -2.3634)` | 0.79 -> 0.23 | 0.2106 -> 0.0799 | 0.3073 -> 0.0105 | 0.4816 -> 0.4814 |
| `Emphysema` | 378 | 472 | 2.71% | 0.8837 | 0.2836 | `(0.7393, -3.2692)` | 0.85 -> 0.12 | 0.1280 -> 0.0228 | 0.2423 -> 0.0090 | 0.3143 -> 0.3133 |
| `Fibrosis` | 253 | 277 | 1.59% | 0.7734 | 0.0856 | `(0.8572, -3.4283)` | 0.77 -> 0.09 | 0.1497 -> 0.0153 | 0.2973 -> 0.0079 | 0.1366 -> 0.1388 |
| **`Hernia`** *(rare)* | **35** | **34** | **0.19%** | 0.9023 | 0.1974 | `(0.5480, -4.2403)` | 0.95 -> 0.23 | 0.1260 -> 0.0019 | 0.2470 -> 0.0086 | 0.0990 -> 0.2174 |
| `Infiltration` | 2,933 | 3,093 | 17.73% | 0.6906 | 0.3354 | `(0.6872, -1.7645)` | 0.66 -> 0.22 | 0.2829 -> 0.1347 | 0.3734 -> 0.0149 | 0.3943 -> 0.3961 |
| `Mass` | 762 | 760 | 4.36% | 0.7705 | 0.1702 | `(0.7533, -2.8468)` | 0.80 -> 0.17 | 0.1976 -> 0.0392 | 0.3480 -> 0.0126 | 0.2334 -> 0.2332 |
| `No Finding` | 8,717 | 9,434 | 54.07% | 0.7608 | 0.7718 | `(0.7568, +0.2564)` | 0.25 -> 0.36 | 0.2040 -> 0.1975 | 0.0664 -> 0.0127 | 0.7480 -> 0.7480 |
| `Nodule` | 920 | 979 | 5.61% | 0.6764 | 0.1332 | `(0.8575, -2.7727)` | 0.72 -> 0.11 | 0.2404 -> 0.0514 | 0.4150 -> 0.0081 | 0.1851 -> 0.1859 |
| `Pleural_Thickening` | 470 | 536 | 3.07% | 0.7571 | 0.0979 | `(0.7769, -3.2674)` | 0.82 -> 0.11 | 0.2131 -> 0.0291 | 0.3662 -> 0.0088 | 0.1616 -> 0.1614 |
| **`Pneumonia`** *(rare)* | **226** | **210** | **1.20%** | 0.7377 | **0.0353** | `(0.4781, -3.9280)` | 0.87 -> 0.05 | 0.2824 -> 0.0118 | 0.4853 -> 0.0094 | 0.0789 -> 0.0663 |
| `Pneumothorax` | 697 | 835 | 4.79% | 0.8625 | 0.2914 | `(0.7305, -2.9651)` | 0.85 -> 0.16 | 0.1836 -> 0.0387 | 0.3105 -> 0.0115 | 0.3651 -> 0.3679 |

### Specific Limitations on Rare Classes (`Hernia` and `Pneumonia`)
1. **Low-ECE / Low-Brier Paradox Under Extreme Sparsity:** When prevalence is `0.19%` (`Hernia`, `34/17,448`) or `1.20%` (`Pneumonia`, `210/17,448`), shrinking nearly all predictions into `[0.0, 0.1)` makes 10-bin ECE (`0.0086` / `0.0094`) and Brier (`0.0019` / `0.0118`) appear very low primarily because the 98.8%–99.8% negative background falls cleanly near zero. It does **not** mean positive cases are reliably identified (`Pneumonia` AUPRC = **`0.0353`**, Precision = `0.0527`, Recall = `0.1571`, F1 drops slightly from `0.0789` to `0.0663` under calibrated threshold `0.0500`).
2. **Upper-Bin Sample Scarcity & High Variance:** `Hernia` has only `35` validation positives (just `10` above the `25`-positive fallback guard) and `34` test positives. Its Platt F1 jump (`0.0990 -> 0.2174`) reflects discrete thresholding fluctuations over 34 cases rather than stable clinical discrimination. Upper probability bins contain very few examples, so bin-level empirical reliability for positive rare-class predictions has wide statistical uncertainty.
3. **Subgroup Exclusion:** Under [`outputs/robustness/subgroup_metrics.csv`](file:///c:/Users/HP/MED-AGENT/outputs/robustness/subgroup_metrics.csv) support gates (`Group N >= 200`, positive support `>= 30`), `Hernia` fails positive-support adequacy across **every** AP/PA, sex, and age band (`n+ = 0` to `29`), and `Pneumonia` (`n+ = 7`) fails adequacy in `Age_71_plus`.
4. **Distribution / Prior Sensitivity:** Platt intercept `b` directly encodes NIH ChestX-ray14 validation class prevalence. Deploying those intercepts onto an external hospital with higher ICU/pneumonia prevalence or a screening clinic with lower prevalence would miscalibrate probabilities until external recalibration is tested.

---

## 4. API & Frontend Separation of Raw vs. Calibrated Probabilities

Verified across [`app/schemas.py`](file:///c:/Users/HP/MED-AGENT/app/schemas.py), [`app/services/classifier.py`](file:///c:/Users/HP/MED-AGENT/app/services/classifier.py), [`app/services/pipeline.py`](file:///c:/Users/HP/MED-AGENT/app/services/pipeline.py), [`frontend/src/components/PredictionsPanel.jsx`](file:///c:/Users/HP/MED-AGENT/frontend/src/components/PredictionsPanel.jsx), [`frontend/src/components/IntegratedReportPanel.jsx`](file:///c:/Users/HP/MED-AGENT/frontend/src/components/IntegratedReportPanel.jsx), [`frontend/src/components/GradCamPanel.jsx`](file:///c:/Users/HP/MED-AGENT/frontend/src/components/GradCamPanel.jsx), and [`frontend/src/components/OverviewPanel.jsx`](file:///c:/Users/HP/MED-AGENT/frontend/src/components/OverviewPanel.jsx):
- `DiseasePrediction` and `ExplainResponse` explicitly tag primary `probability` fields with `"score_type": "raw_uncalibrated_sigmoid"` and compare against raw `outputs/evaluation/optimal_thresholds.json`.
- When `outputs/calibration/calibration_parameters.json` is loaded, `DiseasePrediction` returns separate fields: `calibrated_probability`, `calibrated_threshold` (from `calibrated_thresholds.json`), and `calibrated_positive`, while keeping `/model-info` `calibration.selected_method` transparent.
- Frontend tables (`PredictionsPanel.jsx`), integrated reports (`IntegratedReportPanel.jsx`), Grad-CAM headers (`GradCamPanel.jsx`), and disclaimer banners display raw scores and validation-fitted Platt scores in distinct columns/badges (`Cal+` / `Cal-`), never silently overwriting raw sigmoids.

---

## 5. Robustness Summary (`outputs/robustness/`)

1. **Error Taxonomy (`false_positive_review.csv`, `false_negative_review.csv`):** Sampled `75` FP and `75` FN test rows (`seed=42`, up to 5 per class, `150` rows total) highlight high false-positive co-occurrence on borderline infiltrates/atelectasis and false negatives on subtle opacities or pediatric/portable AP scans (`model_robustness_report.md`).
2. **Subgroup Performance (`subgroup_metrics.csv`, sparse cells excluded):**
   - **View Position:** `PA` (`n = 10,421`, justified macro AUROC `0.7831`, macro F1 `0.5109`) outperforms `AP` (`n = 7,027`, justified macro AUROC `0.7649`, macro F1 `0.4296`); e.g. `Cardiomegaly` `0.9172` (PA) vs. `0.8389` (AP), while `Infiltration` flips (`0.7189` AP vs. `0.6074` PA).
   - **Patient Sex:** Aggregate justified macro AUROC is similar (`M`: `0.7911`, `n = 9,584`; `F`: `0.7917`, `n = 7,864`).
   - **Age Bands:** `Age_0_30` justified macro AUROC `0.8149` (`n = 3,292`) declines to `0.7263` in `Age_71_plus` (`n = 1,048`, where `Edema`, `Fibrosis`, `Hernia`, `Pneumonia` are excluded as sparse `<30` positives).
3. **Synthetic Image Quality Perturbations (`image_quality_sensitivity.csv`, `N = 200` in-memory copies):**
   - Brightness increase (`1.25x`): mean `|ΔProb| = 0.0708`, label flip rate `4.60%`, `ΔMicro AUROC = -0.0381`.
   - Brightness decrease (`0.75x`): mean `|ΔProb| = 0.0523`, label flip rate `3.83%`, `ΔMicro AUROC = -0.0271`.
   - Gaussian blur (`radius = 2.0`): mean `|ΔProb| = 0.0243`, label flip rate `2.20%`, `ΔMicro AUROC = -0.0082`.
   - Contrast shifts (`0.75x` / `1.25x`): mean `|ΔProb| = 0.0232` / `0.0216`, flip rates `1.67%` / `1.63%`.
   - *Limitation:* Synthetic transform sweeps on in-memory copies only measure numerical sensitivity to image intensity shifts; they do **not** simulate cross-scanner hardware differences or validate real-world clinical robustness.

---

## 6. Reproducing Calibration Evaluation Non-Destructively

Run the existing calibration pipeline to a custom scratch directory (preserving frozen artifacts in `outputs/calibration/`):

```powershell
.venv-1\Scripts\python.exe scripts/run_calibration.py --out-dir outputs/calibration_repro_check
```

When cached `val_logits.npy` / `val_targets.npy` are copied into `--out-dir` beforehand, the pipeline finishes in ~1 minute on CPU/GPU without requiring the raw `112,120`-image NIH ChestX-ray14 folder.
