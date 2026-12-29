# MedAgent External Validation Readiness & Preparation Guide (Phase 4)

**Current Status:** **PENDING AUTHORIZED DATASET** (no independent non-NIH dataset evaluated yet; zero fabricated external metrics).  
**Related Disclosure:** [`docs/EXTERNAL_VALIDATION_LIMITATIONS.md`](file:///c:/Users/HP/MED-AGENT/docs/EXTERNAL_VALIDATION_LIMITATIONS.md)

---

## 1. Core Principles (Strict Non-Fabrication & Zero Tuning Rules)

1. **Authorization Required:** Never download or ingest restricted hospital cohorts without completing dataset registration, human-subjects training (e.g., CITI), and Data Use Agreements (DUAs). Enforced programmatically by `validate_external_dataset_readiness(..., dua_confirmed=True)` in [`evaluation/external_validation.py`](file:///c:/Users/HP/MED-AGENT/evaluation/external_validation.py).
2. **Frozen Checkpoint & Transforms:** Evaluate `models/checkpoints/best_model.pth` without weight updates or threshold adaptation on external targets. Match the single canonical preprocessing pipeline (`app/services/classifier.py:build_inference_transform`): `1-channel 'L' grayscale`, resize `224x224`, `[0, 1]` scaling, `Normalize(mean=[0.5], std=[0.5])`.
3. **Never Silently Merge Incompatible Labels:** Composite or absent classes (`Lung Lesion` in CheXpert/MIMIC-CXR vs. NIH `Mass`/`Nodule`; `Nodule/Mass` in VinDr-CXR) are masked as `None` rather than aliased onto separate NIH labels.
4. **Separate Raw & Calibrated Scores:** Keep raw F1 thresholds (`outputs/evaluation/optimal_thresholds.json`) separate from NIH validation-fitted Platt parameters (`outputs/calibration/calibration_parameters.json`). Calibration shift under external prevalence must be reported explicitly.

---

## 2. Candidate Benchmark Compatibility & Preparation Checklist

| Schema Key | Dataset | Access / DUA Prerequisite | Direct 1:1 NIH Classes | Masked / Excluded Classes | Required Preprocessing / Cohort Filters |
|---|---|---|---|---|---|
| `chexpert` | **CheXpert** (Stanford ML Group) | Registration + CheXpert Research Use Agreement | `8/15` (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Effusion`, `No Finding`, `Pneumonia`, `Pneumothorax`) | `7/15` (`Emphysema`, `Fibrosis`, `Hernia`, `Infiltration`, `Mass`, `Nodule`, `Pleural_Thickening`) | Keep `Frontal/Lateral == "Frontal"` only; handle `-1.0` uncertain observations explicitly (`mask` primary; `zero`/`one` sensitivity); blank/`NaN` cells denote negative mention (`0.0`) |
| `mimic_cxr` | **MIMIC-CXR-JPG** (MIT LCP / PhysioNet) | PhysioNet credentialing + CITI certificate + DUA | `8/15` (same CheXpert schema) | `7/15` (same exclusions) | Keep frontal views (`ViewPosition in {"PA", "AP"}`) and exclude lateral views; account for ICU portable AP skew & line/tube artifacts |
| `vindr_cxr` | **VinDr-CXR** (PhysioNet) | PhysioNet credentialing + VinDr-CXR DUA | `9/15` (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Effusion`, `Infiltration`, `No Finding`, `Pleural_Thickening`, `Pneumothorax`, `Fibrosis`) | `6/15` (`Mass`/`Nodule` merged into VinDr `Nodule/Mass`; lacks `Edema`, `Emphysema`, `Hernia`, `Pneumonia`) | Aggregate study-level radiologist consensus labels before mapping; blank/`NaN` cells are masked (`None`), not zeroed; convert DICOM/16-bit scans safely to 8-bit window first |
| `padchest` | **PadChest** (BIMCV / San Juan) | Academic Research Dataset Request | Up to `15/15` only after verified English/UMLS label normalization | Any unverified Spanish/composite taxonomy tags not in `exact_map` | Restrict `Projection` to frontal `PA`/`AP` (drop `L`/lateral/lordotic); **rescale 16-bit PNGs (`uint16`) to `[0, 255]` `uint8` before `.convert("L")`**; separate `MethodLabel == "Physician"` gold subset from RNN-mined subset |

---

## 3. Authorized Data Preparation Procedure

When you have obtained local authorized access (stored strictly outside Git tracking under a gitignored path such as `data/external/<dataset_name>/`):

1. **Preflight Validation (`validate_external_dataset_readiness`):**
   ```python
   from evaluation.external_validation import validate_external_dataset_readiness

   readiness = validate_external_dataset_readiness(
       columns=df.columns.tolist(),
       schema_key="chexpert",  # or "mimic_cxr", "vindr_cxr", "padchest"
       dua_confirmed=True,     # set ONLY after completing DUA & authorization
       views_present=set(df["Frontal/Lateral"].dropna()),
       external_patient_ids=set(df["Patient ID"].astype(str)),
       nih_patient_ids=nih_all_patient_ids,
       image_bit_depth=8,      # use 16 for 16-bit PadChest PNGs / DICOMs
   )
   ```
2. **Row-Wise Label Mapping (`map_external_record`):**
   - For each cohort record, map compatible NIH classes with `uncertain_policy="mask"` as primary evaluation, optionally comparing `"zero"` and `"one"` bounds for `-1.0` uncertain mentions in CheXpert/MIMIC-CXR.
3. **Patient-Level Deduplication & Bit-Depth Scaling:**
   - Ensure longitudinal repeat scans remain grouped by patient/subject ID when computing bootstrap confidence intervals (`resampling patients, not correlated images`).
   - Verify no `uint16` / `I;16` images are silently truncated by Pillow before feeding `app.services.classifier.build_inference_transform()`.
4. **Frozen Single Pass Metrics:**
   - Compute per-class **AUROC, AUPRC, Precision, Recall, F1, Specificity, Positive Support** with **patient-clustered 95% bootstrap CIs** over `evaluated_classes` only (leaving unmapped classes masked).
   - Report raw sigmoid calibration (`Brier`, `ECE_10Bins`) alongside NIH-fitted Platt scaling separately to quantify institutional prior shift.
5. **Save Final Report:**
   - Generate the blank report scaffold via `render_external_validation_report_template("<schema>", out_path=Path("outputs/external_validation/external_validation_report.md"))` and populate only measured metrics.

---

## 4. External Validation Report Template

Running `render_external_validation_report_template("chexpert")` produces:

```markdown
# External Validation Report — CheXpert (14 Stanford CheXpert Observations)

- **Evaluation Status:** `PENDING_AUTHORIZED_DATASET` (do not populate until local run completes)
- **Frozen Model Checkpoint:** `models/checkpoints/best_model.pth` (Epoch 1 DenseNet121, untouched)
- **Preprocessing Contract:** `224x224` 1-channel `'L'` grayscale, `Normalize([0.5], [0.5])`, frontal (`PA`/`AP`) scans only
- **Raw Thresholds Source:** `outputs/evaluation/optimal_thresholds.json` (frozen from NIH validation)
- **Calibrated Parameters / Thresholds:** `outputs/calibration/calibration_parameters.json` & `calibrated_thresholds.json` (reported separately)
- **DUA / Access Verification:** `Stanford ML Group CheXpert Research Use Agreement + researcher registration`

## Compatible Classes Evaluated vs. Excluded
- **Direct 1:1 Mapped Classes (8):** Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion, No Finding, Pneumonia, Pneumothorax
- **Excluded / Incompatible Classes (7):** Emphysema, Fibrosis, Hernia, Infiltration, Mass, Nodule, Pleural_Thickening
- **Uncertain (`-1`) Handling Policy:** `mask` (primary) vs. optional sensitivity runs (`zero`, `one`)

## Per-Class Frozen Results Table (Fill Only From Executed Run)

| NIH Class | External Support (+) | AUROC (95% CI) | AUPRC | Raw Thresh | Raw F1 / Prec / Rec | Cal Brier / ECE | Status |
|---|---:|---:|---:|---:|---|---|---|
| Atelectasis | `TBD` | `TBD` | `TBD` | `frozen` | `TBD` | `TBD` | `pending_run` |
...
| Emphysema | `N/A` | `Masked` | `Masked` | `N/A` | `Masked` | `Masked` | `excluded_incompatible` |
```
