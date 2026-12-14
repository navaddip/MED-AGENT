# External Validation Assessment & Limitations (Phase 4)

**Status:** **NOT PERFORMED (Independent Non-NIH External Dataset Unavailable Under Repository Constraints)**  
**Reviewed Benchmark Candidates:** CheXpert, MIMIC-CXR-JPG, VinDr-CXR, PadChest

---

## 1. Honest Disclosure

No independent external chest radiograph dataset has been evaluated against the frozen MedAgent DenseNet121 checkpoint (`models/checkpoints/best_model.pth`). All reported AUROC, AUPRC, F1, Brier score, and ECE metrics in this project derive strictly from the internal **NIH ChestX-ray14** held-out test split (`17,448` images across `4,621` distinct patients with verified zero patient overlap from training and validation). **External clinical generalizability across institutions, scanner vendors, geographic populations, and radiology annotation protocols remains unverified.**

---

## 2. Candidate External Benchmark Assessment

| Dataset | Source & Publisher | Access & License Requirements | Image Format | Patient Metadata | Label Compatibility vs. NIH ChestX-ray14 (15 Classes) | Key Distribution & Shift Differences |
|---|---|---|---|---|---|---|
| **CheXpert** (Stanford) | Stanford ML Group | Online researcher registration & CheXpert Research Use Agreement (`stanfordmlgroup.github.io`) | JPG (`224k+` CXRs) | Patient IDs (`patientXXXXX`) | Direct overlap on `8/15` (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Edema`, `Effusion`, `No Finding`, `Pneumonia`, `Pneumothorax`). Introduces `-1` uncertain labels; merges lung lesions (`Lung Lesion` vs. separate `Mass`/`Nodule`), lacks `Emphysema`, `Fibrosis`, `Hernia`, `Infiltration` | Institutional Stanford tertiary-care cohort; includes lateral views (NIH training used frontal AP/PA only); rule-based CheXpert labeler differs from NIH Wang et al. regex NLP extractor |
| **MIMIC-CXR-JPG** | MIT LCP / Beth Israel Deaconess (PhysioNet) | PhysioNet credentialing + CITI *Data or Specimens Only Research* certificate + signed Data Use Agreement (DUA) | JPG (`377k+` CXRs) | Subject & study IDs | Same 14 CheXpert observations (`8/15` exact 1:1 overlap with NIH) | Heavily skewed toward ICU/ED portable AP radiographs, medical devices/lines, higher illness acuity |
| **VinDr-CXR** | VinBigData (PhysioNet) | PhysioNet registration & DUA | DICOM / derived PNG (`18k` scans) | Study IDs; no cross-hospital patient linkage | Direct overlap on `9/15` (`Atelectasis`, `Cardiomegaly`, `Consolidation`, `Effusion`, `Infiltration`, `No Finding`, `Pleural_Thickening`, `Pneumothorax`, `Fibrosis`). Merges `Nodule/Mass` (cannot separate NIH `Nodule` vs `Mass`) and omits `Edema`, `Emphysema`, `Hernia`, `Pneumonia` | Manually consensus-annotated by board-certified Vietnamese radiologists rather than noisy NLP report mining; stronger ground truth quality but distinct patient epidemiology |
| **PadChest** | BIMCV / Hospital San Juan (Spain) | Academic research dataset request | 16-bit PNG / DICOM (`160k` scans) | Patient & study IDs | Broad Spanish/UMLS radiographic ontology covering ~all 15 NIH concepts after UMLS normalization (`27%` physician-annotated, remainder RNN-labeled) | Pediatric + elderly European cohort; multiple projections (PA/AP/lateral/lordotic); distinct 16-bit intensity windowing distributions |

---

## 3. Why External Validation Was Deferred Safely (No Fabrication Policy)

1. Credentialed DUAs and institutional training prerequisites (PhysioNet credentialing + CITI certification for MIMIC-CXR / VinDr-CXR, dataset registration for CheXpert / PadChest) cannot be completed or redistributed inside an automated workspace without explicit human account sign-off.
2. Per MedAgent engineering rules, **zero synthetic, approximated, or literature-copied external AUROC numbers are reported**.

---

## 4. Reproducible Preparation When Authorized Data Becomes Available

To ensure future frozen-model external evaluation avoids label-mapping bugs or tuning leakage, this repository includes a tested compatibility utility in [`evaluation/external_validation.py`](../evaluation/external_validation.py) with unit tests in [`tests/test_external_validation.py`](../tests/test_external_validation.py):

- `map_external_record(record, schema_key, uncertain_policy="mask")` maps only verified 1:1 compatible classes (`chexpert`, `vindr_cxr`, `padchest`), masks uncertain `-1` annotations or merged labels (`Mass`/`Nodule` in VinDr-CXR) as `None`, and reports explicit `evaluated_classes` vs. `masked_or_unmapped_classes`.
- Any future external run **must** keep `models/checkpoints/best_model.pth`, `Normalize([0.5], [0.5])`, and validation-derived thresholds frozen without adaptation on external labels, report per-class AUROC / Precision / Recall / F1 / Support with 95% confidence intervals, and save outputs to `outputs/external_validation/external_validation_report.md`.
