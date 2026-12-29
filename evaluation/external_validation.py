"""Label-mapping, schema, DUA, and preprocessing compatibility helpers for external CXR evaluation.

Supports strict frozen-model evaluation without retraining or threshold leakage if a
researcher obtains authorized local access to external datasets (CheXpert, MIMIC-CXR,
VinDr-CXR, PadChest). Never downloads datasets or fabricates external metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NIH_15_CLASSES: tuple[str, ...] = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "No Finding",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
)

EXPECTED_PREPROCESSING: dict[str, Any] = {
    "image_size": 224,
    "channels": 1,
    "pil_mode": "L",
    "normalize_mean": (0.5,),
    "normalize_std": (0.5,),
    "allowed_views": ("PA", "AP", "Frontal"),
    "exclude_views": ("Lateral", "LATERAL", "LL", "L", "RL"),
    "uint16_warning": "16-bit PNG/DICOM scans must be windowed and rescaled to [0, 255] uint8 before Image.convert('L').",
}


@dataclass(frozen=True)
class SchemaSpec:
    name: str
    exact_map: dict[str, str]  # external_col -> nih_class
    incompatible_or_merged: tuple[str, ...]
    treat_blank_as_negative: bool
    dua_requirement: str
    patient_id_columns: tuple[str, ...]
    view_column: str | None = None


_CHEXPERT_OBSERVATIONS_MAP: dict[str, str] = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Cardiomegaly",
    "Consolidation": "Consolidation",
    "Edema": "Edema",
    "Pleural Effusion": "Effusion",
    "No Finding": "No Finding",
    "Pneumonia": "Pneumonia",
    "Pneumothorax": "Pneumothorax",
}

_CHEXPERT_INCOMPATIBLE: tuple[str, ...] = (
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",  # Merged into CheXpert 'Lung Lesion' / 'Lung Opacity'
    "Nodule",  # Merged into CheXpert 'Lung Lesion' / 'Lung Opacity'
    "Pleural_Thickening",  # Merged into 'Pleural Other'
)

EXTERNAL_SCHEMAS: dict[str, SchemaSpec] = {
    "chexpert": SchemaSpec(
        name="CheXpert (14 Stanford CheXpert Observations)",
        exact_map=dict(_CHEXPERT_OBSERVATIONS_MAP),
        incompatible_or_merged=_CHEXPERT_INCOMPATIBLE,
        treat_blank_as_negative=True,
        dua_requirement="Stanford ML Group CheXpert Research Use Agreement + researcher registration",
        patient_id_columns=("Patient ID", "patient_id", "Path"),
        view_column="Frontal/Lateral",
    ),
    "mimic_cxr": SchemaSpec(
        name="MIMIC-CXR-JPG (PhysioNet 14 CheXpert Observations)",
        exact_map=dict(_CHEXPERT_OBSERVATIONS_MAP),
        incompatible_or_merged=_CHEXPERT_INCOMPATIBLE,
        treat_blank_as_negative=True,
        dua_requirement="PhysioNet credentialing + CITI training + signed MIMIC-CXR-JPG Data Use Agreement",
        patient_id_columns=("subject_id", "patient_id"),
        view_column="ViewPosition",
    ),
    "vindr_cxr": SchemaSpec(
        name="VinDr-CXR (Local/Global Radiologist Annotations)",
        exact_map={
            "Atelectasis": "Atelectasis",
            "Cardiomegaly": "Cardiomegaly",
            "Consolidation": "Consolidation",
            "Pleural effusion": "Effusion",
            "Infiltration": "Infiltration",
            "No finding": "No Finding",
            "Pleural thickening": "Pleural_Thickening",
            "Pneumothorax": "Pneumothorax",
            "Pulmonary fibrosis": "Fibrosis",
        },
        incompatible_or_merged=(
            "Edema",
            "Emphysema",
            "Hernia",
            "Mass",  # Merged into VinDr 'Nodule/Mass'
            "Nodule",  # Merged into VinDr 'Nodule/Mass'
            "Pneumonia",
        ),
        treat_blank_as_negative=False,
        dua_requirement="PhysioNet credentialing + VinDr-CXR Data Use Agreement",
        patient_id_columns=("image_id", "study_id", "patient_id"),
        view_column=None,
    ),
    "padchest": SchemaSpec(
        name="PadChest (Normalized English UMLS Radiographic Labels)",
        exact_map={
            "atelectasis": "Atelectasis",
            "cardiomegaly": "Cardiomegaly",
            "consolidation": "Consolidation",
            "pulmonary edema": "Edema",
            "pleural effusion": "Effusion",
            "emphysema": "Emphysema",
            "pulmonary fibrosis": "Fibrosis",
            "hiatal hernia": "Hernia",
            "infiltrates": "Infiltration",
            "mass": "Mass",
            "normal": "No Finding",
            "nodule": "Nodule",
            "pleural thickening": "Pleural_Thickening",
            "pneumonia": "Pneumonia",
            "pneumothorax": "Pneumothorax",
        },
        incompatible_or_merged=(),
        treat_blank_as_negative=False,
        dua_requirement="BIMCV / Hospital San Juan PadChest Academic Research Request & Terms",
        patient_id_columns=("PatientID", "patient_id", "StudyID"),
        view_column="Projection",
    ),
}


def _is_missing_cell(raw_val: Any) -> bool:
    if raw_val is None:
        return True
    if isinstance(raw_val, float) and math.isnan(raw_val):
        return True
    text = str(raw_val).strip().lower()
    return text in ("", "nan", "none", "null")


def map_external_record(
    record: dict[str, Any],
    schema_key: str,
    uncertain_policy: str = "mask",
) -> dict[str, Any]:
    """Map one external dataset annotation row onto NIH-15 targets with validity mask."""
    key = schema_key.strip().lower()
    if key not in EXTERNAL_SCHEMAS:
        raise ValueError(
            f"Unsupported external dataset schema {schema_key!r}; expected one of {list(EXTERNAL_SCHEMAS)}"
        )
    if uncertain_policy not in {"mask", "zero", "one"}:
        raise ValueError("uncertain_policy must be one of 'mask', 'zero', 'one'")

    spec = EXTERNAL_SCHEMAS[key]
    reverse_map = {nih_cls: ext_col for ext_col, nih_cls in spec.exact_map.items()}
    targets: dict[str, float | None] = {}
    evaluated_classes: list[str] = []
    unmapped_or_uncertain: list[str] = []

    for nih_cls in NIH_15_CLASSES:
        ext_col = reverse_map.get(nih_cls)
        if ext_col is None or ext_col not in record:
            targets[nih_cls] = None
            unmapped_or_uncertain.append(nih_cls)
            continue

        raw_val = record.get(ext_col)
        if _is_missing_cell(raw_val):
            if spec.treat_blank_as_negative:
                targets[nih_cls] = 0.0
                evaluated_classes.append(nih_cls)
            else:
                targets[nih_cls] = None
                unmapped_or_uncertain.append(nih_cls)
            continue

        val = float(raw_val)
        if val == -1.0:
            if uncertain_policy == "mask":
                targets[nih_cls] = None
                unmapped_or_uncertain.append(nih_cls)
            elif uncertain_policy == "zero":
                targets[nih_cls] = 0.0
                evaluated_classes.append(nih_cls)
            else:
                targets[nih_cls] = 1.0
                evaluated_classes.append(nih_cls)
        elif val in (0.0, 1.0):
            targets[nih_cls] = val
            evaluated_classes.append(nih_cls)
        else:
            raise ValueError(f"Unexpected external label value {raw_val!r} for {ext_col!r}")

    return {
        "schema": spec.name,
        "targets": targets,
        "evaluated_classes": evaluated_classes,
        "masked_or_unmapped_classes": unmapped_or_uncertain,
    }


def validate_external_dataset_readiness(
    columns: list[str] | set[str],
    schema_key: str,
    dua_confirmed: bool = False,
    views_present: list[str] | set[str] | None = None,
    external_patient_ids: set[str] | None = None,
    nih_patient_ids: set[str] | None = None,
    image_bit_depth: int = 8,
) -> dict[str, Any]:
    """Verify authorization, schema overlap, frontal views, patient separation, and pixel scale."""
    key = schema_key.strip().lower()
    if key not in EXTERNAL_SCHEMAS:
        raise ValueError(
            f"Unsupported external dataset schema {schema_key!r}; expected one of {list(EXTERNAL_SCHEMAS)}"
        )
    spec = EXTERNAL_SCHEMAS[key]

    if not dua_confirmed:
        raise PermissionError(
            f"Authorized Data Use Agreement confirmation is required before running external validation "
            f"on {spec.name} ({spec.dua_requirement})."
        )

    col_set = {str(c).strip() for c in columns}
    matched_cols = sorted(c for c in spec.exact_map if c in col_set)
    if not matched_cols:
        raise ValueError(
            f"None of the expected {key!r} columns ({sorted(spec.exact_map)}) were found in dataset columns: "
            f"{sorted(col_set)[:12]}"
        )

    if views_present:
        norm_views = {str(v).strip().lower() for v in views_present if str(v).strip()}
        blocked = sorted(v for v in norm_views if any(ex.lower() == v or "lat" in v for ex in EXPECTED_PREPROCESSING["exclude_views"]))
        if blocked:
            raise ValueError(
                f"External evaluation split contains non-frontal views {blocked}; filter to frontal PA/AP radiographs "
                f"before evaluating the frontal NIH DenseNet121 checkpoint."
            )

    if external_patient_ids is not None and nih_patient_ids is not None:
        overlap = external_patient_ids & nih_patient_ids
        if overlap:
            raise ValueError(
                f"Patient overlap detected ({len(overlap)} IDs) between external validation set and NIH splits."
            )

    warnings: list[str] = []
    if image_bit_depth > 8:
        warnings.append(
            f"Detected {image_bit_depth}-bit imagery: {EXPECTED_PREPROCESSING['uint16_warning']}"
        )
    if spec.incompatible_or_merged:
        warnings.append(
            f"Excluded incompatible/composite NIH classes for {key}: {', '.join(spec.incompatible_or_merged)}"
        )

    return {
        "ready": True,
        "schema": spec.name,
        "matched_external_columns": matched_cols,
        "mapped_nih_classes": [spec.exact_map[c] for c in matched_cols],
        "excluded_nih_classes": list(spec.incompatible_or_merged),
        "preprocessing_contract": dict(EXPECTED_PREPROCESSING),
        "warnings": warnings,
    }


def render_external_validation_report_template(
    schema_key: str,
    out_path: Path | None = None,
) -> str:
    """Render a zero-fabrication Markdown report template for authorized external runs."""
    key = schema_key.strip().lower()
    if key not in EXTERNAL_SCHEMAS:
        raise ValueError(f"Unsupported external dataset schema {schema_key!r}")
    spec = EXTERNAL_SCHEMAS[key]
    lines = [
        f"# External Validation Report — {spec.name}",
        "",
        "- **Evaluation Status:** `PENDING_AUTHORIZED_DATASET` (do not populate until local run completes)",
        "- **Frozen Model Checkpoint:** `models/checkpoints/best_model.pth` (Epoch 1 DenseNet121, untouched)",
        "- **Preprocessing Contract:** `224x224` 1-channel `'L'` grayscale, `Normalize([0.5], [0.5])`, frontal (`PA`/`AP`) scans only",
        "- **Raw Thresholds Source:** `outputs/evaluation/optimal_thresholds.json` (frozen from NIH validation)",
        "- **Calibrated Parameters / Thresholds:** `outputs/calibration/calibration_parameters.json` & `calibrated_thresholds.json` (reported separately)",
        f"- **DUA / Access Verification:** `{spec.dua_requirement}`",
        "",
        "## Compatible Classes Evaluated vs. Excluded",
        "",
        f"- **Direct 1:1 Mapped Classes ({len(spec.exact_map)}):** {', '.join(spec.exact_map.values())}",
        f"- **Excluded / Incompatible Classes ({len(spec.incompatible_or_merged)}):** {', '.join(spec.incompatible_or_merged) if spec.incompatible_or_merged else 'None'}",
        "- **Uncertain (`-1`) Handling Policy:** `mask` (primary) vs. optional sensitivity runs (`zero`, `one`)",
        "",
        "## Per-Class Frozen Results Table (Fill Only From Executed Run)",
        "",
        "| NIH Class | External Support (+) | AUROC (95% CI) | AUPRC | Raw Thresh | Raw F1 / Prec / Rec | Cal Brier / ECE | Status |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    mapped_set = set(spec.exact_map.values())
    for cls in NIH_15_CLASSES:
        if cls in mapped_set:
            lines.append(f"| {cls} | `TBD` | `TBD` | `TBD` | `frozen` | `TBD` | `TBD` | `pending_run` |")
        else:
            lines.append(f"| {cls} | `N/A` | `Masked` | `Masked` | `N/A` | `Masked` | `Masked` | `excluded_incompatible` |")

    text = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    return text
