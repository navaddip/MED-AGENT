"""Label-mapping compatibility helpers for external chest radiograph benchmarks.

Supports strict frozen-model evaluation without retraining if a user obtains
authorized local access to external datasets (CheXpert, MIMIC-CXR, VinDr-CXR,
PadChest). Unmapped or ambiguous composite classes are explicitly masked out
rather than fabricated.
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class SchemaSpec:
    name: str
    exact_map: dict[str, str]  # external_col -> nih_class
    incompatible_or_merged: tuple[str, ...]


EXTERNAL_SCHEMAS: dict[str, SchemaSpec] = {
    "chexpert": SchemaSpec(
        name="CheXpert / MIMIC-CXR (14 CheXpert Observations)",
        exact_map={
            "Atelectasis": "Atelectasis",
            "Cardiomegaly": "Cardiomegaly",
            "Consolidation": "Consolidation",
            "Edema": "Edema",
            "Pleural Effusion": "Effusion",
            "No Finding": "No Finding",
            "Pneumonia": "Pneumonia",
            "Pneumothorax": "Pneumothorax",
        },
        incompatible_or_merged=(
            "Emphysema",
            "Fibrosis",
            "Hernia",
            "Infiltration",
            "Mass",
            "Nodule",
            "Pleural_Thickening",
        ),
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
    ),
    "padchest": SchemaSpec(
        name="PadChest (Mapped English UMLS Radiographic Labels)",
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
    ),
}


def map_external_record(
    record: dict[str, Any],
    schema_key: str,
    uncertain_policy: str = "mask",
) -> dict[str, Any]:
    """Map one external dataset annotation row onto NIH-15 targets with validity mask."""
    key = schema_key.strip().lower()
    if key not in EXTERNAL_SCHEMAS:
        raise ValueError(f"Unsupported external dataset schema {schema_key!r}; expected one of {list(EXTERNAL_SCHEMAS)}")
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
        if raw_val is None or str(raw_val).strip() == "":
            # CheXpert blanks denote negative / unmentioned unless uncertain policy says otherwise
            targets[nih_cls] = 0.0
            evaluated_classes.append(nih_cls)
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
