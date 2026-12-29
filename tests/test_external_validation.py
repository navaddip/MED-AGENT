"""Unit tests for Phase 4 external dataset label-mapping, DUA, and readiness checks."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from evaluation.external_validation import (
    NIH_15_CLASSES,
    map_external_record,
    render_external_validation_report_template,
    validate_external_dataset_readiness,
)

pytestmark = [pytest.mark.unit]


def test_chexpert_label_mapping_handles_exact_unmapped_and_uncertain() -> None:
    row = {
        "Atelectasis": 1.0,
        "Cardiomegaly": -1.0,  # uncertain
        "Consolidation": 0.0,
        "Edema": "",  # unmentioned negative
        "Pleural Effusion": 1.0,
        "No Finding": float("nan"),  # pandas NaN unmentioned negative in CheXpert
        "Pneumonia": 0.0,
        "Pneumothorax": 0.0,
    }
    mapped = map_external_record(row, "chexpert", uncertain_policy="mask")
    assert mapped["targets"]["Atelectasis"] == 1.0
    assert mapped["targets"]["Effusion"] == 1.0
    assert mapped["targets"]["Edema"] == 0.0
    assert mapped["targets"]["No Finding"] == 0.0
    assert mapped["targets"]["Cardiomegaly"] is None
    assert "Cardiomegaly" in mapped["masked_or_unmapped_classes"]
    for missing_cls in ("Emphysema", "Fibrosis", "Hernia", "Mass", "Nodule", "Pleural_Thickening"):
        assert mapped["targets"][missing_cls] is None

    mapped_zero = map_external_record(row, "chexpert", uncertain_policy="zero")
    assert mapped_zero["targets"]["Cardiomegaly"] == 0.0


def test_vindr_cxr_mapping_excludes_merged_nodule_mass_and_masks_nan() -> None:
    row = {
        "Atelectasis": 0,
        "Cardiomegaly": 1,
        "Consolidation": 0,
        "Pleural effusion": 1,
        "Infiltration": 0,
        "No finding": 0,
        "Pleural thickening": 1,
        "Pneumothorax": 0,
        "Pulmonary fibrosis": float("nan"),
    }
    mapped = map_external_record(row, "vindr_cxr")
    assert mapped["targets"]["Effusion"] == 1.0
    assert mapped["targets"]["Pleural_Thickening"] == 1.0
    # VinDr treats missing/NaN annotation as masked rather than silent 0.0 negative
    assert mapped["targets"]["Fibrosis"] is None
    assert mapped["targets"]["Mass"] is None
    assert mapped["targets"]["Nodule"] is None
    assert len(mapped["targets"]) == len(NIH_15_CLASSES)


def test_mimic_cxr_schema_and_readiness_guards() -> None:
    cols = ["subject_id", "Atelectasis", "Pleural Effusion", "Pneumothorax"]
    with pytest.raises(PermissionError, match="Authorized Data Use Agreement"):
        validate_external_dataset_readiness(cols, "mimic_cxr", dua_confirmed=False)

    with pytest.raises(ValueError, match="non-frontal views"):
        validate_external_dataset_readiness(
            cols,
            "mimic_cxr",
            dua_confirmed=True,
            views_present={"PA", "LATERAL"},
        )

    with pytest.raises(ValueError, match="Patient overlap"):
        validate_external_dataset_readiness(
            cols,
            "mimic_cxr",
            dua_confirmed=True,
            external_patient_ids={"1001", "1002"},
            nih_patient_ids={"1002", "9999"},
        )

    res = validate_external_dataset_readiness(
        cols,
        "mimic_cxr",
        dua_confirmed=True,
        views_present={"PA", "AP"},
        image_bit_depth=16,
    )
    assert res["ready"] is True
    assert res["mapped_nih_classes"] == ["Atelectasis", "Effusion", "Pneumothorax"]
    assert any("16-bit" in w for w in res["warnings"])


def test_invalid_external_schema_and_report_template(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported external dataset schema"):
        map_external_record({}, "unknown_benchmark")

    with pytest.raises(ValueError, match="None of the expected 'chexpert' columns"):
        validate_external_dataset_readiness(["wrong_col"], "chexpert", dua_confirmed=True)

    out_md = tmp_path / "external_report.md"
    txt = render_external_validation_report_template("vindr_cxr", out_path=out_md)
    assert out_md.is_file()
    assert "PENDING_AUTHORIZED_DATASET" in txt
    assert "| Mass | `N/A` | `Masked` |" in txt
    assert not math.isnan(float("0.0"))
