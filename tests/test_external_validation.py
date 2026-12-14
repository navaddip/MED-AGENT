"""Unit tests for Phase 4 external dataset label-mapping compatibility."""

from __future__ import annotations

import pytest

from evaluation.external_validation import NIH_15_CLASSES, map_external_record


def test_chexpert_label_mapping_handles_exact_unmapped_and_uncertain() -> None:
    row = {
        "Atelectasis": 1.0,
        "Cardiomegaly": -1.0,  # uncertain
        "Consolidation": 0.0,
        "Edema": "",  # unmentioned negative
        "Pleural Effusion": 1.0,
        "No Finding": 0.0,
        "Pneumonia": 0.0,
        "Pneumothorax": 0.0,
    }
    mapped = map_external_record(row, "chexpert", uncertain_policy="mask")
    assert mapped["targets"]["Atelectasis"] == 1.0
    assert mapped["targets"]["Effusion"] == 1.0
    assert mapped["targets"]["Edema"] == 0.0
    assert mapped["targets"]["Cardiomegaly"] is None
    assert "Cardiomegaly" in mapped["masked_or_unmapped_classes"]
    for missing_cls in ("Emphysema", "Fibrosis", "Hernia", "Mass", "Nodule", "Pleural_Thickening"):
        assert mapped["targets"][missing_cls] is None

    mapped_zero = map_external_record(row, "chexpert", uncertain_policy="zero")
    assert mapped_zero["targets"]["Cardiomegaly"] == 0.0


def test_vindr_cxr_mapping_excludes_merged_nodule_mass() -> None:
    row = {
        "Atelectasis": 0,
        "Cardiomegaly": 1,
        "Consolidation": 0,
        "Pleural effusion": 1,
        "Infiltration": 0,
        "No finding": 0,
        "Pleural thickening": 1,
        "Pneumothorax": 0,
        "Pulmonary fibrosis": 1,
    }
    mapped = map_external_record(row, "vindr_cxr")
    assert mapped["targets"]["Effusion"] == 1.0
    assert mapped["targets"]["Fibrosis"] == 1.0
    assert mapped["targets"]["Pleural_Thickening"] == 1.0
    assert mapped["targets"]["Mass"] is None
    assert mapped["targets"]["Nodule"] is None
    assert len(mapped["targets"]) == len(NIH_15_CLASSES)


def test_invalid_external_schema_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unsupported external dataset schema"):
        map_external_record({}, "unknown_benchmark")
