"""Unit tests for Phase 3 validation-only calibration logic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.services.calibration import (
    apply_calibration,
    compute_ece_10bins,
    compute_multilabel_metrics,
    fit_global_temperature,
    fit_per_class_platt_scaling,
    fit_per_class_temperature,
    load_calibration_parameters,
    optimize_validation_thresholds,
)


@pytest.mark.unit
def test_calibration_rejects_validation_test_patient_overlap() -> None:
    logits = np.zeros((10, 2), dtype=np.float32)
    targets = np.zeros((10, 2), dtype=np.float32)
    targets[:5, 0] = 1.0
    targets[5:, 1] = 1.0
    shared = {"P001", "P002"}
    other = {"P002", "P003"}

    with pytest.raises(ValueError, match="Data leakage"):
        fit_global_temperature(logits, targets, val_patient_ids=shared, test_patient_ids=other)
    with pytest.raises(ValueError, match="Data leakage"):
        fit_per_class_temperature(logits, targets, ["A", "B"], val_patient_ids=shared, test_patient_ids=other)
    with pytest.raises(ValueError, match="Data leakage"):
        fit_per_class_platt_scaling(logits, targets, ["A", "B"], val_patient_ids=shared, test_patient_ids=other)
    with pytest.raises(ValueError, match="Data leakage"):
        optimize_validation_thresholds(logits, targets, ["A", "B"], val_patient_ids=shared, test_patient_ids=other)


@pytest.mark.unit
def test_calibration_improves_overconfident_synthetic_logits_without_touching_test() -> None:
    rng = np.random.default_rng(7)
    n_val, n_test = 400, 300
    classes = ["DiseaseA", "DiseaseB"]

    # Generate true probabilities low prevalence (~0.15) but deliberately overconfident raw logits (* 3.5 + 1.2)
    val_true_p = rng.beta(1.5, 8.5, size=(n_val, 2))
    val_y = rng.binomial(1, val_true_p).astype(np.float32)
    val_logits = (np.log(val_true_p / (1.0 - val_true_p)) * 2.8 + 1.4).astype(np.float32)

    test_true_p = rng.beta(1.5, 8.5, size=(n_test, 2))
    test_y = rng.binomial(1, test_true_p).astype(np.float32)
    test_logits = (np.log(test_true_p / (1.0 - test_true_p)) * 2.8 + 1.4).astype(np.float32)

    val_pids = {f"VAL-{i}" for i in range(n_val)}
    test_pids = {f"TEST-{i}" for i in range(n_test)}

    g_spec = fit_global_temperature(val_logits, val_y, val_pids, test_pids)
    pc_spec = fit_per_class_temperature(
        val_logits,
        val_y,
        classes,
        global_fallback_temp=g_spec["temperature"],
        min_positive_support=10,
        val_patient_ids=val_pids,
        test_patient_ids=test_pids,
    )
    pl_spec = fit_per_class_platt_scaling(
        val_logits, val_y, classes, min_positive_support=10, val_patient_ids=val_pids, test_patient_ids=test_pids
    )

    raw_probs = apply_calibration(test_logits, {"method": "uncalibrated_baseline"}, classes)
    pl_probs = apply_calibration(test_logits, pl_spec, classes)
    pc_probs = apply_calibration(test_logits, pc_spec, classes)

    raw_metrics = compute_multilabel_metrics(raw_probs, test_y, classes, [0.5, 0.5])
    pl_metrics = compute_multilabel_metrics(pl_probs, test_y, classes, [0.5, 0.5])
    pc_metrics = compute_multilabel_metrics(pc_probs, test_y, classes, [0.5, 0.5])

    assert pl_metrics["aggregate"]["mean_ece_10bins"] < raw_metrics["aggregate"]["mean_ece_10bins"]
    assert pl_metrics["aggregate"]["macro_brier_score"] < raw_metrics["aggregate"]["macro_brier_score"]
    assert pc_metrics["aggregate"]["mean_ece_10bins"] >= 0.0


@pytest.mark.unit
def test_sparse_class_falls_back_to_safe_prior() -> None:
    logits = np.zeros((30, 2), dtype=np.float32)
    targets = np.zeros((30, 2), dtype=np.float32)
    targets[:20, 0] = 1.0
    targets[0, 1] = 1.0  # only 1 positive (< 25 support)

    spec = fit_per_class_temperature(
        logits, targets, ["Common", "Rare"], global_fallback_temp=1.75, min_positive_support=25
    )
    assert spec["temperatures"]["Rare"] == 1.75
    assert spec["details"]["Rare"]["status"] == "fallback_to_global_insufficient_support"


@pytest.mark.unit
def test_load_calibration_parameters_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"selected_method": "global_temperature_scaling", "methods": {}}), encoding="utf-8")
    loaded = load_calibration_parameters(p)
    assert loaded["selected_method"] == "global_temperature_scaling"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid calibration parameters"):
        load_calibration_parameters(bad)


@pytest.mark.unit
def test_calibration_schema_and_synthetic_parameter_separation(synthetic_workspace: dict) -> None:
    classes = json.loads(synthetic_workspace["classes_path"].read_text(encoding="utf-8"))
    raw_thresholds = json.loads(synthetic_workspace["thresholds_path"].read_text(encoding="utf-8"))
    cal_params = load_calibration_parameters(synthetic_workspace["cal_path"])

    assert cal_params["selected_method"] == "per_class_platt_scaling"
    cal_thresholds = cal_params["thresholds_by_method"]["per_class_platt_scaling"]
    assert list(cal_thresholds.keys()) == classes
    assert list(raw_thresholds.keys()) == classes
    assert any(abs(raw_thresholds[c] - cal_thresholds[c]) > 0.1 for c in classes)

    from app.schemas import DiseasePrediction, ExplainResponse

    dp = DiseasePrediction(disease="Effusion", probability=0.82, threshold=0.79, predicted_positive=True)
    assert dp.score_type == "raw_uncalibrated_sigmoid"
    assert dp.calibrated_probability is None

    er = ExplainResponse(
        image_filename="x.png",
        method="Grad-CAM",
        target_layer="model.features.denseblock4",
        target_class="Effusion",
        class_index=4,
        probability=0.82,
        threshold=0.79,
        heatmap_shape=[224, 224],
        heatmap_stats={"min": 0.0, "max": 1.0, "mean": 0.2},
        overlay_base64="AAAA",
        hooks_cleaned=True,
        attribution_note="coarse",
    )
    assert er.score_type == "raw_uncalibrated_sigmoid"


@pytest.mark.integration
@pytest.mark.artifacts
def test_frozen_project_calibration_artifacts_and_schema_separation() -> None:
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "data" / "processed" / "disease_classes.json",
        root / "outputs" / "evaluation" / "optimal_thresholds.json",
        root / "outputs" / "calibration" / "calibrated_thresholds.json",
        root / "outputs" / "calibration" / "calibration_parameters.json",
    ]
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    if missing:
        pytest.skip(f"Missing gitignored calibration artifacts: {', '.join(missing)}")

    classes = json.loads((root / "data" / "processed" / "disease_classes.json").read_text(encoding="utf-8"))
    raw_thresholds = json.loads((root / "outputs" / "evaluation" / "optimal_thresholds.json").read_text(encoding="utf-8"))
    cal_thresholds = json.loads((root / "outputs" / "calibration" / "calibrated_thresholds.json").read_text(encoding="utf-8"))
    cal_params = load_calibration_parameters(root / "outputs" / "calibration" / "calibration_parameters.json")

    assert cal_params["selected_method"] == "per_class_platt_scaling"
    assert list(cal_thresholds.keys()) == classes
    assert list(raw_thresholds.keys()) == classes
    assert any(abs(raw_thresholds[c] - cal_thresholds[c]) > 0.1 for c in classes)

    platt_map = cal_params["methods"]["per_class_platt_scaling"]["parameters"]
    for cls in classes:
        assert float(platt_map[cls]["scale"]) > 0.0
        assert int(platt_map[cls]["support_positive"]) >= 25
