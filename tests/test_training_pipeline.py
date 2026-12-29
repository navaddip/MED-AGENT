"""Unit tests for controlled training utilities, patient-split guards, and AUROC checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="PyTorch is required for training utility tests")

from app.services.classifier import build_densenet121
from training.densenet_trainer import (
    EarlyStopping,
    compute_classification_metrics_from_logits,
    load_model_state_flexible,
    resolve_project_dir,
    save_checkpoint,
    verify_patient_splits_disjoint,
)


@pytest.mark.unit
def test_resolve_project_dir_and_disjoint_patient_splits(tmp_path: Path) -> None:
    root = resolve_project_dir(Path(__file__).resolve().parents[1])
    assert (root / "app").is_dir()

    tr = pd.DataFrame({"Patient ID": ["P1", "P2"]})
    va = pd.DataFrame({"Patient ID": ["P3", "P4"]})
    te = pd.DataFrame({"Patient ID": ["P5", "P6"]})
    audit = verify_patient_splits_disjoint(tr, va, te)
    assert audit == {
        "train_rows": 2,
        "train_patients": 2,
        "val_rows": 2,
        "val_patients": 2,
        "test_rows": 2,
        "test_patients": 2,
    }

    va_leak = pd.DataFrame({"Patient ID": ["P1", "P4"]})
    with pytest.raises(ValueError, match="Patient leakage detected"):
        verify_patient_splits_disjoint(tr, va_leak, te)


@pytest.mark.unit
def test_early_stopping_max_and_min_modes() -> None:
    es_max = EarlyStopping(patience=2, mode="max")
    assert es_max(0.80) is False
    assert es_max(0.82) is False
    assert es_max(0.81) is False
    assert es_max(0.815) is True

    es_min = EarlyStopping(patience=2, mode="min")
    assert es_min(1.0) is False
    assert es_min(1.1) is False
    assert es_min(1.2) is True


@pytest.mark.unit
def test_compute_classification_metrics_from_logits_and_sparse_guard() -> None:
    classes = ["Atelectasis", "Effusion", "Hernia"]
    targets = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=np.float32)
    logits = np.array([[2.0, -2.0, -3.0], [-2.0, 2.0, -3.0], [2.0, 2.0, -3.0], [-2.0, -2.0, -3.0]], dtype=np.float32)
    metrics = compute_classification_metrics_from_logits(targets, logits, classes)
    assert metrics["macro_auroc"] == 1.0
    assert metrics["micro_auroc"] == 1.0
    assert metrics["macro_f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["per_class"][2]["auroc"] is None  # zero positives in Hernia handled cleanly


@pytest.mark.unit
@pytest.mark.torch
def test_save_and_load_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = build_densenet121(num_classes=15)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    ckpt_file = tmp_path / "best_val_auc.pth"

    save_checkpoint(
        model=model,
        optimizer=opt,
        scheduler=sched,
        epoch=5,
        val_loss=1.096,
        filepath=ckpt_file,
        val_macro_auroc=0.8170,
        val_micro_auroc=0.8410,
        seed=42,
        learning_rate=5e-5,
        extra_config={"weighting_mode": "double"},
    )
    assert ckpt_file.is_file()

    model2 = build_densenet121(num_classes=15)
    meta = load_model_state_flexible(model2, ckpt_file, torch.device("cpu"))
    assert meta["epoch"] == 5
    assert meta["selection_metric"] == "val_macro_auroc"
    assert meta["val_macro_auroc"] == pytest.approx(0.8170, abs=1e-6)
    assert meta["learning_rate"] == pytest.approx(5e-5, abs=1e-8)
    assert meta["seed"] == 42
