"""Unit tests for ChestXrayClassifier and GradCAMExplainer services."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.config import get_settings
from app.services.classifier import (
    ChestXrayClassifier,
    InvalidImageError,
    ModelLoadError,
    has_valid_image_magic_bytes,
)
from app.services.explainability import GradCAMExplainer, InvalidTargetClassError


@pytest.fixture(scope="module")
def real_classifier() -> ChestXrayClassifier:
    settings = get_settings()
    return ChestXrayClassifier(settings=settings)


@pytest.fixture(scope="module")
def sample_test_image_path() -> tuple[Path, str]:
    settings = get_settings()
    test_df = pd.read_csv(settings.project_root / "data" / "processed" / "test_metadata.csv")
    row = test_df.loc[test_df["Image Index"] == "00000076_000.png"].iloc[0]
    img_name = row["Image Index"]
    for folder in sorted((settings.project_root / "data" / "raw" / "images").glob("images_*")):
        cand = folder / "images" / img_name
        if cand.is_file():
            return cand, img_name
    pytest.fail(f"Sample test image {img_name} not found under data/raw/images")


def test_classifier_loads_and_matches_classes_and_thresholds(real_classifier: ChestXrayClassifier) -> None:
    assert real_classifier.model is not None
    assert len(real_classifier.disease_classes) == 15
    assert len(real_classifier.thresholds) == 15
    assert list(real_classifier.thresholds.keys()) == real_classifier.disease_classes
    assert all(0.0 <= v <= 1.0 for v in real_classifier.thresholds.values())
    assert real_classifier.checkpoint_epoch == 1


def test_classifier_predicts_15_finite_probs_matching_notebook9(
    real_classifier: ChestXrayClassifier,
    sample_test_image_path: tuple[Path, str],
) -> None:
    img_path, _ = sample_test_image_path
    res1 = real_classifier.predict_image(img_path)
    res2 = real_classifier.predict_image(img_path)

    preds = res1["predictions"]
    assert len(preds) == 15
    probs_map = {r["disease"]: r["probability"] for r in preds}
    probs_vec = np.array([probs_map[c] for c in real_classifier.disease_classes], dtype=np.float32)

    assert np.isfinite(probs_vec).all()
    assert (probs_vec >= 0.0).all() and (probs_vec <= 1.0).all()

    # Deterministic repeatability (no training randomness in inference transform)
    probs_vec_2 = np.array(
        [{r["disease"]: r["probability"] for r in res2["predictions"]}[c] for c in real_classifier.disease_classes],
        dtype=np.float32,
    )
    assert np.allclose(probs_vec, probs_vec_2, atol=1e-6)

    # Parity check against Notebook 9 held-out validation output if present
    val_probs_path = real_classifier.settings.project_root / "outputs" / "validation" / "test_probabilities.npy"
    if val_probs_path.is_file():
        val_probs = np.load(val_probs_path)
        assert np.allclose(probs_vec, val_probs[9], atol=1e-4)


def test_missing_checkpoint_raises_model_load_error(tmp_path: Path) -> None:
    settings = get_settings()
    bad_settings = type(settings)(
        project_root=settings.project_root,
        device_preference="cpu",
    )
    object.__setattr__(bad_settings, "checkpoint_path", tmp_path / "does_not_exist.pth")
    with pytest.raises(ModelLoadError, match="not found"):
        ChestXrayClassifier(settings=bad_settings)


def test_missing_and_invalid_images_are_handled(
    real_classifier: ChestXrayClassifier,
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        real_classifier.predict_image(tmp_path / "missing.png")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(InvalidImageError, match="empty"):
        real_classifier.predict_image(empty_file)

    text_file = tmp_path / "not_an_image.png"
    text_file.write_text("not actually a PNG image", encoding="utf-8")
    with pytest.raises(InvalidImageError):
        real_classifier.predict_image(text_file)


def test_gradcam_generates_overlay_and_always_cleans_hooks(
    real_classifier: ChestXrayClassifier,
    sample_test_image_path: tuple[Path, str],
) -> None:
    img_path, _ = sample_test_image_path
    explainer = GradCAMExplainer(real_classifier)
    out = explainer.generate_gradcam(img_path, target_class="Effusion")

    heatmap = out["heatmap"]
    assert heatmap.shape == (224, 224)
    assert np.isfinite(heatmap).all()
    assert float(heatmap.max()) > 0.0 and float(heatmap.std()) > 0.0
    assert out["overlay_png_bytes"].startswith(b"\x89PNG")
    assert out["hooks_cleaned"] is True

    layer = real_classifier.model.features.denseblock4
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0


def test_gradcam_invalid_class_and_hook_cleanup_on_exception(
    real_classifier: ChestXrayClassifier,
    sample_test_image_path: tuple[Path, str],
) -> None:
    img_path, _ = sample_test_image_path
    explainer = GradCAMExplainer(real_classifier)

    with pytest.raises(InvalidTargetClassError):
        explainer.generate_gradcam(img_path, target_class="NonExistentDisease")

    tensor, _ = real_classifier.preprocess_image(img_path)
    layer = real_classifier.model.features.denseblock4
    with patch.object(real_classifier.model, "forward", side_effect=RuntimeError("simulated forward failure")):
        with pytest.raises(RuntimeError, match="simulated forward failure"):
            explainer.compute_heatmap_from_tensor(tensor, target_class="Effusion")

    # Even after exception mid-forward, hooks MUST be completely removed
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0


def test_gradcam_plusplus_magic_bytes_and_dimensions(
    real_classifier: ChestXrayClassifier,
    sample_test_image_path: tuple[Path, str],
    tmp_path: Path,
) -> None:
    assert has_valid_image_magic_bytes(b"\x89PNG\r\n\x1a\nxxxx") is True
    assert has_valid_image_magic_bytes(b"%PDF-1.4") is False

    from PIL import Image

    tiny_png = tmp_path / "tiny.png"
    Image.new("L", (4, 4), color=128).save(tiny_png, format="PNG")
    with pytest.raises(InvalidImageError, match="below minimum"):
        real_classifier.predict_image(tiny_png)

    img_path, _ = sample_test_image_path
    explainer = GradCAMExplainer(real_classifier)
    out = explainer.generate_gradcam(img_path, target_class="Effusion", method="gradcam++")
    assert out["method"] == "Grad-CAM++"
    assert out["heatmap"].shape == (224, 224)
    assert np.isfinite(out["heatmap"]).all()
    assert out["hooks_cleaned"] is True
    layer = real_classifier.model.features.denseblock4
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0

    with pytest.raises(ValueError, match="Unsupported explainability method"):
        explainer.generate_gradcam(img_path, target_class="Effusion", method="integrated-gradients")


def test_preprocessing_matches_validation_transform_audit(
    real_classifier: ChestXrayClassifier,
) -> None:
    import json

    audit = json.loads(
        (real_classifier.settings.project_root / "outputs" / "validation" / "transform_audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert real_classifier.settings.image_size == audit["image_size"]
    assert list(real_classifier.settings.normalize_mean) == [0.5]
    assert list(real_classifier.settings.normalize_std) == [0.5]
    assert "Normalize(mean=[0.5], std=[0.5])" in audit["steps"]
