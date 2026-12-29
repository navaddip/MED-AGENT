"""Unit tests and optional real-artifact/GPU integration tests for classifier and Grad-CAM."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch", reason="PyTorch is required for classifier and Grad-CAM tests")

from app.config import get_settings
from app.services.classifier import (
    ChestXrayClassifier,
    InvalidImageError,
    ModelLoadError,
    build_inference_transform,
    has_valid_image_magic_bytes,
)
from app.services.explainability import GradCAMExplainer, InvalidTargetClassError
from tests.conftest import PROJECT_ROOT, has_real_checkpoint_and_sample_image


@pytest.fixture(scope="module")
def synth_classifier(synthetic_workspace: dict) -> ChestXrayClassifier:
    return ChestXrayClassifier(settings=synthetic_workspace["settings"])


@pytest.mark.unit
@pytest.mark.torch
def test_classifier_loads_and_matches_classes_and_thresholds(synth_classifier: ChestXrayClassifier) -> None:
    assert synth_classifier.model is not None
    assert len(synth_classifier.disease_classes) == 15
    assert len(synth_classifier.thresholds) == 15
    assert list(synth_classifier.thresholds.keys()) == synth_classifier.disease_classes
    assert all(0.0 <= v <= 1.0 for v in synth_classifier.thresholds.values())
    assert synth_classifier.checkpoint_epoch == 1


@pytest.mark.unit
@pytest.mark.torch
def test_classifier_predicts_15_finite_probs_deterministically(
    synth_classifier: ChestXrayClassifier,
    synthetic_workspace: dict,
) -> None:
    img_path = synthetic_workspace["sample_image_path"]
    res1 = synth_classifier.predict_image(img_path)
    res2 = synth_classifier.predict_image(img_path)

    preds = res1["predictions"]
    assert len(preds) == 15
    probs_map = {r["disease"]: r["probability"] for r in preds}
    probs_vec = np.array([probs_map[c] for c in synth_classifier.disease_classes], dtype=np.float32)

    assert np.isfinite(probs_vec).all()
    assert (probs_vec >= 0.0).all() and (probs_vec <= 1.0).all()

    probs_vec_2 = np.array(
        [{r["disease"]: r["probability"] for r in res2["predictions"]}[c] for c in synth_classifier.disease_classes],
        dtype=np.float32,
    )
    assert np.allclose(probs_vec, probs_vec_2, atol=1e-6)


@pytest.mark.unit
@pytest.mark.torch
def test_missing_checkpoint_raises_model_load_error(synthetic_workspace: dict, tmp_path: Path) -> None:
    base_settings = synthetic_workspace["settings"]
    bad_settings = type(base_settings)(
        project_root=synthetic_workspace["root"],
        device_preference="cpu",
    )
    object.__setattr__(bad_settings, "classes_path", synthetic_workspace["classes_path"])
    object.__setattr__(bad_settings, "thresholds_path", synthetic_workspace["thresholds_path"])
    object.__setattr__(bad_settings, "checkpoint_path", tmp_path / "does_not_exist.pth")
    with pytest.raises(ModelLoadError, match="Model checkpoint not found"):
        ChestXrayClassifier(settings=bad_settings)


@pytest.mark.unit
@pytest.mark.torch
def test_missing_and_invalid_images_are_handled(
    synth_classifier: ChestXrayClassifier,
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        synth_classifier.predict_image(tmp_path / "missing.png")

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(InvalidImageError, match="empty"):
        synth_classifier.predict_image(empty_file)

    text_file = tmp_path / "not_an_image.png"
    text_file.write_text("not actually a PNG image", encoding="utf-8")
    with pytest.raises(InvalidImageError):
        synth_classifier.predict_image(text_file)


@pytest.mark.unit
@pytest.mark.torch
def test_gradcam_generates_overlay_and_always_cleans_hooks(
    synth_classifier: ChestXrayClassifier,
    synthetic_workspace: dict,
) -> None:
    img_path = synthetic_workspace["sample_image_path"]
    explainer = GradCAMExplainer(synth_classifier)
    out = explainer.generate_gradcam(img_path, target_class="Effusion")

    heatmap = out["heatmap"]
    assert heatmap.shape == (224, 224)
    assert np.isfinite(heatmap).all()
    assert float(heatmap.max()) >= float(heatmap.min()) >= 0.0
    assert out["overlay_png_bytes"].startswith(b"\x89PNG")
    assert out["hooks_cleaned"] is True

    layer = synth_classifier.model.features.denseblock4
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0


@pytest.mark.unit
@pytest.mark.torch
def test_gradcam_invalid_class_and_hook_cleanup_on_exception(
    synth_classifier: ChestXrayClassifier,
    synthetic_workspace: dict,
) -> None:
    img_path = synthetic_workspace["sample_image_path"]
    explainer = GradCAMExplainer(synth_classifier)

    with pytest.raises(InvalidTargetClassError):
        explainer.generate_gradcam(img_path, target_class="NonExistentDisease")

    tensor, _ = synth_classifier.preprocess_image(img_path)
    layer = synth_classifier.model.features.denseblock4
    with patch.object(synth_classifier.model, "forward", side_effect=RuntimeError("simulated forward failure")):
        with pytest.raises(RuntimeError, match="simulated forward failure"):
            explainer.compute_heatmap_from_tensor(tensor, target_class="Effusion")

    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0


@pytest.mark.unit
@pytest.mark.torch
def test_gradcam_plusplus_magic_bytes_and_dimensions(
    synth_classifier: ChestXrayClassifier,
    synthetic_workspace: dict,
    tmp_path: Path,
) -> None:
    assert has_valid_image_magic_bytes(b"\x89PNG\r\n\x1a\nxxxx") is True
    assert has_valid_image_magic_bytes(b"%PDF-1.4") is False

    from PIL import Image

    tiny_png = tmp_path / "tiny.png"
    Image.new("L", (4, 4), color=128).save(tiny_png, format="PNG")
    with pytest.raises(InvalidImageError, match="below minimum"):
        synth_classifier.predict_image(tiny_png)

    img_path = synthetic_workspace["sample_image_path"]
    explainer = GradCAMExplainer(synth_classifier)
    out = explainer.generate_gradcam(img_path, target_class="Effusion", method="gradcam++")
    assert out["method"] == "Grad-CAM++"
    assert out["heatmap"].shape == (224, 224)
    assert np.isfinite(out["heatmap"]).all()
    assert out["hooks_cleaned"] is True
    layer = synth_classifier.model.features.denseblock4
    assert len(layer._forward_hooks) == 0
    assert len(layer._backward_hooks) == 0
    assert len(layer._backward_pre_hooks) == 0

    with pytest.raises(ValueError, match="Unsupported explainability method"):
        explainer.generate_gradcam(img_path, target_class="Effusion", method="integrated-gradients")


@pytest.mark.unit
@pytest.mark.torch
def test_inference_transform_contract_matches_training_normalization() -> None:
    comp = build_inference_transform()
    rendered = [repr(step) for step in comp.transforms]
    assert any("Resize(size=(224, 224)" in s for s in rendered)
    assert any("ToTensor()" in s for s in rendered)
    assert any("Normalize(mean=[0.5], std=[0.5])" in s for s in rendered)


@pytest.mark.integration
@pytest.mark.artifacts
@pytest.mark.torch
def test_real_checkpoint_parity_matches_notebook9() -> None:
    available, reason = has_real_checkpoint_and_sample_image()
    if not available:
        pytest.skip(reason)

    settings = get_settings(PROJECT_ROOT)
    clf = ChestXrayClassifier(settings=settings)
    assert clf.checkpoint_epoch == 1

    test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "test_metadata.csv")
    img_name = str(test_df.loc[test_df["Image Index"] == "00000076_000.png"].iloc[0]["Image Index"])
    img_path = next((PROJECT_ROOT / "data" / "raw" / "images").rglob(img_name))

    res = clf.predict_image(img_path)
    probs_map = {r["disease"]: r["probability"] for r in res["predictions"]}
    probs_vec = np.array([probs_map[c] for c in clf.disease_classes], dtype=np.float32)

    val_probs_path = PROJECT_ROOT / "outputs" / "validation" / "test_probabilities.npy"
    if not val_probs_path.is_file():
        pytest.skip("Missing gitignored outputs/validation/test_probabilities.npy for NB09 array parity check")
    val_probs = np.load(val_probs_path)
    assert np.allclose(probs_vec, val_probs[9], atol=1e-4)

    explainer = GradCAMExplainer(clf)
    gcam = explainer.generate_gradcam(img_path, target_class="Effusion", method="gradcam")
    assert float(gcam["heatmap"].std()) > 0.0
    assert gcam["hooks_cleaned"] is True


@pytest.mark.integration
@pytest.mark.artifacts
@pytest.mark.torch
def test_real_preprocessing_matches_validation_transform_audit() -> None:
    audit_path = PROJECT_ROOT / "outputs" / "validation" / "transform_audit.json"
    if not audit_path.is_file():
        pytest.skip("Missing gitignored outputs/validation/transform_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    settings = get_settings(PROJECT_ROOT)
    assert settings.image_size == audit["image_size"]
    assert list(settings.normalize_mean) == [0.5]
    assert list(settings.normalize_std) == [0.5]
    assert "Normalize(mean=[0.5], std=[0.5])" in audit["steps"]


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.artifacts
@pytest.mark.torch
def test_gpu_cuda_classifier_inference(synthetic_xray_png_bytes: tuple[str, bytes], tmp_path: Path) -> None:
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available on this host")
    available, reason = has_real_checkpoint_and_sample_image()
    if not available:
        pytest.skip(reason)

    settings = get_settings(PROJECT_ROOT)
    object.__setattr__(settings, "device_preference", "cuda")
    clf = ChestXrayClassifier(settings=settings)
    assert clf.device.type == "cuda"

    img_name, img_bytes = synthetic_xray_png_bytes
    img_path = tmp_path / img_name
    img_path.write_bytes(img_bytes)
    res = clf.predict_image(img_path)
    assert len(res["predictions"]) == 15
