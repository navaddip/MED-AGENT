"""DenseNet121 multi-label chest X-ray classification service."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, UnidentifiedImageError
from torchvision.models import densenet121

from app.config import Settings, get_settings
from app.services.calibration import apply_calibration, load_calibration_parameters


class ModelLoadError(RuntimeError):
    """Raised when the checkpoint, class list, or thresholds cannot be loaded safely."""


class InvalidImageError(ValueError):
    """Raised when an input file or byte payload is missing, empty, or unreadable as an image."""


def build_densenet121(num_classes: int = 15) -> nn.Module:
    """Build the exact Notebook 3 DenseNet121 architecture adapted for 1-channel grayscale input."""
    model = densenet121(weights=None)
    old_conv = model.features.conv0
    model.features.conv0 = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features=in_features, out_features=num_classes)
    return model


def build_inference_transform(
    image_size: int = 224,
    mean: tuple[float, ...] = (0.5,),
    std: tuple[float, ...] = (0.5,),
) -> T.Compose:
    """Build the exact Notebook 3/4 inference transform (no training augmentations)."""
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=list(mean), std=list(std)),
    ])


MIN_IMAGE_DIMENSION = 16
MAX_IMAGE_DIMENSION = 10000


def has_valid_image_magic_bytes(raw_bytes: bytes) -> bool:
    """Verify binary header matches PNG, JPEG, BMP, TIFF, or WebP signatures."""
    if len(raw_bytes) < 4:
        return False
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if raw_bytes[:3] == b"\xff\xd8\xff":
        return True
    if raw_bytes[:2] == b"BM":
        return True
    if raw_bytes[:4] in (b"II*\x00", b"MM\x00*"):
        return True
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return True
    return False


def resolve_torch_device(device_preference: str = "auto") -> torch.device:
    """Resolve PyTorch execution device cleanly from configuration."""
    pref = (device_preference or "auto").strip().lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(pref)


class ChestXrayClassifier:
    """Inference wrapper for the trained 15-class DenseNet121 chest radiograph classifier."""

    def __init__(self, settings: Settings | None = None, load_on_init: bool = True) -> None:
        self.settings = settings or get_settings()
        self.device = resolve_torch_device(self.settings.device_preference)
        self.transform = build_inference_transform(
            image_size=self.settings.image_size,
            mean=self.settings.normalize_mean,
            std=self.settings.normalize_std,
        )
        self.disease_classes: list[str] = []
        self.thresholds: dict[str, float] = {}
        self.calibration_payload: dict[str, Any] | None = None
        self.calibration_method: str | None = None
        self.calibration_spec: dict[str, Any] | None = None
        self.calibrated_thresholds: dict[str, float] = {}
        self.model: nn.Module | None = None
        self.checkpoint_epoch: int | None = None
        self.checkpoint_validation_loss: float | None = None

        if load_on_init:
            self.load_model()

    def load_classes_and_thresholds(self) -> tuple[list[str], dict[str, float]]:
        """Load and cross-validate the saved 15 class names and validation-derived thresholds."""
        if not self.settings.classes_path.is_file():
            raise ModelLoadError(f"Disease classes file not found: {self.settings.classes_path}")
        if not self.settings.thresholds_path.is_file():
            raise ModelLoadError(f"Optimal thresholds file not found: {self.settings.thresholds_path}")

        try:
            classes = json.loads(self.settings.classes_path.read_text(encoding="utf-8"))
            thresholds_raw = json.loads(self.settings.thresholds_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelLoadError(f"Failed parsing class/threshold config: {exc}") from exc

        if not isinstance(classes, list) or len(classes) != 15:
            raise ModelLoadError(f"Expected 15 disease classes, got {len(classes) if isinstance(classes, list) else type(classes)}")
        if not isinstance(thresholds_raw, dict) or list(thresholds_raw.keys()) != classes:
            raise ModelLoadError("Thresholds keys do not match disease_classes.json order.")

        validated_thresholds: dict[str, float] = {}
        for cls_name in classes:
            val = thresholds_raw[cls_name]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ModelLoadError(f"Invalid non-finite threshold for {cls_name}: {val!r}")
            fval = float(val)
            if not (0.0 <= fval <= 1.0):
                raise ModelLoadError(f"Threshold out of [0, 1] for {cls_name}: {fval}")
            validated_thresholds[cls_name] = fval

        return classes, validated_thresholds

    def load_model(self) -> nn.Module:
        """Strictly load DenseNet121 weights from the saved checkpoint (never uses strict=False)."""
        self.disease_classes, self.thresholds = self.load_classes_and_thresholds()
        ckpt_path = self.settings.checkpoint_path
        if not ckpt_path.is_file():
            raise ModelLoadError(f"Model checkpoint not found: {ckpt_path}")

        try:
            checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        except Exception as exc:
            raise ModelLoadError(f"Failed to load checkpoint {ckpt_path}: {exc}") from exc

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            self.checkpoint_epoch = int(checkpoint["epoch"]) if "epoch" in checkpoint else None
            val_loss = checkpoint.get("validation_loss")
            self.checkpoint_validation_loss = float(val_loss) if val_loss is not None else None
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise ModelLoadError(f"Unsupported checkpoint type: {type(checkpoint).__name__}")

        model = build_densenet121(num_classes=len(self.disease_classes))
        try:
            # strict=True enforces exact parameter/layer match; mismatches are surfaced immediately.
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise ModelLoadError(f"Checkpoint state_dict mismatch under strict=True: {exc}") from exc

        model = model.to(self.device)
        model.eval()
        self.model = model
        self._load_optional_calibration()
        return model

    def _load_optional_calibration(self) -> None:
        """Load optional validation-fitted calibration parameters if present (never fatal)."""
        self.calibration_payload = None
        self.calibration_method = None
        self.calibration_spec = None
        self.calibrated_thresholds = {}
        cal_path = getattr(self.settings, "calibration_parameters_path", None)
        if cal_path is None or not Path(cal_path).is_file():
            return
        try:
            payload = load_calibration_parameters(Path(cal_path))
            selected = str(payload["selected_method"])
            spec = payload["methods"][selected]
            thresh_map = (payload.get("thresholds_by_method") or {}).get(selected) or {}
            self.calibration_payload = payload
            self.calibration_method = selected
            self.calibration_spec = spec
            self.calibrated_thresholds = {k: float(v) for k, v in thresh_map.items()}
        except Exception:
            self.calibration_payload = None
            self.calibration_method = None
            self.calibration_spec = None
            self.calibrated_thresholds = {}

    def _open_grayscale_pil(self, source: str | Path | bytes) -> Image.Image:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found: {path}")
            if path.stat().st_size == 0:
                raise InvalidImageError(f"Image file is empty: {path}")
            raw_bytes = path.read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            if len(source) == 0:
                raise InvalidImageError("Uploaded image payload is empty.")
            raw_bytes = bytes(source)
        else:
            raise InvalidImageError(f"Unsupported image input type: {type(source).__name__}")

        if not has_valid_image_magic_bytes(raw_bytes):
            raise InvalidImageError(
                "Invalid image header bytes; expected PNG, JPEG, BMP, TIFF, or WebP."
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as verify_img:
                width, height = verify_img.size
                if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                    raise InvalidImageError(
                        f"Image dimensions {width}x{height} are below minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}."
                    )
                if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                    raise InvalidImageError(
                        f"Image dimensions {width}x{height} exceed maximum {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}."
                    )
                verify_img.verify()
            with Image.open(io.BytesIO(raw_bytes)) as loaded_img:
                return loaded_img.convert("L")
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise InvalidImageError(f"Invalid or corrupted image content: {exc}") from exc

    def preprocess_image(self, image_path: str | Path) -> tuple[torch.Tensor, Image.Image]:
        """Validate, open as 1-channel grayscale, and transform an image file on disk."""
        gray_pil = self._open_grayscale_pil(image_path)
        tensor = self.transform(gray_pil).unsqueeze(0).to(self.device)
        return tensor, gray_pil

    def preprocess_bytes(self, image_bytes: bytes) -> tuple[torch.Tensor, Image.Image]:
        """Validate, open as 1-channel grayscale, and transform raw image bytes."""
        gray_pil = self._open_grayscale_pil(image_bytes)
        tensor = self.transform(gray_pil).unsqueeze(0).to(self.device)
        return tensor, gray_pil

    def predict_tensor(self, image_tensor: torch.Tensor) -> dict[str, Any]:
        """Run inference_mode() on a preprocessed [1, 1, H, W] tensor."""
        if self.model is None:
            raise ModelLoadError("Classifier model is not loaded.")

        self.model.eval()
        with torch.inference_mode():
            logits = self.model(image_tensor.to(self.device))
            logits_np = logits.detach().cpu().numpy().astype(np.float32)
            probs = torch.sigmoid(logits)[0].detach().cpu().numpy().astype(np.float32)

        if probs.shape != (len(self.disease_classes),) or not np.isfinite(probs).all():
            raise RuntimeError("Model produced invalid shape or non-finite probabilities.")

        cal_probs: np.ndarray | None = None
        if self.calibration_spec is not None:
            try:
                cal_probs = apply_calibration(logits_np, self.calibration_spec, self.disease_classes)[0]
                if not np.isfinite(cal_probs).all():
                    cal_probs = None
            except Exception:
                cal_probs = None

        records = []
        for idx, cls_name in enumerate(self.disease_classes):
            prob = float(probs[idx])
            thr = float(self.thresholds[cls_name])
            cal_p = float(cal_probs[idx]) if cal_probs is not None else None
            cal_t = self.calibrated_thresholds.get(cls_name) if cal_p is not None else None
            records.append({
                "disease": cls_name,
                "probability": prob,
                "threshold": thr,
                "predicted_positive": bool(prob >= thr),
                "score_type": "raw_uncalibrated_sigmoid",
                "calibrated_probability": cal_p,
                "calibrated_threshold": float(cal_t) if cal_t is not None else None,
                "calibrated_positive": bool(cal_p >= cal_t) if (cal_p is not None and cal_t is not None) else None,
            })

        records_sorted = sorted(records, key=lambda r: r["probability"], reverse=True)
        positive_labels = [r["disease"] for r in records_sorted if r["predicted_positive"]]
        top_record = records_sorted[0]

        return {
            "predictions": records_sorted,
            "positive_labels": positive_labels,
            "top_class": top_record["disease"],
            "top_probability": top_record["probability"],
            "model_metadata": self.get_model_metadata(),
        }

    def predict_image(self, image_path: str | Path) -> dict[str, Any]:
        """Preprocess a chest radiograph file and run 15-class DenseNet121 inference."""
        tensor, _ = self.preprocess_image(image_path)
        result = self.predict_tensor(tensor)
        result["image_path"] = str(Path(image_path))
        return result

    def predict_with_internals(self, image_path: str | Path) -> tuple[dict[str, Any], torch.Tensor, Image.Image]:
        """Run prediction while returning tensor and grayscale PIL image for downstream Grad-CAM."""
        tensor, gray_pil = self.preprocess_image(image_path)
        result = self.predict_tensor(tensor)
        result["image_path"] = str(Path(image_path))
        return result, tensor, gray_pil

    def get_model_metadata(self) -> dict[str, Any]:
        """Return safe model configuration and checkpoint metadata."""
        return {
            "architecture": "DenseNet121 (1-channel grayscale, 15 outputs)",
            "checkpoint": self.settings.checkpoint_path.name,
            "checkpoint_epoch": self.checkpoint_epoch,
            "checkpoint_validation_loss": self.checkpoint_validation_loss,
            "image_size": self.settings.image_size,
            "normalization": {
                "mean": list(self.settings.normalize_mean),
                "std": list(self.settings.normalize_std),
            },
            "num_classes": len(self.disease_classes),
            "disease_classes": list(self.disease_classes),
            "thresholds": dict(self.thresholds),
            "probability_scale": "raw_uncalibrated_sigmoid",
            "calibration": {
                "available": self.calibration_spec is not None,
                "selected_method": self.calibration_method,
                "calibrated_thresholds": dict(self.calibrated_thresholds) if self.calibrated_thresholds else None,
                "note": "Primary `probability` scores are raw uncalibrated sigmoids; validation-fitted calibrated probabilities are reported separately when present.",
            },
            "device": str(self.device),
        }
