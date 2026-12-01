"""Grad-CAM explainability service targeting DenseNet121 denseblock4."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.config import GRADCAM_DISCLAIMER
from app.services.classifier import ChestXrayClassifier, ModelLoadError


class InvalidTargetClassError(ValueError):
    """Raised when an invalid disease class name or index is passed to Grad-CAM."""


class GradCAMExplainer:
    """Computes class-specific Grad-CAM and Grad-CAM++ overlays with guaranteed hook cleanup."""

    SUPPORTED_METHODS = {"gradcam": "Grad-CAM", "gradcam++": "Grad-CAM++"}

    def __init__(self, classifier: ChestXrayClassifier) -> None:
        self.classifier = classifier
        self.target_layer_name = "model.features.denseblock4"

    @classmethod
    def normalize_method(cls, method: str | None) -> tuple[str, str]:
        raw = (method or "gradcam").strip().lower()
        if raw in ("grad-cam", "grad_cam", "gradcam"):
            return "gradcam", "Grad-CAM"
        if raw in ("grad-cam++", "grad_cam++", "gradcam++", "gradcampp"):
            return "gradcam++", "Grad-CAM++"
        raise ValueError(
            f"Unsupported explainability method {method!r}. Expected 'gradcam' or 'gradcam++'."
        )

    def resolve_class_index(self, target_class: str | int) -> tuple[int, str]:
        """Validate and resolve a class name or index against the classifier's disease list."""
        classes = self.classifier.disease_classes
        if isinstance(target_class, bool):
            raise InvalidTargetClassError(f"Invalid target_class type: {type(target_class).__name__}")
        if isinstance(target_class, int):
            if 0 <= target_class < len(classes):
                return target_class, classes[target_class]
            raise InvalidTargetClassError(f"Target class index out of range [0, {len(classes) - 1}]: {target_class}")
        if isinstance(target_class, str):
            cleaned = target_class.strip()
            if cleaned in classes:
                return classes.index(cleaned), cleaned
            lower_map = {c.lower(): c for c in classes}
            if cleaned.lower() in lower_map:
                matched = lower_map[cleaned.lower()]
                return classes.index(matched), matched
            raise InvalidTargetClassError(
                f"Unknown disease class {target_class!r}. Valid classes: {classes}"
            )
        raise InvalidTargetClassError(f"Unsupported target_class type: {type(target_class).__name__}")

    def compute_heatmap_from_tensor(
        self,
        image_tensor: torch.Tensor,
        target_class: str | int,
        method: str = "gradcam",
    ) -> tuple[np.ndarray, float, str, int]:
        """Compute normalized [0, 1] Grad-CAM or Grad-CAM++ heatmap and ALWAYS remove hooks."""
        model = self.classifier.model
        if model is None:
            raise ModelLoadError("Classifier model is not loaded.")

        method_key, _display_name = self.normalize_method(method)
        class_idx, class_name = self.resolve_class_index(target_class)
        target_layer = model.features.denseblock4
        activations: dict[str, torch.Tensor] = {}
        gradients: dict[str, torch.Tensor] = {}

        def forward_hook(_module: Any, _inputs: Any, output: torch.Tensor) -> None:
            activations["value"] = output

        def backward_hook(_module: Any, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
            gradients["value"] = grad_out[0]

        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            model.eval()
            model.zero_grad(set_to_none=True)
            inp = image_tensor.detach().to(self.classifier.device).clone().requires_grad_(True)
            logits = model(inp)
            score = logits[0, class_idx]
            prob = float(torch.sigmoid(score).detach().cpu())
            score.backward()

            if "value" not in activations or "value" not in gradients:
                raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

            act = activations["value"].detach()
            grad = gradients["value"].detach()
            if method_key == "gradcam++":
                grad_sq = grad.pow(2)
                grad_cube = grad.pow(3)
                global_sum = act.sum(dim=(2, 3), keepdim=True)
                denom = 2.0 * grad_sq + global_sum * grad_cube
                denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
                alpha = grad_sq / denom
                positive_grads = F.relu(grad)
                weights = (alpha * positive_grads).sum(dim=(2, 3), keepdim=True)
            else:
                weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * act).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=image_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam[0, 0].cpu().numpy().astype(np.float32)

            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max > cam_min:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            if not np.isfinite(cam_np).all():
                raise RuntimeError("Grad-CAM produced non-finite heatmap values.")

            return cam_np, prob, class_name, class_idx
        finally:
            fwd_handle.remove()
            bwd_handle.remove()

    def render_overlay_png_bytes(
        self,
        gray_pil: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.42,
    ) -> bytes:
        """Blend a normalized [0, 1] heatmap over the resized grayscale radiograph into PNG bytes."""
        h, w = heatmap.shape
        base_rgb = gray_pil.resize((w, h)).convert("RGB")
        base_arr = np.asarray(base_rgb, dtype=np.float32)

        cmap = matplotlib.colormaps["jet"]
        heat_rgb = (cmap(np.clip(heatmap, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)
        blended = ((1.0 - alpha) * base_arr + alpha * heat_rgb).clip(0, 255).astype(np.uint8)
        overlay_img = Image.fromarray(blended, mode="RGB")

        buf = io.BytesIO()
        overlay_img.save(buf, format="PNG")
        return buf.getvalue()

    def generate_gradcam(
        self,
        image_path: str | Path,
        target_class: str | int | None = None,
        save_overlay_path: str | Path | None = None,
        method: str = "gradcam",
    ) -> dict[str, Any]:
        """Generate a validated Grad-CAM or Grad-CAM++ heatmap and PNG overlay from an image file."""
        image_tensor, gray_pil = self.classifier.preprocess_image(image_path)
        return self.generate_gradcam_from_inputs(
            image_tensor=image_tensor,
            gray_pil=gray_pil,
            target_class=target_class,
            save_overlay_path=save_overlay_path,
            method=method,
        )

    def generate_gradcam_from_inputs(
        self,
        image_tensor: torch.Tensor,
        gray_pil: Image.Image,
        target_class: str | int | None = None,
        save_overlay_path: str | Path | None = None,
        method: str = "gradcam",
    ) -> dict[str, Any]:
        """Generate Grad-CAM or Grad-CAM++ from an already preprocessed tensor and grayscale PIL image."""
        method_key, display_name = self.normalize_method(method)
        if target_class is None:
            pred = self.classifier.predict_tensor(image_tensor)
            target_class = pred["top_class"]

        heatmap, prob, class_name, class_idx = self.compute_heatmap_from_tensor(
            image_tensor=image_tensor,
            target_class=target_class,
            method=method_key,
        )
        png_bytes = self.render_overlay_png_bytes(gray_pil=gray_pil, heatmap=heatmap)

        saved_path_str: str | None = None
        if save_overlay_path is not None:
            out_path = Path(save_overlay_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(png_bytes)
            saved_path_str = str(out_path)

        return {
            "method": display_name,
            "target_layer": self.target_layer_name,
            "target_class": class_name,
            "class_index": class_idx,
            "probability": prob,
            "threshold": float(self.classifier.thresholds[class_name]),
            "heatmap": heatmap,
            "heatmap_shape": list(heatmap.shape),
            "heatmap_stats": {
                "min": float(heatmap.min()),
                "max": float(heatmap.max()),
                "mean": float(heatmap.mean()),
                "std": float(heatmap.std()),
            },
            "overlay_png_bytes": png_bytes,
            "overlay_base64": base64.b64encode(png_bytes).decode("ascii"),
            "saved_overlay_path": saved_path_str,
            "hooks_cleaned": True,
            "attribution_note": GRADCAM_DISCLAIMER,
        }
