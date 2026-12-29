"""Controlled DenseNet121 training, validation-AUROC model selection, and test evaluation."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import DenseNet121_Weights, densenet121

from app.services.calibration import (
    DEFAULT_ECE_BINS,
    DEFAULT_MIN_POSITIVE_SUPPORT,
    apply_calibration,
    compute_multilabel_metrics,
    fit_per_class_platt_scaling,
    optimize_validation_thresholds,
    sigmoid_np,
)
from app.services.classifier import build_densenet121, build_inference_transform


def resolve_project_dir(start: Path | None = None) -> Path:
    """Resolve repository root cleanly whether run from root, notebooks/, or a clean clone."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, cur.parent, Path(__file__).resolve().parents[1]):
        if (candidate / "app").is_dir() and (
            (candidate / "data" / "processed").is_dir() or (candidate / "knowledge_base").is_dir()
        ):
            return candidate
    raise FileNotFoundError(f"Could not locate MedAgent repository root from {cur}")


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for controlled runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_train_transform(
    image_size: int = 224,
    mean: tuple[float, ...] = (0.5,),
    std: tuple[float, ...] = (0.5,),
) -> transforms.Compose:
    """Return Notebook 03 training augmentation transform + shared grayscale normalization."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(7),
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_densenet121_for_training(num_classes: int = 15, pretrained: bool = True) -> nn.Module:
    """Construct grayscale-adapted DenseNet121, optionally initialized from ImageNet weights."""
    if not pretrained:
        return build_densenet121(num_classes=num_classes)
    model = densenet121(weights=DenseNet121_Weights.DEFAULT)
    old_conv = model.features.conv0
    new_conv = nn.Conv2d(
        in_channels=1,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        new_conv.weight[:] = old_conv.weight.mean(dim=1, keepdim=True)
    model.features.conv0 = new_conv
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def build_image_lookup(images_root: Path) -> dict[str, Path]:
    """Map ChestX-ray14 PNG filenames under data/raw/images/ to full paths."""
    lookup: dict[str, Path] = {}
    for folder in sorted(images_root.glob("images_*")):
        img_sub = folder / "images"
        if img_sub.is_dir():
            for p in img_sub.glob("*.png"):
                lookup[p.name] = p
    if not lookup and images_root.is_dir():
        for p in images_root.rglob("*.png"):
            lookup[p.name] = p
    return lookup


class ChestXrayDataset(Dataset):
    """Multi-label chest radiograph dataset matching Notebook 03 channel and label contracts."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_lookup: dict[str, Path],
        label_columns: list[str],
        transform: Any = None,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.image_lookup = image_lookup
        self.label_columns = label_columns
        self.transform = transform
        self.image_names = self.df["Image Index"].tolist()
        self.labels = self.df[label_columns].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_lookup[self.image_names[idx]]
        with Image.open(img_path) as im:
            gray = im.convert("L")
            tensor = self.transform(gray) if self.transform is not None else build_inference_transform()(gray)
        return tensor, torch.from_numpy(self.labels[idx])


class EarlyStopping:
    """Validation early stopping supporting both maximize (val_auc) and minimize (val_loss)."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "max") -> None:
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got {mode!r}")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best_score: float | None = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, metric_value: float) -> bool:
        score = float(metric_value)
        if self.best_score is None:
            self.best_score = score
            return False
        improved = (
            score > (self.best_score + self.min_delta)
            if self.mode == "max"
            else score < (self.best_score - self.min_delta)
        )
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def verify_patient_splits_disjoint(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int]:
    """Ensure strictly zero patient leakage across train, validation, and test splits."""
    train_p = set(train_df["Patient ID"].astype(str))
    val_p = set(val_df["Patient ID"].astype(str))
    test_p = set(test_df["Patient ID"].astype(str))
    if train_p & val_p or train_p & test_p or val_p & test_p:
        raise ValueError("Patient leakage detected across train/validation/test metadata CSVs!")
    return {
        "train_rows": len(train_df),
        "train_patients": len(train_p),
        "val_rows": len(val_df),
        "val_patients": len(val_p),
        "test_rows": len(test_df),
        "test_patients": len(test_p),
    }


def compute_classification_metrics_from_logits(
    targets: np.ndarray,
    logits: np.ndarray,
    class_names: list[str],
    thresholds: list[float] | np.ndarray | float = 0.5,
) -> dict[str, Any]:
    """Compute macro/micro AUROC, macro/micro F1, and per-class statistics from raw logits."""
    y = np.asarray(targets, dtype=np.float64)
    probs = sigmoid_np(np.asarray(logits, dtype=np.float64))
    if isinstance(thresholds, (int, float)):
        thresh_arr = np.full(len(class_names), float(thresholds), dtype=np.float64)
    else:
        thresh_arr = np.asarray(thresholds, dtype=np.float64)
    preds = (probs >= thresh_arr[None, :]).astype(np.int32)
    y_int = (y >= 0.5).astype(np.int32)

    per_class: list[dict[str, Any]] = []
    valid_aurocs: list[float] = []
    for idx, cls in enumerate(class_names):
        y_col = y_int[:, idx]
        p_col = probs[:, idx]
        sup = int(y_col.sum())
        if len(np.unique(y_col)) >= 2:
            cls_auc = float(roc_auc_score(y_col, p_col))
            valid_aurocs.append(cls_auc)
        else:
            cls_auc = None

        cls_prec = float(precision_score(y_col, preds[:, idx], zero_division=0))
        cls_rec = float(recall_score(y_col, preds[:, idx], zero_division=0))
        cls_f1 = float(f1_score(y_col, preds[:, idx], zero_division=0))
        per_class.append(
            {
                "disease": cls,
                "support_positive": sup,
                "threshold": round(float(thresh_arr[idx]), 4),
                "auroc": round(cls_auc, 6) if cls_auc is not None else None,
                "precision": round(cls_prec, 6),
                "recall": round(cls_rec, 6),
                "f1": round(cls_f1, 6),
            }
        )

    macro_auroc = float(np.mean(valid_aurocs)) if valid_aurocs else 0.0
    try:
        micro_auroc = float(roc_auc_score(y_int, probs, average="micro"))
    except ValueError:
        micro_auroc = 0.0

    macro_prec = float(precision_score(y_int, preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_int, preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_int, preds, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_int, preds, average="micro", zero_division=0))

    return {
        "macro_auroc": round(macro_auroc, 6),
        "micro_auroc": round(micro_auroc, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1": round(macro_f1, 6),
        "micro_f1": round(micro_f1, 6),
        "per_class": per_class,
        # Aliases compatible with Notebook 03 compute_metrics()
        "AUROC": round(macro_auroc, 6),
        "Precision": round(macro_prec, 6),
        "Recall": round(macro_rec, 6),
        "F1": round(macro_f1, 6),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    grad_accum_steps: int = 1,
    max_batches: int | None = None,
) -> float:
    """Run one training epoch with mixed precision and gradient accumulation support."""
    model.train()
    use_amp = device.type == "cuda"
    running_loss = 0.0
    step_count = 0
    optimizer.zero_grad(set_to_none=True)

    for b_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            raw_loss = criterion(logits, labels)
            loss = raw_loss / max(1, grad_accum_steps)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        running_loss += float(raw_loss.item())
        step_count += 1

        if (b_idx + 1) % max(1, grad_accum_steps) == 0:
            if scaler is not None and use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    if step_count % max(1, grad_accum_steps) != 0:
        if scaler is not None and use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return running_loss / max(1, step_count)


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    max_batches: int | None = None,
) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray]:
    """Run validation forward pass, returning mean loss, classification metrics, logits, and targets."""
    model.eval()
    use_amp = device.type == "cuda"
    running_loss = 0.0
    step_count = 0
    logit_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []

    for b_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        running_loss += float(loss.item())
        step_count += 1
        logit_chunks.append(logits.detach().cpu().numpy().astype(np.float32))
        target_chunks.append(labels.detach().cpu().numpy().astype(np.float32))

    all_logits = np.concatenate(logit_chunks, axis=0) if logit_chunks else np.zeros((0, len(class_names)), dtype=np.float32)
    all_targets = np.concatenate(target_chunks, axis=0) if target_chunks else np.zeros((0, len(class_names)), dtype=np.float32)
    mean_loss = running_loss / max(1, step_count)
    metrics = compute_classification_metrics_from_logits(all_targets, all_logits, class_names)
    return mean_loss, metrics, all_logits, all_targets


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    val_loss: float,
    filepath: Path,
    val_macro_auroc: float | None = None,
    val_micro_auroc: float | None = None,
    seed: int = 42,
    learning_rate: float | None = None,
    selection_metric: str = "val_macro_auroc",
    extra_config: dict[str, Any] | None = None,
) -> Path:
    """Persist a DenseNet121 training checkpoint alongside full selection metadata."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "selection_metric": selection_metric,
        "validation_loss": float(val_loss),
        "val_macro_auroc": float(val_macro_auroc) if val_macro_auroc is not None else None,
        "val_micro_auroc": float(val_micro_auroc) if val_micro_auroc is not None else None,
        "learning_rate": float(learning_rate) if learning_rate is not None else None,
        "seed": int(seed),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "config": extra_config or {},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
    }
    torch.save(payload, filepath)
    return filepath


def load_model_state_flexible(model: nn.Module, ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    """Load either wrapped checkpoint dict ('model_state_dict') or bare state_dict cleanly."""
    raw = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        model.load_state_dict(raw["model_state_dict"])
        meta = {k: v for k, v in raw.items() if k not in {"model_state_dict", "optimizer_state_dict", "scheduler_state_dict"}}
    else:
        model.load_state_dict(raw)
        meta = {"epoch": None, "validation_loss": None, "state_dict_only": True}
    return meta


@torch.no_grad()
def predict_logits_for_dataframe(
    checkpoint_path: Path,
    df: pd.DataFrame,
    image_lookup: dict[str, Path],
    class_names: list[str],
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float]:
    """Infer raw logits over an image dataframe using exact inference preprocessing."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_densenet121(num_classes=len(class_names)).to(dev)
    meta = load_model_state_flexible(model, checkpoint_path, dev)
    model.eval()

    ds = ChestXrayDataset(df, image_lookup, class_names, transform=build_inference_transform())
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    use_amp = dev.type == "cuda"
    logits_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    for images, targets in loader:
        images = images.to(dev, non_blocking=True)
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            out = model(images)
        logits_all.append(out.detach().cpu().numpy().astype(np.float32))
        targets_all.append(targets.numpy().astype(np.float32))
    elapsed = time.perf_counter() - t0
    return (
        np.concatenate(logits_all, axis=0),
        np.concatenate(targets_all, axis=0),
        meta,
        round(elapsed, 2),
    )


def evaluate_frozen_candidate_once(
    label: str,
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    test_logits: np.ndarray,
    test_targets: np.ndarray,
    class_names: list[str],
    val_patient_ids: set[str],
    test_patient_ids: set[str],
) -> dict[str, Any]:
    """Select thresholds + fit Platt calibration strictly on val_logits, then evaluate once on test_logits."""
    val_probs_raw = sigmoid_np(val_logits)
    test_probs_raw = sigmoid_np(test_logits)

    raw_val_opt = optimize_validation_thresholds(
        val_probs_raw,
        val_targets,
        class_names,
        val_patient_ids=val_patient_ids,
        test_patient_ids=test_patient_ids,
    )
    raw_thresholds = [float(raw_val_opt[c]) for c in class_names]

    platt_fit = fit_per_class_platt_scaling(
        val_logits=val_logits,
        val_targets=val_targets,
        class_names=class_names,
        min_positive_support=DEFAULT_MIN_POSITIVE_SUPPORT,
        val_patient_ids=val_patient_ids,
        test_patient_ids=test_patient_ids,
    )
    val_probs_cal = apply_calibration(val_logits, platt_fit, class_names)
    test_probs_cal = apply_calibration(test_logits, platt_fit, class_names)

    cal_val_opt = optimize_validation_thresholds(
        val_probs_cal,
        val_targets,
        class_names,
        val_patient_ids=val_patient_ids,
        test_patient_ids=test_patient_ids,
    )
    cal_thresholds = [float(cal_val_opt[c]) for c in class_names]

    val_cls_metrics = compute_classification_metrics_from_logits(val_targets, val_logits, class_names, thresholds=raw_thresholds)
    test_cls_raw = compute_classification_metrics_from_logits(test_targets, test_logits, class_names, thresholds=raw_thresholds)
    test_cls_cal = compute_classification_metrics_from_logits(test_targets, test_logits, class_names, thresholds=cal_thresholds)
    # Note calibrated monotonic per-class scaling preserves rank order (AUROC unchanged), alters threshold F1 & calibration metrics!
    cal_test_summary = compute_multilabel_metrics(test_probs_cal, test_targets, class_names, cal_thresholds, n_bins=DEFAULT_ECE_BINS)
    raw_test_summary = compute_multilabel_metrics(test_probs_raw, test_targets, class_names, raw_thresholds, n_bins=DEFAULT_ECE_BINS)

    # Recompute exact calibrated F1 with calibrated probabilities
    preds_cal = (test_probs_cal >= np.asarray(cal_thresholds)[None, :]).astype(np.int32)
    y_int = (test_targets >= 0.5).astype(np.int32)
    cal_macro_f1 = round(float(f1_score(y_int, preds_cal, average="macro", zero_division=0)), 6)
    cal_micro_f1 = round(float(f1_score(y_int, preds_cal, average="micro", zero_division=0)), 6)

    per_class_combined: list[dict[str, Any]] = []
    for idx, cls in enumerate(class_names):
        r_cls = test_cls_raw["per_class"][idx]
        c_brier = cal_test_summary["per_class"][idx]
        r_brier = raw_test_summary["per_class"][idx]
        c_f1 = float(f1_score(y_int[:, idx], preds_cal[:, idx], zero_division=0))
        per_class_combined.append(
            {
                "disease": cls,
                "support_positive": r_cls["support_positive"],
                "raw_threshold": raw_thresholds[idx],
                "cal_threshold": cal_thresholds[idx],
                "auroc": r_cls["auroc"],
                "raw_f1": r_cls["f1"],
                "cal_f1": round(c_f1, 6),
                "raw_brier": r_brier["brier_score"],
                "cal_brier": c_brier["brier_score"],
                "raw_ece_10bins": r_brier["ece_10bins"],
                "cal_ece_10bins": c_brier["ece_10bins"],
            }
        )

    return {
        "model_label": label,
        "validation": {
            "macro_auroc": val_cls_metrics["macro_auroc"],
            "micro_auroc": val_cls_metrics["micro_auroc"],
            "macro_f1_raw": val_cls_metrics["macro_f1"],
        },
        "test": {
            "macro_auroc": test_cls_raw["macro_auroc"],
            "micro_auroc": test_cls_raw["micro_auroc"],
            "raw_macro_f1": test_cls_raw["macro_f1"],
            "raw_micro_f1": test_cls_raw["micro_f1"],
            "cal_macro_f1": cal_macro_f1,
            "cal_micro_f1": cal_micro_f1,
            "raw_macro_brier": raw_test_summary["aggregate"]["macro_brier_score"],
            "cal_macro_brier": cal_test_summary["aggregate"]["macro_brier_score"],
            "raw_micro_brier": raw_test_summary["aggregate"]["micro_brier_score"],
            "cal_micro_brier": cal_test_summary["aggregate"]["micro_brier_score"],
            "raw_mean_ece": raw_test_summary["aggregate"]["mean_ece_10bins"],
            "cal_mean_ece": cal_test_summary["aggregate"]["mean_ece_10bins"],
            "raw_macro_nll": raw_test_summary["aggregate"]["macro_nll"],
            "cal_macro_nll": cal_test_summary["aggregate"]["macro_nll"],
        },
        "raw_thresholds": raw_val_opt,
        "calibrated_thresholds": cal_val_opt,
        "per_class": per_class_combined,
    }


def run_controlled_training_experiment(
    project_dir: Path,
    learning_rate: float,
    epochs: int = 10,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    weight_decay: float = 1e-5,
    seed: int = 42,
    weighting_mode: str = "double",
    patience: int = 5,
    num_workers: int = 4,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
    out_dir: Path | None = None,
    pretrained: bool = True,
) -> dict[str, Any]:
    """Run one seeded training experiment selecting checkpoints exclusively by val Macro AUROC."""
    set_reproducible_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processed = project_dir / "data" / "processed"
    raw_images = project_dir / "data" / "raw" / "images"
    class_names = json.loads((processed / "disease_classes.json").read_text(encoding="utf-8"))

    train_df = pd.read_csv(processed / "train_metadata.csv")
    val_df = pd.read_csv(processed / "validation_metadata.csv")
    test_df = pd.read_csv(processed / "test_metadata.csv")
    split_audit = verify_patient_splits_disjoint(train_df, val_df, test_df)

    image_lookup = build_image_lookup(raw_images)
    train_ds = ChestXrayDataset(train_df, image_lookup, class_names, transform=build_train_transform())
    val_ds = ChestXrayDataset(val_df, image_lookup, class_names, transform=build_inference_transform())

    sampler = None
    shuffle_train = True
    if weighting_mode == "double":
        sw = train_df[class_names].sum(axis=1).replace(0, 1)
        sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sw.values), num_samples=len(sw), replacement=True)
        shuffle_train = False

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    model = build_densenet121_for_training(num_classes=len(class_names), pretrained=pretrained).to(device)
    if weighting_mode in {"double", "loss_only"}:
        pos_counts = train_df[class_names].sum()
        neg_counts = len(train_df) - pos_counts
        pos_weights = torch.tensor((neg_counts / pos_counts).values, dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    elif weighting_mode == "unweighted":
        criterion = nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unsupported weighting_mode={weighting_mode!r}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    early_stopping = EarlyStopping(patience=patience, mode="max")

    exp_root = out_dir or (project_dir / "outputs" / "training_experiments" / f"lr_{learning_rate:.0e}_{weighting_mode}")
    exp_root.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = exp_root / "best_val_auc_model.pth"

    cfg_record = {
        "architecture": "DenseNet121",
        "image_size": 224,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "epochs_planned": epochs,
        "seed": seed,
        "weighting_mode": weighting_mode,
        "primary_selection_metric": "val_macro_auroc",
        "secondary_diagnostic": "val_loss",
        "max_train_batches": max_train_batches,
        "max_val_batches": max_val_batches,
        "is_smoke_run": bool(max_train_batches is not None or max_val_batches is not None),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "split_audit": split_audit,
        "classes": class_names,
    }
    (exp_root / "experiment_config.json").write_text(json.dumps(cfg_record, indent=2), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history_rows: list[dict[str, Any]] = []
    best_val_auc = -1.0
    selected_epoch = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        tr_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            grad_accum_steps=grad_accum_steps,
            max_batches=max_train_batches,
        )
        val_loss, metrics, _v_logits, _v_targets = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            class_names=class_names,
            max_batches=max_val_batches,
        )
        scheduler.step(metrics["macro_auroc"])
        ep_sec = time.perf_counter() - ep_t0
        current_lr = optimizer.param_groups[0]["lr"]

        history_rows.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_auroc": metrics["macro_auroc"],
                "val_micro_auroc": metrics["micro_auroc"],
                "val_macro_f1": metrics["macro_f1"],
                "val_micro_f1": metrics["micro_f1"],
                "epoch_seconds": round(ep_sec, 2),
            }
        )

        if metrics["macro_auroc"] > best_val_auc:
            best_val_auc = metrics["macro_auroc"]
            selected_epoch = epoch
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                val_loss=val_loss,
                filepath=best_ckpt_path,
                val_macro_auroc=metrics["macro_auroc"],
                val_micro_auroc=metrics["micro_auroc"],
                seed=seed,
                learning_rate=learning_rate,
                selection_metric="val_macro_auroc",
                extra_config=cfg_record,
            )

        if early_stopping(metrics["macro_auroc"]):
            break

    total_sec = time.perf_counter() - started
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if device.type == "cuda"
        else 0.0
    )

    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(exp_root / "training_history.csv", index=False)

    summary = {
        **cfg_record,
        "selected_epoch": selected_epoch,
        "best_val_macro_auroc": best_val_auc,
        "selected_val_loss": next((r["val_loss"] for r in history_rows if r["epoch"] == selected_epoch), None),
        "epochs_completed": len(history_rows),
        "total_training_seconds": round(total_sec, 2),
        "peak_gpu_memory_mb": peak_mem_mb,
        "checkpoint_path": str(best_ckpt_path),
        "history": history_rows,
    }
    (exp_root / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
