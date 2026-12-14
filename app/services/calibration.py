"""Multi-label post-hoc probability calibration and reliability evaluation.

Fits parameters strictly on validation logits and validation binary targets
(never on test data) and separates raw predictions/thresholds from calibrated
outputs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

DEFAULT_MIN_TEMP = 0.05
DEFAULT_MAX_TEMP = 20.0
DEFAULT_ECE_BINS = 10
DEFAULT_MIN_POSITIVE_SUPPORT = 25


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise sigmoid."""
    clipped = np.clip(logits.astype(np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def binary_cross_entropy(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-7) -> float:
    """Compute mean binary log loss (NLL) for arrays of matching shape."""
    p = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
    y = targets.astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_ece_10bins(
    probs_1d: np.ndarray,
    targets_1d: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute equal-width Expected Calibration Error (ECE) on a 1D probability vector."""
    p = np.asarray(probs_1d, dtype=np.float64)
    y = np.asarray(targets_1d, dtype=np.float64)
    n = len(p)
    if n == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_summary: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(p[mask].mean())
            emp_freq = float(y[mask].mean())
            ece += (count / n) * abs(avg_conf - emp_freq)
        else:
            avg_conf = None
            emp_freq = None
        bins_summary.append(
            {
                "bin_index": i,
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "count": count,
                "mean_confidence": round(avg_conf, 6) if avg_conf is not None else None,
                "empirical_accuracy": round(emp_freq, 6) if emp_freq is not None else None,
            }
        )
    return float(ece), bins_summary


def compute_multilabel_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    class_names: list[str],
    thresholds: list[float] | np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Compute per-class and aggregate Brier, ECE, NLL, and thresholded F1."""
    if probs.shape != targets.shape:
        raise ValueError(f"Shape mismatch: probs={probs.shape} vs targets={targets.shape}")
    if probs.shape[1] != len(class_names):
        raise ValueError(f"Class count mismatch: probs cols={probs.shape[1]} vs {len(class_names)}")

    thresh_arr = np.asarray(thresholds, dtype=np.float64)
    per_class: list[dict[str, Any]] = []
    for idx, cls in enumerate(class_names):
        p = probs[:, idx].astype(np.float64)
        y = targets[:, idx].astype(np.float64)
        brier = float(np.mean((p - y) ** 2))
        ece, bins = compute_ece_10bins(p, y, n_bins=n_bins)
        nll = binary_cross_entropy(p, y)

        preds = (p >= thresh_arr[idx]).astype(np.int32)
        y_int = (y >= 0.5).astype(np.int32)
        tp = int(((preds == 1) & (y_int == 1)).sum())
        fp = int(((preds == 1) & (y_int == 0)).sum())
        fn = int(((preds == 0) & (y_int == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class.append(
            {
                "class_name": cls,
                "support_positive": int((y_int == 1).sum()),
                "prevalence": round(float(y.mean()), 6),
                "brier_score": round(brier, 6),
                "ece_10bins": round(ece, 6),
                "nll": round(nll, 6),
                "threshold": round(float(thresh_arr[idx]), 4),
                "f1": round(float(f1), 6),
                "precision": round(float(precision), 6),
                "recall": round(float(recall), 6),
                "reliability_bins": bins,
            }
        )

    macro_brier = float(np.mean([r["brier_score"] for r in per_class]))
    # For fixed N across classes, macro and micro Brier coincide mathematically as defined over all (sample, class) entries.
    micro_brier = float(np.mean((probs.astype(np.float64) - targets.astype(np.float64)) ** 2))
    mean_ece = float(np.mean([r["ece_10bins"] for r in per_class]))
    macro_nll = float(np.mean([r["nll"] for r in per_class]))
    macro_f1 = float(np.mean([r["f1"] for r in per_class]))

    return {
        "aggregate": {
            "num_samples": int(probs.shape[0]),
            "macro_brier_score": round(macro_brier, 6),
            "micro_brier_score": round(micro_brier, 6),
            "mean_ece_10bins": round(mean_ece, 6),
            "macro_nll": round(macro_nll, 6),
            "macro_f1": round(macro_f1, 6),
        },
        "per_class": per_class,
    }


def _assert_validation_split_only(
    val_patient_ids: set[str] | None,
    test_patient_ids: set[str] | None,
) -> None:
    if val_patient_ids is not None and test_patient_ids is not None:
        overlap = val_patient_ids & test_patient_ids
        if overlap:
            raise ValueError(
                f"Data leakage detected: {len(overlap)} patient IDs overlap between validation calibration split and test split."
            )


def fit_global_temperature(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    val_patient_ids: set[str] | None = None,
    test_patient_ids: set[str] | None = None,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
) -> dict[str, Any]:
    """Fit a single shared scalar temperature T strictly on validation logits/labels."""
    _assert_validation_split_only(val_patient_ids, test_patient_ids)
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.float64)

    def objective(log_t: np.ndarray) -> float:
        temp = float(np.exp(log_t[0]))
        temp = min(max(temp, min_temp), max_temp)
        probs = sigmoid_np(logits / temp)
        return binary_cross_entropy(probs, targets)

    bounds = [(math.log(min_temp), math.log(max_temp))]
    res = minimize(objective, x0=np.array([0.0]), method="L-BFGS-B", bounds=bounds)
    opt_temp = float(np.clip(np.exp(res.x[0]), min_temp, max_temp))
    return {
        "method": "global_temperature_scaling",
        "temperature": round(opt_temp, 6),
        "val_nll": round(float(res.fun), 6),
        "converged": bool(res.success),
    }


def fit_per_class_temperature(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    class_names: list[str],
    global_fallback_temp: float = 1.0,
    min_positive_support: int = DEFAULT_MIN_POSITIVE_SUPPORT,
    val_patient_ids: set[str] | None = None,
    test_patient_ids: set[str] | None = None,
    min_temp: float = DEFAULT_MIN_TEMP,
    max_temp: float = DEFAULT_MAX_TEMP,
) -> dict[str, Any]:
    """Fit independent per-class temperatures strictly on validation data with sparse safeguards."""
    _assert_validation_split_only(val_patient_ids, test_patient_ids)
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.float64)
    bounds = [(math.log(min_temp), math.log(max_temp))]

    temperatures: dict[str, float] = {}
    fit_details: dict[str, dict[str, Any]] = {}

    for idx, cls in enumerate(class_names):
        col_logits = logits[:, idx]
        col_targets = targets[:, idx]
        pos_count = int((col_targets >= 0.5).sum())

        if pos_count < min_positive_support or pos_count == len(col_targets):
            temperatures[cls] = round(float(global_fallback_temp), 6)
            fit_details[cls] = {
                "temperature": temperatures[cls],
                "support_positive": pos_count,
                "status": "fallback_to_global_insufficient_support",
            }
            continue

        def objective(log_t: np.ndarray, z: np.ndarray = col_logits, y: np.ndarray = col_targets) -> float:
            temp = float(np.clip(np.exp(log_t[0]), min_temp, max_temp))
            return binary_cross_entropy(sigmoid_np(z / temp), y)

        res = minimize(objective, x0=np.array([math.log(max(global_fallback_temp, min_temp))]), method="L-BFGS-B", bounds=bounds)
        opt_temp = float(np.clip(np.exp(res.x[0]), min_temp, max_temp))
        temperatures[cls] = round(opt_temp, 6)
        fit_details[cls] = {
            "temperature": temperatures[cls],
            "support_positive": pos_count,
            "val_nll": round(float(res.fun), 6),
            "status": "fitted" if res.success else "fitted_non_converged",
        }

    return {
        "method": "per_class_temperature_scaling",
        "min_positive_support_guard": min_positive_support,
        "temperatures": temperatures,
        "details": fit_details,
    }


def fit_per_class_platt_scaling(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    class_names: list[str],
    min_positive_support: int = DEFAULT_MIN_POSITIVE_SUPPORT,
    l2_reg: float = 1e-3,
    val_patient_ids: set[str] | None = None,
    test_patient_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Fit regularized per-class Platt scaling (a * logit + b) strictly on validation data."""
    _assert_validation_split_only(val_patient_ids, test_patient_ids)
    logits = np.asarray(val_logits, dtype=np.float64)
    targets = np.asarray(val_targets, dtype=np.float64)

    params: dict[str, dict[str, Any]] = {}
    for idx, cls in enumerate(class_names):
        z = logits[:, idx]
        y = targets[:, idx]
        pos_count = int((y >= 0.5).sum())
        if pos_count < min_positive_support or pos_count == len(y):
            params[cls] = {
                "scale": 1.0,
                "bias": 0.0,
                "support_positive": pos_count,
                "status": "fallback_identity_insufficient_support",
            }
            continue

        def objective(ab: np.ndarray, z_col: np.ndarray = z, y_col: np.ndarray = y) -> float:
            a, b = float(ab[0]), float(ab[1])
            p = sigmoid_np(a * z_col + b)
            reg = l2_reg * ((a - 1.0) ** 2 + b ** 2)
            return binary_cross_entropy(p, y_col) + reg

        res = minimize(
            objective,
            x0=np.array([1.0, 0.0]),
            method="L-BFGS-B",
            bounds=[(0.05, 10.0), (-8.0, 8.0)],
        )
        params[cls] = {
            "scale": round(float(res.x[0]), 6),
            "bias": round(float(res.x[1]), 6),
            "support_positive": pos_count,
            "val_nll": round(float(res.fun), 6),
            "status": "fitted" if res.success else "fitted_non_converged",
        }
    return {
        "method": "per_class_platt_scaling",
        "min_positive_support_guard": min_positive_support,
        "parameters": params,
    }


def apply_calibration(
    logits: np.ndarray,
    calibration_spec: dict[str, Any],
    class_names: list[str],
) -> np.ndarray:
    """Apply frozen calibration parameters to raw logits."""
    z = np.asarray(logits, dtype=np.float64)
    method = str(calibration_spec.get("method") or "uncalibrated_baseline")
    if method == "uncalibrated_baseline":
        return sigmoid_np(z)
    if method == "global_temperature_scaling":
        temp = float(calibration_spec["temperature"])
        return sigmoid_np(z / temp)
    if method == "per_class_temperature_scaling":
        temps = calibration_spec["temperatures"]
        t_vec = np.array([float(temps[cls]) for cls in class_names], dtype=np.float64)[None, :]
        return sigmoid_np(z / t_vec)
    if method == "per_class_platt_scaling":
        p_map = calibration_spec["parameters"]
        a_vec = np.array([float(p_map[cls]["scale"]) for cls in class_names], dtype=np.float64)[None, :]
        b_vec = np.array([float(p_map[cls]["bias"]) for cls in class_names], dtype=np.float64)[None, :]
        return sigmoid_np(a_vec * z + b_vec)
    raise ValueError(f"Unsupported calibration method: {method!r}")


def optimize_validation_thresholds(
    val_probs: np.ndarray,
    val_targets: np.ndarray,
    class_names: list[str],
    val_patient_ids: set[str] | None = None,
    test_patient_ids: set[str] | None = None,
) -> dict[str, float]:
    """Derive F1-maximizing thresholds strictly on validation probabilities/labels."""
    _assert_validation_split_only(val_patient_ids, test_patient_ids)
    grid = np.linspace(0.05, 0.90, 86)
    thresholds: dict[str, float] = {}
    for idx, cls in enumerate(class_names):
        p = val_probs[:, idx]
        y = (val_targets[:, idx] >= 0.5).astype(np.int32)
        best_t = 0.5
        best_f1 = -1.0
        for t in grid:
            preds = (p >= t).astype(np.int32)
            tp = int(((preds == 1) & (y == 1)).sum())
            fp = int(((preds == 1) & (y == 0)).sum())
            fn = int(((preds == 0) & (y == 1)).sum())
            denom = 2 * tp + fp + fn
            f1 = (2 * tp / denom) if denom > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        thresholds[cls] = round(best_t, 4)
    return thresholds


def load_calibration_parameters(path: Path) -> dict[str, Any]:
    """Load frozen calibration parameters JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Calibration parameters file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if "selected_method" not in data or "methods" not in data:
        raise ValueError("Invalid calibration parameters file schema.")
    return data
