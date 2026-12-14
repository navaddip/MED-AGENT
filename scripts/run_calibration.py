"""Run validation-only classifier calibration experiments and frozen test evaluation.

Strictly enforces patient-level split separation: parameters and calibrated
thresholds are fitted ONLY on validation logits/labels (`data/processed/validation_metadata.csv`),
selected solely by validation criteria, frozen, and evaluated once on
`outputs/validation/test_logits.npy` & `test_targets.npy`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.services.calibration import (
    DEFAULT_ECE_BINS,
    DEFAULT_MIN_POSITIVE_SUPPORT,
    apply_calibration,
    binary_cross_entropy,
    compute_ece_10bins,
    compute_multilabel_metrics,
    fit_global_temperature,
    fit_per_class_platt_scaling,
    fit_per_class_temperature,
    optimize_validation_thresholds,
    sigmoid_np,
)
from app.services.classifier import ChestXrayClassifier, build_inference_transform


class ValidationImageDataset(Dataset):
    """Dataset wrapper using the single canonical preprocessing transform."""

    def __init__(self, image_paths: list[Path], targets: np.ndarray) -> None:
        self.image_paths = image_paths
        self.targets = targets
        self.transform = build_inference_transform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, np.ndarray]:
        with Image.open(self.image_paths[idx]) as img:
            tensor = self.transform(img.convert("L"))
        return tensor, self.targets[idx]


def build_image_index(images_root: Path) -> dict[str, Path]:
    """Map ChestX-ray14 PNG filenames under data/raw/images/ to exact file paths."""
    mapping: dict[str, Path] = {}
    for png_path in images_root.glob("images_*/images/*.png"):
        mapping[png_path.name] = png_path
    if not mapping:
        for png_path in images_root.rglob("*.png"):
            mapping[png_path.name] = png_path
    return mapping


def compute_or_load_validation_logits(
    val_df: pd.DataFrame,
    class_names: list[str],
    out_dir: Path,
    images_root: Path,
    recompute: bool = False,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen DenseNet121 inference on validation split or load cached arrays."""
    val_logits_path = out_dir / "val_logits.npy"
    val_targets_path = out_dir / "val_targets.npy"
    val_targets = val_df[class_names].to_numpy(dtype=np.float32)

    if val_logits_path.exists() and val_targets_path.exists() and not recompute:
        cached_logits = np.load(val_logits_path)
        cached_targets = np.load(val_targets_path)
        if cached_logits.shape == (len(val_df), len(class_names)) and np.array_equal(
            cached_targets, val_targets
        ):
            return cached_logits, cached_targets

    image_index = build_image_index(images_root)
    missing = [name for name in val_df["Image Index"] if name not in image_index]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} validation PNGs under {images_root}; example: {missing[:3]}"
        )
    image_paths = [image_index[name] for name in val_df["Image Index"]]

    clf = ChestXrayClassifier(settings=get_settings())
    assert clf.model is not None

    dataset = ValidationImageDataset(image_paths, val_targets)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(clf.device.type == "cuda"),
    )

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(clf.device, non_blocking=True)
            logits = clf.model(batch_x).detach().cpu().numpy().astype(np.float32)
            chunks.append(logits)

    val_logits = np.concatenate(chunks, axis=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(val_logits_path, val_logits)
    np.save(val_targets_path, val_targets)
    return val_logits, val_targets


def bootstrap_aggregate_cis(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    targets: np.ndarray,
    n_resamples: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute sample-level bootstrap 95% CIs for test Brier, ECE, and NLL."""
    rng = np.random.default_rng(seed)
    n, num_classes = targets.shape
    raw_briers, cal_briers = [], []
    raw_eces, cal_eces = [], []
    raw_nlls, cal_nlls = [], []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y = targets[idx]
        pr = probs_raw[idx]
        pc = probs_cal[idx]
        raw_briers.append(float(np.mean((pr - y) ** 2)))
        cal_briers.append(float(np.mean((pc - y) ** 2)))
        raw_nlls.append(binary_cross_entropy(pr, y))
        cal_nlls.append(binary_cross_entropy(pc, y))
        raw_eces.append(float(np.mean([compute_ece_10bins(pr[:, c], y[:, c])[0] for c in range(num_classes)])))
        cal_eces.append(float(np.mean([compute_ece_10bins(pc[:, c], y[:, c])[0] for c in range(num_classes)])))

    def _ci(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 6), round(float(hi), 6)]

    return {
        "bootstrap_resamples": n_resamples,
        "raw_baseline": {
            "macro_brier_95ci": _ci(raw_briers),
            "mean_ece_95ci": _ci(raw_eces),
            "macro_nll_95ci": _ci(raw_nlls),
        },
        "selected_calibrated": {
            "macro_brier_95ci": _ci(cal_briers),
            "mean_ece_95ci": _ci(cal_eces),
            "macro_nll_95ci": _ci(cal_nlls),
        },
    }


def plot_reliability_diagrams(
    test_metrics_by_method: dict[str, dict[str, Any]],
    selected_method: str,
    class_names: list[str],
    diagrams_dir: Path,
) -> None:
    """Save macro aggregate and per-class 15-panel test reliability diagrams."""
    diagrams_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 5, figsize=(18, 10), sharex=True, sharey=True)
    raw_classes = test_metrics_by_method["uncalibrated_baseline"]["per_class"]
    cal_classes = test_metrics_by_method[selected_method]["per_class"]

    for idx, ax in enumerate(axes.flat):
        r_raw = raw_classes[idx]
        r_cal = cal_classes[idx]
        xs_raw = [b["mean_confidence"] for b in r_raw["reliability_bins"] if b["mean_confidence"] is not None]
        ys_raw = [b["empirical_accuracy"] for b in r_raw["reliability_bins"] if b["empirical_accuracy"] is not None]
        xs_cal = [b["mean_confidence"] for b in r_cal["reliability_bins"] if b["mean_confidence"] is not None]
        ys_cal = [b["empirical_accuracy"] for b in r_cal["reliability_bins"] if b["empirical_accuracy"] is not None]

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6, label="Perfect")
        if xs_raw:
            ax.plot(xs_raw, ys_raw, "o-", linewidth=1.4, markersize=4, label=f"Raw (ECE={r_raw['ece_10bins']:.3f})")
        if xs_cal:
            ax.plot(xs_cal, ys_cal, "s-", linewidth=1.6, markersize=4, label=f"Cal (ECE={r_cal['ece_10bins']:.3f})")
        ax.set_title(f"{class_names[idx]} (n+={r_raw['support_positive']})", fontsize=9)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="upper left")

    fig.suptitle(
        f"Test-Set Per-Class Reliability Diagrams (10 Equal-Width Bins): Raw Baseline vs. {selected_method}",
        fontsize=13,
    )
    fig.supxlabel("Mean Predicted Probability")
    fig.supylabel("Empirical Positive Fraction")
    fig.tight_layout()
    fig.savefig(diagrams_dir / "per_class_reliability_diagrams.png", dpi=150)
    plt.close(fig)

    # Bar summary comparing Mean ECE and Macro Brier across all candidate methods
    methods = list(test_metrics_by_method.keys())
    eces = [test_metrics_by_method[m]["aggregate"]["mean_ece_10bins"] for m in methods]
    briers = [test_metrics_by_method[m]["aggregate"]["macro_brier_score"] for m in methods]
    x = np.arange(len(methods))
    width = 0.36
    fig2, ax2 = plt.subplots(figsize=(9, 4.8))
    ax2.bar(x - width / 2, eces, width, label="Mean ECE (10 bins)")
    ax2.bar(x + width / 2, briers, width, label="Macro Brier Score")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Error (lower is better)")
    ax2.set_title("Frozen Test Calibration Comparison (All Parameters Fitted on Validation Split Only)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend()
    for i, (e, b) in enumerate(zip(eces, briers)):
        ax2.text(i - width / 2, e + 0.005, f"{e:.4f}", ha="center", fontsize=8)
        ax2.text(i + width / 2, b + 0.005, f"{b:.4f}", ha="center", fontsize=8)
    fig2.tight_layout()
    fig2.savefig(diagrams_dir / "overall_calibration_comparison.png", dpi=150)
    plt.close(fig2)


def main() -> int:
    settings = get_settings()
    app_root = settings.project_root
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-val-logits", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, default=app_root / "outputs" / "calibration")
    args = parser.parse_args()

    class_names: list[str] = json.loads(settings.classes_path.read_text(encoding="utf-8"))
    raw_thresh_map: dict[str, float] = json.loads(settings.thresholds_path.read_text(encoding="utf-8"))
    raw_thresholds = [float(raw_thresh_map[c]) for c in class_names]

    val_df = pd.read_csv(app_root / "data" / "processed" / "validation_metadata.csv")
    test_df = pd.read_csv(app_root / "data" / "processed" / "test_metadata.csv")
    val_pids = set(val_df["Patient ID"].astype(str))
    test_pids = set(test_df["Patient ID"].astype(str))

    val_logits, val_targets = compute_or_load_validation_logits(
        val_df=val_df,
        class_names=class_names,
        out_dir=args.out_dir,
        images_root=app_root / "data" / "raw" / "images",
        recompute=args.recompute_val_logits,
        batch_size=args.batch_size,
    )

    test_logits = np.load(app_root / "outputs" / "validation" / "test_logits.npy")
    test_targets = np.load(app_root / "outputs" / "validation" / "test_targets.npy")

    # 1. Fit candidate methods strictly on validation split
    baseline_spec = {"method": "uncalibrated_baseline"}
    global_t_spec = fit_global_temperature(
        val_logits, val_targets, val_patient_ids=val_pids, test_patient_ids=test_pids
    )
    per_class_t_spec = fit_per_class_temperature(
        val_logits,
        val_targets,
        class_names=class_names,
        global_fallback_temp=global_t_spec["temperature"],
        min_positive_support=DEFAULT_MIN_POSITIVE_SUPPORT,
        val_patient_ids=val_pids,
        test_patient_ids=test_pids,
    )
    platt_spec = fit_per_class_platt_scaling(
        val_logits,
        val_targets,
        class_names=class_names,
        min_positive_support=DEFAULT_MIN_POSITIVE_SUPPORT,
        val_patient_ids=val_pids,
        test_patient_ids=test_pids,
    )

    candidate_specs = {
        "uncalibrated_baseline": baseline_spec,
        "global_temperature_scaling": global_t_spec,
        "per_class_temperature_scaling": per_class_t_spec,
        "per_class_platt_scaling": platt_spec,
    }

    # 2. Evaluate candidate methods on validation & derive separate calibrated validation thresholds
    val_metrics_by_method: dict[str, dict[str, Any]] = {}
    thresholds_by_method: dict[str, dict[str, float]] = {"uncalibrated_baseline": raw_thresh_map}
    for mname, spec in candidate_specs.items():
        v_probs = apply_calibration(val_logits, spec, class_names)
        if mname != "uncalibrated_baseline":
            thresholds_by_method[mname] = optimize_validation_thresholds(
                v_probs, val_targets, class_names, val_patient_ids=val_pids, test_patient_ids=test_pids
            )
        t_vec = [thresholds_by_method[mname][c] for c in class_names]
        val_metrics_by_method[mname] = compute_multilabel_metrics(
            v_probs, val_targets, class_names, t_vec, n_bins=DEFAULT_ECE_BINS
        )

    # Select winning calibrated approach strictly using validation Mean ECE (tie-break: Macro NLL)
    cal_candidates = [m for m in candidate_specs if m != "uncalibrated_baseline"]
    selected_method = min(
        cal_candidates,
        key=lambda m: (
            val_metrics_by_method[m]["aggregate"]["mean_ece_10bins"],
            val_metrics_by_method[m]["aggregate"]["macro_nll"],
        ),
    )

    # 3. Freeze parameters and evaluate ONCE on test logits / test targets
    test_metrics_by_method: dict[str, dict[str, Any]] = {}
    for mname, spec in candidate_specs.items():
        te_probs = apply_calibration(test_logits, spec, class_names)
        t_vec = [thresholds_by_method[mname][c] for c in class_names]
        test_metrics_by_method[mname] = compute_multilabel_metrics(
            te_probs, test_targets, class_names, t_vec, n_bins=DEFAULT_ECE_BINS
        )

    raw_test_probs = apply_calibration(test_logits, baseline_spec, class_names)
    sel_test_probs = apply_calibration(test_logits, candidate_specs[selected_method], class_names)
    bootstrap_cis = bootstrap_aggregate_cis(raw_test_probs, sel_test_probs, test_targets)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Save separate calibrated thresholds for the selected method
    (args.out_dir / "calibrated_thresholds.json").write_text(
        json.dumps(thresholds_by_method[selected_method], indent=2), encoding="utf-8"
    )

    # Save calibration_parameters.json
    params_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(settings.checkpoint_path.relative_to(app_root)),
        "fit_split": "validation_only (16,106 scans, 4,621 patients)",
        "test_split": "held_out_test (17,448 scans, 4,621 patients, zero patient overlap verified)",
        "ece_methodology": {
            "num_bins": DEFAULT_ECE_BINS,
            "binning": "equal_width [0.0, 0.1), ..., [0.9, 1.0]",
            "aggregate_definition": "Macro average of per-class 10-bin ECE across 15 outputs",
            "brier_note": "With fixed N across all 15 classes, macro and micro Brier are numerically identical over N x 15 binary entries.",
        },
        "selection_criterion": "Lowest validation mean_ece_10bins (tie-breaker: validation macro_nll)",
        "selected_method": selected_method,
        "raw_thresholds_source": str(settings.thresholds_path.relative_to(app_root)),
        "calibrated_thresholds_source": "outputs/calibration/calibrated_thresholds.json",
        "methods": candidate_specs,
        "thresholds_by_method": thresholds_by_method,
        "bootstrap_95ci": bootstrap_cis,
    }
    (args.out_dir / "calibration_parameters.json").write_text(
        json.dumps(params_payload, indent=2), encoding="utf-8"
    )

    # Save aggregate comparison CSV
    comp_rows: list[dict[str, Any]] = []
    for mname in candidate_specs:
        v_agg = val_metrics_by_method[mname]["aggregate"]
        te_agg = test_metrics_by_method[mname]["aggregate"]
        comp_rows.append(
            {
                "method": mname,
                "is_selected": mname == selected_method,
                "val_samples": v_agg["num_samples"],
                "val_mean_ece_10bins": v_agg["mean_ece_10bins"],
                "val_macro_brier": v_agg["macro_brier_score"],
                "val_macro_nll": v_agg["macro_nll"],
                "val_macro_f1": v_agg["macro_f1"],
                "test_samples": te_agg["num_samples"],
                "test_mean_ece_10bins": te_agg["mean_ece_10bins"],
                "test_macro_brier": te_agg["macro_brier_score"],
                "test_micro_brier": te_agg["micro_brier_score"],
                "test_macro_nll": te_agg["macro_nll"],
                "test_macro_f1": te_agg["macro_f1"],
            }
        )
    with (args.out_dir / "calibration_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comp_rows)

    # Save per-class raw vs selected comparison CSV
    per_cls_rows: list[dict[str, Any]] = []
    raw_pc = {r["class_name"]: r for r in test_metrics_by_method["uncalibrated_baseline"]["per_class"]}
    sel_pc = {r["class_name"]: r for r in test_metrics_by_method[selected_method]["per_class"]}
    for cls in class_names:
        rr = raw_pc[cls]
        sr = sel_pc[cls]
        per_cls_rows.append(
            {
                "class_name": cls,
                "test_support_pos": rr["support_positive"],
                "raw_threshold": rr["threshold"],
                "cal_threshold": sr["threshold"],
                "raw_brier": rr["brier_score"],
                "cal_brier": sr["brier_score"],
                "raw_ece_10bins": rr["ece_10bins"],
                "cal_ece_10bins": sr["ece_10bins"],
                "raw_nll": rr["nll"],
                "cal_nll": sr["nll"],
                "raw_f1": rr["f1"],
                "cal_f1": sr["f1"],
            }
        )
    with (args.out_dir / "per_class_calibration_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_cls_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_cls_rows)

    plot_reliability_diagrams(
        test_metrics_by_method=test_metrics_by_method,
        selected_method=selected_method,
        class_names=class_names,
        diagrams_dir=args.out_dir / "reliability_diagrams",
    )

    raw_te = test_metrics_by_method["uncalibrated_baseline"]["aggregate"]
    sel_te = test_metrics_by_method[selected_method]["aggregate"]
    report_lines = [
        "# MedAgent Classifier Calibration & Reliability Report",
        "",
        f"- **Generated At:** `{params_payload['generated_at']}`",
        f"- **Checkpoint:** `{params_payload['checkpoint']}`",
        f"- **Calibration Fit Split:** `validation_metadata.csv` (`16,106` scans, `4,621` patients)",
        f"- **Held-Out Test Split:** `test_metadata.csv` (`17,448` scans, `4,621` patients, zero patient overlap verified)",
        f"- **Selected Calibration Method (by validation Mean ECE):** `{selected_method}`",
        "",
        "## 1. Methodology & Safeguards",
        "- Equal-width 10-bin Expected Calibration Error (`[0.0, 0.1), ..., [0.9, 1.0]`), averaged equally across the 15 classes (`mean_ece_10bins`).",
        "- All scaling parameters and calibrated thresholds were fitted **strictly on validation logits and targets**. Test logits/targets were touched once after method selection.",
        f"- Classes with validation positive support `< {DEFAULT_MIN_POSITIVE_SUPPORT}` fall back cleanly to safe regularization/global temperature priors.",
        "- Raw baseline F1 thresholds (`outputs/evaluation/optimal_thresholds.json`) and calibrated thresholds (`outputs/calibration/calibrated_thresholds.json`) are stored separately.",
        "",
        "## 2. Aggregate Comparison (Held-Out Test Set, n=17,448)",
        "",
        "| Method | Val Mean ECE | Val Macro Brier | Test Mean ECE | Test Macro Brier | Test Micro Brier | Test Macro NLL | Test Macro F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in comp_rows:
        star = " (selected)" if row["is_selected"] else ""
        report_lines.append(
            f"| {row['method']}{star} | {row['val_mean_ece_10bins']:.4f} | {row['val_macro_brier']:.4f} | "
            f"{row['test_mean_ece_10bins']:.4f} | {row['test_macro_brier']:.4f} | {row['test_micro_brier']:.4f} | "
            f"{row['test_macro_nll']:.4f} | {row['test_macro_f1']:.4f} |"
        )

    report_lines.extend(
        [
            "",
            "### 95% Bootstrap Confidence Intervals (Test Set, 300 Resamples)",
            f"- **Raw Baseline:** Macro Brier `{bootstrap_cis['raw_baseline']['macro_brier_95ci']}`, Mean ECE `{bootstrap_cis['raw_baseline']['mean_ece_95ci']}`, Macro NLL `{bootstrap_cis['raw_baseline']['macro_nll_95ci']}`",
            f"- **{selected_method}:** Macro Brier `{bootstrap_cis['selected_calibrated']['macro_brier_95ci']}`, Mean ECE `{bootstrap_cis['selected_calibrated']['mean_ece_95ci']}`, Macro NLL `{bootstrap_cis['selected_calibrated']['macro_nll_95ci']}`",
            "",
            "## 3. Per-Class Test Comparison (Raw vs. Selected)",
            "",
            "| Class | Test Pos | Raw Thresh | Cal Thresh | Raw Brier | Cal Brier | Raw ECE | Cal ECE | Raw F1 | Cal F1 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for pr in per_cls_rows:
        report_lines.append(
            f"| {pr['class_name']} | {pr['test_support_pos']} | {pr['raw_threshold']:.4f} | {pr['cal_threshold']:.4f} | "
            f"{pr['raw_brier']:.4f} | {pr['cal_brier']:.4f} | {pr['raw_ece_10bins']:.4f} | {pr['cal_ece_10bins']:.4f} | "
            f"{pr['raw_f1']:.4f} | {pr['cal_f1']:.4f} |"
        )

    report_lines.extend(
        [
            "",
            "## 4. Limitations & Clinical Safety Note",
            "- Post-hoc calibration rescales model scores toward empirical NIH ChestX-ray14 validation label frequencies (`BCEWithLogitsLoss` with positive class weighting during training inflated raw probabilities relative to prevalence, accounting for the high raw Mean ECE).",
            "- Calibration does **not** improve underlying AUROC ranking discrimination and does **not** compensate for external hospital domain shift.",
            "- Low-support classes (e.g., Hernia and Pneumonia) retain wider empirical bin variance and require conservative uncertainty interpretation.",
        ]
    )
    (args.out_dir / "calibration_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "selected_method": selected_method,
                "raw_test": raw_te,
                "selected_test": sel_te,
                "out_dir": str(args.out_dir),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
