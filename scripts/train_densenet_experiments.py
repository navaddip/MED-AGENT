"""CLI runner for Phase 4 controlled DenseNet121 experiments and checkpoint comparison."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.densenet_trainer import (
    build_image_lookup,
    evaluate_frozen_candidate_once,
    predict_logits_for_dataframe,
    run_controlled_training_experiment,
    verify_patient_splits_disjoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-existing",
        action="store_true",
        help="Evaluate baseline models/checkpoints/best_model.pth (Epoch 1) vs models/final_densenet121.pth (Epoch 6) on full val & test splits.",
    )
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="Run controlled DenseNet121 LR experiments saving exclusively to outputs/training_experiments/.",
    )
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-4, 5e-5, 1e-5])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--weighting-mode",
        choices=("double", "loss_only", "unweighted"),
        default="double",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "training_experiments",
    )
    return parser.parse_args()


def compare_existing_checkpoints(out_dir: Path, num_workers: int = 4) -> dict[str, Any]:
    """Compare existing Epoch 1 baseline vs Epoch 6 unselected checkpoint on validation and untouched test set."""
    out_dir.mkdir(parents=True, exist_ok=True)
    processed = PROJECT_ROOT / "data" / "processed"
    images_root = PROJECT_ROOT / "data" / "raw" / "images"
    class_names = json.loads((processed / "disease_classes.json").read_text(encoding="utf-8"))

    train_df = pd.read_csv(processed / "train_metadata.csv")
    val_df = pd.read_csv(processed / "validation_metadata.csv")
    test_df = pd.read_csv(processed / "test_metadata.csv")
    split_audit = verify_patient_splits_disjoint(train_df, val_df, test_df)

    val_pids = set(val_df["Patient ID"].astype(str))
    test_pids = set(test_df["Patient ID"].astype(str))
    val_targets_ref = val_df[class_names].to_numpy(dtype=np.float32)
    test_targets_ref = test_df[class_names].to_numpy(dtype=np.float32)

    base_val_logits_p = PROJECT_ROOT / "outputs" / "calibration" / "val_logits.npy"
    base_val_targets_p = PROJECT_ROOT / "outputs" / "calibration" / "val_targets.npy"
    base_test_logits_p = PROJECT_ROOT / "outputs" / "validation" / "test_logits.npy"
    base_test_targets_p = PROJECT_ROOT / "outputs" / "validation" / "test_targets.npy"

    image_lookup: dict[str, Path] | None = None
    if (
        base_val_logits_p.is_file()
        and base_val_targets_p.is_file()
        and base_test_logits_p.is_file()
        and base_test_targets_p.is_file()
        and np.array_equal(np.load(base_val_targets_p), val_targets_ref)
        and np.array_equal(np.load(base_test_targets_p), test_targets_ref)
    ):
        base_val_logits = np.load(base_val_logits_p)
        base_val_targets = np.load(base_val_targets_p)
        base_test_logits = np.load(base_test_logits_p)
        base_test_targets = np.load(base_test_targets_p)
        base_source = "cached_nb09_and_calibration_logits"
    else:
        image_lookup = build_image_lookup(images_root)
        base_ckpt = PROJECT_ROOT / "models" / "checkpoints" / "best_model.pth"
        base_val_logits, base_val_targets, _, _ = predict_logits_for_dataframe(
            base_ckpt, val_df, image_lookup, class_names, num_workers=num_workers
        )
        base_test_logits, base_test_targets, _, _ = predict_logits_for_dataframe(
            base_ckpt, test_df, image_lookup, class_names, num_workers=num_workers
        )
        base_source = "fresh_inference"

    base_eval = evaluate_frozen_candidate_once(
        label="baseline_best_model_epoch1 (val_loss selector)",
        val_logits=base_val_logits,
        val_targets=base_val_targets,
        test_logits=base_test_logits,
        test_targets=base_test_targets,
        class_names=class_names,
        val_patient_ids=val_pids,
        test_patient_ids=test_pids,
    )
    base_eval["checkpoint_path"] = "models/checkpoints/best_model.pth"
    base_eval["selected_epoch"] = 1
    base_eval["learning_rate"] = 1e-4
    base_eval["logit_source"] = base_source

    final_ckpt = PROJECT_ROOT / "models" / "final_densenet121.pth"
    results = [base_eval]
    if final_ckpt.is_file():
        if image_lookup is None:
            image_lookup = build_image_lookup(images_root)
        cand_val_p = out_dir / "final_densenet121_val_logits.npy"
        cand_test_p = out_dir / "final_densenet121_test_logits.npy"
        if cand_val_p.is_file() and cand_test_p.is_file():
            cand_val_logits = np.load(cand_val_p)
            cand_val_targets = val_targets_ref
            cand_test_logits = np.load(cand_test_p)
            cand_test_targets = test_targets_ref
            val_sec, test_sec = 0.0, 0.0
        else:
            cand_val_logits, cand_val_targets, _, val_sec = predict_logits_for_dataframe(
                final_ckpt, val_df, image_lookup, class_names, num_workers=num_workers
            )
            cand_test_logits, cand_test_targets, _, test_sec = predict_logits_for_dataframe(
                final_ckpt, test_df, image_lookup, class_names, num_workers=num_workers
            )
            np.save(cand_val_p, cand_val_logits)
            np.save(cand_test_p, cand_test_logits)

        cand_eval = evaluate_frozen_candidate_once(
            label="nb03_final_densenet121_epoch6",
            val_logits=cand_val_logits,
            val_targets=cand_val_targets,
            test_logits=cand_test_logits,
            test_targets=cand_test_targets,
            class_names=class_names,
            val_patient_ids=val_pids,
            test_patient_ids=test_pids,
        )
        cand_eval["checkpoint_path"] = "models/final_densenet121.pth"
        cand_eval["selected_epoch"] = 6
        cand_eval["learning_rate"] = 1e-4
        cand_eval["val_inference_seconds"] = val_sec
        cand_eval["test_inference_seconds"] = test_sec
        results.append(cand_eval)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_audit": split_audit,
        "comparisons": results,
        "production_checkpoint_replaced": False,
    }
    (out_dir / "existing_checkpoints_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    with (out_dir / "existing_checkpoints_per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model_label",
                "disease",
                "support_positive",
                "auroc",
                "raw_threshold",
                "raw_f1",
                "cal_threshold",
                "cal_f1",
                "raw_brier",
                "cal_brier",
                "raw_ece_10bins",
                "cal_ece_10bins",
            ],
        )
        writer.writeheader()
        for item in results:
            for row in item["per_class"]:
                writer.writerow({"model_label": item["model_label"], **row})

    return payload


def main() -> int:
    args = parse_args()
    out: dict[str, Any] = {}
    if args.compare_existing:
        out["existing_comparison"] = compare_existing_checkpoints(args.out_dir, num_workers=args.num_workers)
    if args.run_experiments:
        exps = []
        mode_tag = "smoke" if (args.max_train_batches or args.max_val_batches) else "full"
        for lr in args.learning_rates:
            exp_dir = args.out_dir / f"{mode_tag}_lr_{lr:.0e}_{args.weighting_mode}_seed{args.seed}"
            exps.append(
                run_controlled_training_experiment(
                    project_dir=PROJECT_ROOT,
                    learning_rate=lr,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum_steps=args.grad_accum_steps,
                    seed=args.seed,
                    weighting_mode=args.weighting_mode,
                    num_workers=args.num_workers,
                    max_train_batches=args.max_train_batches,
                    max_val_batches=args.max_val_batches,
                    out_dir=exp_dir,
                )
            )
        out["experiments"] = exps
        (args.out_dir / f"{mode_tag}_experiments_summary.json").write_text(
            json.dumps(exps, indent=2), encoding="utf-8"
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
