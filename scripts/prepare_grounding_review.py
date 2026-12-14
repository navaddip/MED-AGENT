"""Export review-ready human answer grounding CSV and blank template."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.human_rag_eval import build_grounding_review_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grounding-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "rag_quality" / "grounding_review.csv",
    )
    parser.add_argument(
        "--answer-results",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "rag_quality" / "answer_results.json",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "grounding_review_v1.csv",
    )
    parser.add_argument(
        "--template-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "grounding_review_template.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_grounding_review_dataset(
        grounding_csv_path=args.grounding_csv,
        answer_results_json_path=args.answer_results,
        out_csv_path=args.out_csv,
        template_csv_path=args.template_csv,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
