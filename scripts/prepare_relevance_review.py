"""Export review-ready human retrieval relevance CSV and blank template."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.human_rag_eval import build_relevance_review_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrieval-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "rag_quality" / "retrieval_results.csv",
    )
    parser.add_argument(
        "--manual-review-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "rag_quality" / "manual_relevance_review.csv",
    )
    parser.add_argument(
        "--chunk-metadata",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "vector_index" / "medical_chunk_metadata.json",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "relevance_review_v1.csv",
    )
    parser.add_argument(
        "--template-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "relevance_review_template.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_relevance_review_dataset(
        retrieval_csv_path=args.retrieval_csv,
        manual_review_csv_path=args.manual_review_csv,
        chunk_metadata_path=args.chunk_metadata,
        out_csv_path=args.out_csv,
        template_csv_path=args.template_csv,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
