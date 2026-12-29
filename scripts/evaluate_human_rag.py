"""Calculate human RAG evaluation metrics from completed or pending review CSVs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.human_rag_eval import evaluate_human_rag_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--relevance-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "relevance_review_v2.csv",
    )
    parser.add_argument(
        "--grounding-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "grounding_review_v2.csv",
    )
    parser.add_argument(
        "--chunk-metadata",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "vector_index" / "medical_chunk_metadata.json",
    )
    parser.add_argument(
        "--registry-csv",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "source_registry.csv",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "final_evaluation" / "human_rag_evaluation.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "final_evaluation" / "human_rag_evaluation_report.md",
    )
    parser.add_argument(
        "--strict-validation",
        action="store_true",
        help="Exit non-zero if duplicate entries, missing IDs, invalid source references, or inconsistent indicators are present.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = evaluate_human_rag_files(
        relevance_csv_path=args.relevance_csv,
        grounding_csv_path=args.grounding_csv,
        out_json_path=args.out_json,
        out_md_path=args.out_md,
        strict_validation=args.strict_validation,
        chunk_metadata_path=args.chunk_metadata if args.chunk_metadata.is_file() else None,
        registry_csv_path=args.registry_csv if args.registry_csv.is_file() else None,
        require_traceable_urls=args.strict_validation,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
