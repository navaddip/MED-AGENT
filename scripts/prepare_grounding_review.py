"""Export review-ready human answer grounding CSV (v2 live MedAgent RAG or legacy NB10 export)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.human_rag_eval import (
    build_grounding_review_dataset,
    build_v2_grounding_review_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("active-kb", "nb10-export"),
        default="active-kb",
        help="Default active-kb generates real answers with MedAgent RAG and extracts claim rows.",
    )
    parser.add_argument(
        "--queries-json",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "rag_eval_queries_v2.json",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "vector_index",
    )
    parser.add_argument(
        "--registry-csv",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "source_registry.csv",
    )
    parser.add_argument(
        "--snapshot-json",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "retrieval_snapshot_v2.json",
    )
    parser.add_argument(
        "--answers-json",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "generated_answers_v2.json",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "grounding_review_v2.csv",
    )
    parser.add_argument(
        "--template-csv",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "human_review" / "grounding_review_template.csv",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--allow-offline-fallback",
        action="store_true",
        help="Allow fallback text if Ollama is unreachable (off by default to prevent fake grounding rows).",
    )
    # Legacy NB10 flags preserved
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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.mode == "active-kb":
        summary = build_v2_grounding_review_dataset(
            queries_json_path=args.queries_json,
            index_dir=args.index_dir,
            registry_csv_path=args.registry_csv,
            out_csv_path=args.out_csv,
            template_csv_path=args.template_csv,
            answers_json_path=args.answers_json,
            snapshot_json_path=args.snapshot_json,
            top_k=args.top_k,
            allow_offline_fallback=args.allow_offline_fallback,
        )
    else:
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
