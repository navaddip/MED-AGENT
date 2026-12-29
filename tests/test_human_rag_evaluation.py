"""Unit tests for Phase 1 human RAG review exports and metric calculations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evaluation.human_rag_eval import (
    GROUNDING_COLUMNS,
    RELEVANCE_COLUMNS,
    build_grounding_review_dataset,
    build_relevance_review_dataset,
    compute_grounding_metrics,
    compute_relevance_metrics,
    evaluate_human_rag_files,
)


def test_empty_human_labels_report_pending_status(tmp_path: Path) -> None:
    rel_csv = tmp_path / "rel.csv"
    grd_csv = tmp_path / "grd.csv"
    with rel_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RELEVANCE_COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "review_id": "REL-0001",
                "query_id": "Q01",
                "query_text": "What is atelectasis?",
                "retrieved_passage_id": "c1",
                "source_title": "Atelectasis",
                "source_url": "https://example.org",
                "retrieval_rank": "1",
                "similarity_score": "0.8",
                "passage_excerpt": "Collapsed lung tissue.",
                "reviewer_relevance_label": "",
            }
        )
    with grd_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GROUNDING_COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "review_id": "GRD-0001",
                "answer_id": "Q01",
                "query": "What is atelectasis?",
                "generated_answer": "Collapse [S1]",
                "claim_index": "1",
                "claim_text": "Collapse [S1]",
                "citation_id": "S1",
                "source_url": "https://example.org",
                "human_support_label": "",
            }
        )

    summary = evaluate_human_rag_files(
        relevance_csv_path=rel_csv,
        grounding_csv_path=grd_csv,
        out_json_path=tmp_path / "out.json",
        out_md_path=tmp_path / "out.md",
    )
    assert summary["status"] == "pending_human_review"
    assert summary["relevance_evaluation"]["reviewed_records"] == 0
    assert summary["relevance_evaluation"]["relevant_proportion_strict"] is None
    assert summary["relevance_evaluation"]["precision_at_k"]["P@1"] is None
    assert summary["grounding_evaluation"]["reviewed_records"] == 0
    assert summary["grounding_evaluation"]["unsupported_claim_proportion"] is None
    assert "pending_human_review" in (tmp_path / "out.md").read_text(encoding="utf-8")


def test_relevance_metrics_precision_at_k_and_agreement() -> None:
    # Q01 has ranks 1..3 reviewed by two reviewers; rank 1 Relevant, rank 2 Irrelevant, rank 3 Partially relevant
    rows = [
        {"query_id": "Q01", "retrieved_passage_id": "c1", "retrieval_rank": "1", "reviewer_relevance_label": "Relevant", "reviewer_id": "REV-A"},
        {"query_id": "Q01", "retrieved_passage_id": "c1", "retrieval_rank": "1", "reviewer_relevance_label": "Relevant", "reviewer_id": "REV-B"},
        {"query_id": "Q01", "retrieved_passage_id": "c2", "retrieval_rank": "2", "reviewer_relevance_label": "Irrelevant", "reviewer_id": "REV-A"},
        {"query_id": "Q01", "retrieved_passage_id": "c2", "retrieval_rank": "2", "reviewer_relevance_label": "Partially relevant", "reviewer_id": "REV-B"},
        {"query_id": "Q01", "retrieved_passage_id": "c3", "retrieval_rank": "3", "reviewer_relevance_label": "Partially relevant", "reviewer_id": "REV-A"},
        {"query_id": "Q01", "retrieved_passage_id": "c3", "retrieval_rank": "3", "reviewer_relevance_label": "Partially relevant", "reviewer_id": "REV-B"},
        {"query_id": "Q02", "retrieved_passage_id": "c4", "retrieval_rank": "1", "reviewer_relevance_label": "Unable to assess", "reviewer_id": "REV-A"},
    ]
    metrics = compute_relevance_metrics(rows)
    assert metrics["reviewed_records"] == 7
    assert metrics["assessable_denominator"] == 6
    assert metrics["relevant_proportion_strict"] == pytest.approx(2 / 6, abs=1e-4)
    assert metrics["relevant_or_partial_proportion"] == pytest.approx(5 / 6, abs=1e-4)
    # Only Q01 has assessable rank 1; REV-A and REV-B both marked rank 1 Relevant -> P@1 = 1.0
    assert metrics["precision_at_k"]["P@1"] == 1.0
    assert metrics["precision_at_k_denominators"]["P@1"] == 1
    assert metrics["precision_at_k"]["P@3"] == pytest.approx(1 / 3, abs=1e-4)
    assert metrics["precision_at_k_including_partial"]["P@3"] == pytest.approx((1 + 0.5 + 1) / 3, abs=1e-4)
    assert metrics["precision_at_k"]["P@5"] is None
    assert metrics["inter_reviewer_agreement"]["status"] == "computed"
    assert metrics["inter_reviewer_agreement"]["shared_items_count"] == 3
    assert metrics["inter_reviewer_agreement"]["percent_agreement"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["inter_reviewer_agreement"]["cohens_kappa"] is not None


def test_grounding_metrics_and_invalid_label_rejection() -> None:
    rows = [
        {
            "answer_id": "Q01",
            "claim_index": "1",
            "claim_text": "Supported claim",
            "human_support_label": "Supported",
            "unsupported_claim_indicator": "false",
            "reviewer_id": "REV-1",
        },
        {
            "answer_id": "Q01",
            "claim_index": "2",
            "claim_text": "Partial claim",
            "human_support_label": "Partially supported",
            "unsupported_claim_indicator": "false",
            "reviewer_id": "REV-1",
        },
        {
            "answer_id": "Q02",
            "claim_index": "1",
            "claim_text": "Hallucinated claim",
            "human_support_label": "Unsupported",
            "unsupported_claim_indicator": "true",
            "reviewer_id": "REV-1",
        },
        {
            "answer_id": "Q02",
            "claim_index": "2",
            "claim_text": "Unclear claim",
            "human_support_label": "Unable to assess",
            "unsupported_claim_indicator": "",
            "reviewer_id": "REV-1",
        },
    ]
    metrics = compute_grounding_metrics(rows)
    assert metrics["status"] == "completed"
    assert metrics["assessable_denominator"] == 3
    assert metrics["citation_support_proportion_strict"] == pytest.approx(1 / 3, abs=1e-4)
    assert metrics["citation_support_proportion_including_partial"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["unsupported_claim_proportion"] == pytest.approx(1 / 3, abs=1e-4)
    assert metrics["indicator_mismatch_count"] == 0

    with pytest.raises(ValueError, match="Invalid label"):
        compute_grounding_metrics([{"answer_id": "Q1", "human_support_label": "bogus"}])


def test_export_scripts_leave_human_columns_blank_on_real_outputs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    rel_out = tmp_path / "relevance_review.csv"
    rel_tpl = tmp_path / "relevance_template.csv"
    rel_summary = build_relevance_review_dataset(
        retrieval_csv_path=root / "outputs" / "rag_quality" / "retrieval_results.csv",
        manual_review_csv_path=root / "outputs" / "rag_quality" / "manual_relevance_review.csv",
        chunk_metadata_path=root / "knowledge_base" / "vector_index" / "medical_chunk_metadata.json",
        out_csv_path=rel_out,
        template_csv_path=rel_tpl,
    )
    assert rel_summary["rows_exported"] == 170
    with rel_out.open("r", encoding="utf-8", newline="") as handle:
        rel_rows = list(csv.DictReader(handle))
    assert all(r["reviewer_relevance_label"] == "" for r in rel_rows)
    assert all(r["source_url"].startswith("https://") for r in rel_rows)

    grd_out = tmp_path / "grounding_review.csv"
    grd_tpl = tmp_path / "grounding_template.csv"
    grd_summary = build_grounding_review_dataset(
        grounding_csv_path=root / "outputs" / "rag_quality" / "grounding_review.csv",
        answer_results_json_path=root / "outputs" / "rag_quality" / "answer_results.json",
        out_csv_path=grd_out,
        template_csv_path=grd_tpl,
    )
    assert grd_summary["rows_exported"] == 190
    with grd_out.open("r", encoding="utf-8", newline="") as handle:
        grd_rows = list(csv.DictReader(handle))
    assert all(r["human_support_label"] == "" for r in grd_rows)
    cited_rows = [r for r in grd_rows if r["citation_id"]]
    assert cited_rows and all("https://" in r["source_url"] for r in cited_rows)


def test_validation_catches_duplicates_missing_ids_and_inconsistent_annotations() -> None:
    # Duplicate same-reviewer entry should be flagged, not double-counted or falsely mark pending set completed
    rel_rows = [
        {"review_id": "REL-1", "query_id": "Q01", "retrieved_passage_id": "c1", "retrieval_rank": "1", "reviewer_relevance_label": "Relevant", "reviewer_id": "REV-1"},
        {"review_id": "REL-1", "query_id": "Q01", "retrieved_passage_id": "c1", "retrieval_rank": "1", "reviewer_relevance_label": "Irrelevant", "reviewer_id": "REV-1"},
        {"review_id": "REL-2", "query_id": "Q02", "retrieved_passage_id": "c2", "retrieval_rank": "1", "reviewer_relevance_label": ""},
    ]
    rel_metrics = compute_relevance_metrics(rel_rows)
    assert rel_metrics["status"] == "partial_human_review"
    assert rel_metrics["reviewed_records"] == 1
    assert rel_metrics["pending_records"] == 1
    assert len(rel_metrics["validation"]["duplicate_entries"]) == 1
    with pytest.raises(ValueError, match="Relevance validation failed"):
        compute_relevance_metrics(rel_rows, strict_validation=True)

    # Disagreements listed when two different reviewers disagree
    rel_disagree = [
        {"query_id": "Q01", "retrieved_passage_id": "c1", "retrieval_rank": "1", "reviewer_relevance_label": "Relevant", "reviewer_id": "REV-A"},
        {"query_id": "Q01", "retrieved_passage_id": "c1", "retrieval_rank": "1", "reviewer_relevance_label": "Irrelevant", "reviewer_id": "REV-B"},
    ]
    dis_metrics = compute_relevance_metrics(rel_disagree)
    assert dis_metrics["inter_reviewer_agreement"]["disagreement_count"] == 1
    assert len(dis_metrics["inter_reviewer_agreement"]["disagreements"]) == 1

    # Missing identifiers and inconsistent/malformed indicators flagged cleanly
    grd_rows = [
        {"review_id": "GRD-1", "answer_id": "", "claim_index": "1", "claim_text": "", "human_support_label": "Supported", "unsupported_claim_indicator": "true", "reviewer_id": ""},
        {"review_id": "GRD-2", "answer_id": "Q01", "claim_index": "2", "claim_text": "Claim 2", "human_support_label": "Supported", "unsupported_claim_indicator": "maybe", "reviewer_id": "REV-1"},
    ]
    grd_metrics = compute_grounding_metrics(grd_rows)
    assert grd_metrics["indicator_mismatch_count"] == 1
    assert len(grd_metrics["validation"]["missing_identifiers"]) == 1
    assert len(grd_metrics["validation"]["missing_reviewer_ids_on_labeled_rows"]) == 1
    assert len(grd_metrics["validation"]["inconsistent_annotations"]) == 2
    with pytest.raises(ValueError, match="Grounding validation failed"):
        compute_grounding_metrics(grd_rows, strict_validation=True)


def test_real_human_review_csvs_validate_strictly_with_zero_human_labels(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    summary = evaluate_human_rag_files(
        relevance_csv_path=root / "evaluation" / "human_review" / "relevance_review_v1.csv",
        grounding_csv_path=root / "evaluation" / "human_review" / "grounding_review_v1.csv",
        out_json_path=tmp_path / "strict_out.json",
        out_md_path=tmp_path / "strict_out.md",
        strict_validation=True,
    )
    assert summary["status"] == "pending_human_review"
    assert summary["relevance_evaluation"]["total_records"] == 170
    assert summary["relevance_evaluation"]["reviewed_records"] == 0
    assert summary["relevance_evaluation"]["pending_records"] == 170
    assert summary["grounding_evaluation"]["total_records"] == 190
    assert summary["grounding_evaluation"]["reviewed_records"] == 0
    assert summary["grounding_evaluation"]["pending_records"] == 190
