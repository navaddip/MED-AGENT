"""Unit tests for Phase 1 human RAG review exports and metric calculations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from evaluation.human_rag_eval import (
    GROUNDING_COLUMNS,
    GROUNDING_COLUMNS_V2,
    HUMAN_REVIEW_DATASET_VERSION,
    RELEVANCE_COLUMNS,
    RELEVANCE_COLUMNS_V2,
    build_grounding_review_dataset,
    build_relevance_review_dataset,
    build_v2_grounding_review_dataset,
    build_v2_relevance_review_dataset,
    compute_grounding_metrics,
    compute_relevance_metrics,
    evaluate_human_rag_files,
    extract_answer_claims,
)
from app.services.retriever import MedicalKnowledgeRetriever


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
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


@pytest.mark.unit
def test_export_builders_leave_human_columns_blank_in_tmp_path(synthetic_workspace: dict, tmp_path: Path) -> None:
    ret_csv = tmp_path / "retrieval_results.csv"
    man_csv = tmp_path / "manual_relevance.csv"
    grd_csv = tmp_path / "grounding.csv"
    ans_json = tmp_path / "answers.json"

    with ret_csv.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(
            h,
            fieldnames=["question_id", "question", "rank", "chunk_id", "source_name", "similarity", "chunk_excerpt"],
        )
        w.writeheader()
        w.writerow(
            {
                "question_id": "Q01",
                "question": "What causes atelectasis?",
                "rank": "1",
                "chunk_id": "synth-chunk-00",
                "source_name": "collapsed_lung_nlm_topic.txt",
                "similarity": "0.84",
                "chunk_excerpt": "Collapsed lung tissue excerpt.",
            }
        )
    with man_csv.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(
            h,
            fieldnames=[
                "question_id",
                "question",
                "rank",
                "chunk_id",
                "source_name",
                "similarity",
                "agent_draft_relevant",
                "human_confirmed_relevant",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "question_id": "Q01",
                "question": "What causes atelectasis?",
                "rank": "1",
                "chunk_id": "synth-chunk-00",
                "source_name": "collapsed_lung_nlm_topic.txt",
                "similarity": "0.84",
                "agent_draft_relevant": "yes",
                "human_confirmed_relevant": "",
            }
        )
    with grd_csv.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(
            h,
            fieldnames=["question_id", "question", "claim_index", "claim_text", "cited_ids_on_claim"],
        )
        w.writeheader()
        w.writerow(
            {
                "question_id": "Q01",
                "question": "What causes atelectasis?",
                "claim_index": "1",
                "claim_text": "Atelectasis involves partial lung collapse [S1].",
                "cited_ids_on_claim": "S1",
            }
        )
    ans_json.write_text(
        json.dumps(
            [
                {
                    "question_id": "Q01",
                    "query": "What causes atelectasis?",
                    "answer": "Atelectasis involves partial lung collapse [S1].",
                    "sources": {
                        "S1": {"source_url": "https://medlineplus.gov/collapsedlung.html"},
                    },
                }
            ]
        ),
        encoding="utf-8",
    )

    rel_out = tmp_path / "rel_v2.csv"
    rel_summary = build_relevance_review_dataset(
        retrieval_csv_path=ret_csv,
        manual_review_csv_path=man_csv,
        chunk_metadata_path=synthetic_workspace["meta_path"],
        out_csv_path=rel_out,
        template_csv_path=tmp_path / "rel_tpl.csv",
    )
    assert rel_summary["rows_exported"] == 1
    with rel_out.open("r", encoding="utf-8", newline="") as h:
        rel_rows = list(csv.DictReader(h))
    assert rel_rows[0]["reviewer_relevance_label"] == ""
    assert rel_rows[0]["source_url"].startswith("https://")

    grd_out = tmp_path / "grd_v2.csv"
    grd_summary = build_grounding_review_dataset(
        grounding_csv_path=grd_csv,
        answer_results_json_path=ans_json,
        out_csv_path=grd_out,
        template_csv_path=tmp_path / "grd_tpl.csv",
    )
    assert grd_summary["rows_exported"] == 1
    with grd_out.open("r", encoding="utf-8", newline="") as h:
        grd_rows = list(csv.DictReader(h))
    assert grd_rows[0]["human_support_label"] == ""
    assert grd_rows[0]["source_url"].startswith("https://")


@pytest.mark.integration
@pytest.mark.artifacts
def test_export_scripts_leave_human_columns_blank_on_real_outputs(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    required = [
        root / "outputs" / "rag_quality" / "retrieval_results.csv",
        root / "outputs" / "rag_quality" / "manual_relevance_review.csv",
        root / "outputs" / "rag_quality" / "grounding_review.csv",
        root / "outputs" / "rag_quality" / "answer_results.json",
    ]
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    if missing:
        pytest.skip(f"Missing gitignored NB10 outputs: {', '.join(missing)}")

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
    # Note: active medical_chunk_metadata.json purged the 2 legacy /ency/ docs, so mid-document chunks in NB10's v1 export cleanly yield ""
    assert all((not r["source_url"] or r["source_url"].startswith("https://")) for r in rel_rows)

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


@pytest.mark.unit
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


@pytest.mark.unit
def test_v2_builders_traceability_and_invalid_reference_validation(synthetic_workspace: dict, tmp_path: Path) -> None:
    queries_json = tmp_path / "queries_v2.json"
    queries_json.write_text(
        json.dumps(
            {
                "suite_version": "test_v2",
                "queries": [
                    {
                        "query_id": "Q2-01",
                        "category": "disease_specific",
                        "target_class": "Atelectasis",
                        "expected_scope": "in_scope",
                        "query": "What causes atelectasis?",
                    },
                    {
                        "query_id": "Q2-02",
                        "category": "disease_specific",
                        "target_class": "Effusion",
                        "expected_scope": "in_scope",
                        "query": "What is pleural effusion?",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    registry_csv = tmp_path / "source_registry.csv"
    with registry_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source_id", "local_filename", "source_title", "source_url", "permission_status"],
        )
        writer.writeheader()
        meta_rows = json.loads(synthetic_workspace["meta_path"].read_text(encoding="utf-8"))
        for idx, m in enumerate(meta_rows, start=1):
            writer.writerow(
                {
                    "source_id": f"SYNTH-{idx:02d}",
                    "local_filename": m["source_name"],
                    "source_title": m["source_title"],
                    "source_url": m["source_url"],
                    "permission_status": "public_domain_us_gov_nlm_with_attribution",
                }
            )

    retriever = MedicalKnowledgeRetriever(
        settings=synthetic_workspace["settings"],
        embedding_model=synthetic_workspace["embedder"],
    )

    class _FakeGen:
        def generate_answer(self, query: str, evidence: list[dict], **_kwargs):
            return {
                "status": "ok",
                "query": query,
                "model": "stub-llama",
                "answer": "Pleural effusion is fluid around the lung [S1]. Cardiothoracic ratio above 0.50 indicates enlargement [S2].\n\nPlease consult a qualified clinician.",
                "sources": {
                    f"S{e['rank']}": {
                        "chunk_id": e["chunk_id"],
                        "source_name": e["source_name"],
                        "source_url": e["source_url"],
                        "text": e["text"],
                    }
                    for e in evidence
                },
                "citation_check": {"cited_ids": ["S1", "S2"], "all_identifiers_valid": True},
                "guardrails_triggered": [],
            }

    rel_v2 = tmp_path / "rel_v2.csv"
    grd_v2 = tmp_path / "grd_v2.csv"
    snap_v2 = tmp_path / "snap_v2.json"
    ans_v2 = tmp_path / "ans_v2.json"

    rel_summary = build_v2_relevance_review_dataset(
        queries_json_path=queries_json,
        index_dir=synthetic_workspace["kb_raw_dir"].parent / "vector_index",
        registry_csv_path=registry_csv,
        out_csv_path=rel_v2,
        template_csv_path=tmp_path / "rel_tpl.csv",
        snapshot_json_path=snap_v2,
        top_k=3,
        retriever=retriever,
    )
    assert rel_summary["rows_exported"] == 6
    assert rel_summary["dataset_version"] == HUMAN_REVIEW_DATASET_VERSION

    grd_summary = build_v2_grounding_review_dataset(
        queries_json_path=queries_json,
        index_dir=synthetic_workspace["kb_raw_dir"].parent / "vector_index",
        registry_csv_path=registry_csv,
        out_csv_path=grd_v2,
        template_csv_path=tmp_path / "grd_tpl.csv",
        answers_json_path=ans_v2,
        snapshot_json_path=snap_v2,
        top_k=3,
        retriever=retriever,
        answer_generator=_FakeGen(),
        allow_offline_fallback=False,
    )
    assert grd_summary["unique_answers"] == 2
    assert grd_summary["rows_exported"] == 6  # 3 claims per answer x 2 answers

    eval_out = evaluate_human_rag_files(
        relevance_csv_path=rel_v2,
        grounding_csv_path=grd_v2,
        out_json_path=tmp_path / "eval_v2.json",
        out_md_path=tmp_path / "eval_v2.md",
        strict_validation=True,
        chunk_metadata_path=synthetic_workspace["meta_path"],
        registry_csv_path=registry_csv,
        require_traceable_urls=True,
    )
    assert eval_out["workflow_states"]["dataset_generation"] == "complete"
    assert eval_out["workflow_states"]["schema_and_reference_validation"] == "passed"
    assert eval_out["workflow_states"]["human_review"] == "pending_human_review"
    assert eval_out["workflow_states"]["human_evaluation_metrics"] == "unavailable_pending_human_labels"

    # Decimal point 0.50 must not split a single clinical sentence
    claims = extract_answer_claims("[Answer]\nCardiothoracic ratio is 0.50 on PA film [S1]. Please consult a clinician.")
    assert len(claims) == 2

    # Unreviewed duplicate pairs and invalid source references must raise under strict validation
    bad_rel = [
        {
            "review_id": "R1",
            "query_id": "Q2-01",
            "source_id": "BAD-ID",
            "source_name": "missing.txt",
            "retrieved_passage_id": "unknown-chunk",
            "source_url": "not-a-url",
            "retrieval_rank": "1",
            "reviewer_relevance_label": "",
        },
        {
            "review_id": "R2",
            "query_id": "Q2-01",
            "source_id": "SYNTH-01",
            "source_name": "collapsed_lung_nlm_topic.txt",
            "retrieved_passage_id": "unknown-chunk",
            "source_url": "https://medlineplus.gov/collapsedlung.html",
            "retrieval_rank": "1",
            "reviewer_relevance_label": "",
        },
    ]
    bad_metrics = compute_relevance_metrics(
        bad_rel,
        strict_validation=False,
        known_chunk_ids={"synth-chunk-00"},
        known_source_names={"collapsed_lung_nlm_topic.txt"},
        known_source_ids={"SYNTH-01"},
        require_traceable_urls=True,
    )
    assert len(bad_metrics["validation"]["duplicate_entries"]) >= 1
    assert len(bad_metrics["validation"]["invalid_source_references"]) == 5
    with pytest.raises(ValueError, match="Relevance validation failed"):
        compute_relevance_metrics(bad_rel, strict_validation=True, known_chunk_ids={"synth-chunk-00"}, require_traceable_urls=True)

    # Templates must preserve exact v2 headers
    tpl_headers = (tmp_path / "rel_tpl.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(tpl_headers) == RELEVANCE_COLUMNS_V2
    grd_tpl_headers = (tmp_path / "grd_tpl.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert tuple(grd_tpl_headers) == GROUNDING_COLUMNS_V2


@pytest.mark.unit
def test_real_human_review_csvs_validate_strictly_with_zero_human_labels(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    kb_meta = root / "knowledge_base" / "vector_index" / "medical_chunk_metadata.json"
    reg_csv = root / "knowledge_base" / "source_registry.csv"

    summary_v2 = evaluate_human_rag_files(
        relevance_csv_path=root / "evaluation" / "human_review" / "relevance_review_v2.csv",
        grounding_csv_path=root / "evaluation" / "human_review" / "grounding_review_v2.csv",
        out_json_path=tmp_path / "strict_v2.json",
        out_md_path=tmp_path / "strict_v2.md",
        strict_validation=True,
        chunk_metadata_path=kb_meta if kb_meta.is_file() else None,
        registry_csv_path=reg_csv if reg_csv.is_file() else None,
        require_traceable_urls=True,
    )
    assert summary_v2["status"] == "pending_human_review"
    assert summary_v2["workflow_states"]["dataset_generation"] == "complete"
    assert summary_v2["workflow_states"]["schema_and_reference_validation"] == "passed"
    assert summary_v2["workflow_states"]["human_evaluation_metrics"] == "unavailable_pending_human_labels"
    assert summary_v2["relevance_evaluation"]["total_records"] == 185
    assert summary_v2["relevance_evaluation"]["unique_queries"] == 37
    assert summary_v2["relevance_evaluation"]["unique_sources"] == 31
    assert summary_v2["relevance_evaluation"]["reviewed_records"] == 0
    assert summary_v2["relevance_evaluation"]["pending_records"] == 185
    assert summary_v2["grounding_evaluation"]["total_records"] == 345
    assert summary_v2["grounding_evaluation"]["unique_answers"] == 37
    assert summary_v2["grounding_evaluation"]["reviewed_records"] == 0
    assert summary_v2["grounding_evaluation"]["pending_records"] == 345

    rel_text = (root / "evaluation" / "human_review" / "relevance_review_v2.csv").read_text(encoding="utf-8")
    grd_text = (root / "evaluation" / "human_review" / "grounding_review_v2.csv").read_text(encoding="utf-8")
    assert "ency/article" not in rel_text and "atelectasis_medlineplus.txt" not in rel_text
    assert "ency/article" not in grd_text and "pleural_effusion_medlineplus.txt" not in grd_text

    # Archived historical v1 baseline must remain unlabelled; /ency/ URLs were redacted in Phase 6 governance cleanup
    summary_v1 = evaluate_human_rag_files(
        relevance_csv_path=root / "evaluation" / "human_review" / "archive" / "relevance_review_v1.csv",
        grounding_csv_path=root / "evaluation" / "human_review" / "archive" / "grounding_review_v1.csv",
        out_json_path=tmp_path / "strict_v1.json",
        out_md_path=tmp_path / "strict_v1.md",
        strict_validation=False,
    )
    assert summary_v1["status"] == "pending_human_review"
    assert summary_v1["relevance_evaluation"]["total_records"] == 170
    assert summary_v1["relevance_evaluation"]["reviewed_records"] == 0
    assert summary_v1["relevance_evaluation"]["validation"]["duplicate_entries"] == []
    assert summary_v1["relevance_evaluation"]["validation"]["missing_identifiers"] == []
    assert all(
        item["value"] == "[REDACTED_RESTRICTED_ENCY_URL]"
        for item in summary_v1["relevance_evaluation"]["validation"]["invalid_source_references"]
    )
    assert summary_v1["grounding_evaluation"]["total_records"] == 190
    assert summary_v1["grounding_evaluation"]["reviewed_records"] == 0
    assert summary_v1["grounding_evaluation"]["validation"]["duplicate_entries"] == []
    assert all(
        item.get("reason") == "cited_claim_missing_source_url"
        for item in summary_v1["grounding_evaluation"]["validation"]["invalid_source_references"]
    )
