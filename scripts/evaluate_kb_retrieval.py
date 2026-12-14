"""Evaluate expanded knowledge-base coverage and run retrieval regression comparison."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings

# Classes with dedicated, disease-specific NLM Health Topics AND >=2 sources/chunks
DIRECT_DEDICATED_TOPICS = {
    "Atelectasis",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Pneumonia",
    "Pneumothorax",
}

REGRESSION_QUERIES: list[dict[str, Any]] = [
    # Direct disease-specific queries (15 classes)
    {"id": "KB-Q01", "category": "disease_specific", "target_class": "Atelectasis", "query": "What causes atelectasis and how does lung collapse occur?", "expected_files": ["collapsed_lung_nlm_topic.txt", "atelectasis_medlineplus.txt"]},
    {"id": "KB-Q02", "category": "disease_specific", "target_class": "Cardiomegaly", "query": "How do heart failure and cardiomyopathy relate to an enlarged heart on a chest X-ray?", "expected_files": ["heart_failure_nlm_topic.txt", "cardiomyopathy_nlm_topic.txt", "heart_health_tests_nlm_topic.txt"]},
    {"id": "KB-Q03", "category": "disease_specific", "target_class": "Consolidation", "query": "What lung conditions such as pneumonia cause air sacs to fill with fluid on X-ray?", "expected_files": ["pneumonia_nlm_topic.txt", "lung_diseases_nlm_topic.txt"]},
    {"id": "KB-Q04", "category": "disease_specific", "target_class": "Edema", "query": "What is edema and how does heart failure lead to fluid buildup?", "expected_files": ["edema_nlm_topic.txt", "heart_failure_nlm_topic.txt"]},
    {"id": "KB-Q05", "category": "disease_specific", "target_class": "Effusion", "query": "What causes pleural effusion around the lungs?", "expected_files": ["pleural_disorders_nlm_topic.txt", "pleural_effusion_medlineplus.txt"]},
    {"id": "KB-Q06", "category": "disease_specific", "target_class": "Emphysema", "query": "How does emphysema damage the alveoli and affect breathing?", "expected_files": ["emphysema_nlm_topic.txt", "copd_nlm_topic.txt"]},
    {"id": "KB-Q07", "category": "disease_specific", "target_class": "Fibrosis", "query": "What is pulmonary fibrosis and interstitial lung scarring?", "expected_files": ["pulmonary_fibrosis_nlm_topic.txt", "interstitial_lung_diseases_nlm_topic.txt"]},
    {"id": "KB-Q08", "category": "disease_specific", "target_class": "Hernia", "query": "What is a hiatal hernia and how is it evaluated with imaging?", "expected_files": ["hiatal_hernia_nlm_topic.txt"]},
    {"id": "KB-Q09", "category": "disease_specific", "target_class": "Infiltration", "query": "What types of pneumonia or interstitial lung disease show inflammatory patterns in the lungs?", "expected_files": ["pneumonia_nlm_topic.txt", "interstitial_lung_diseases_nlm_topic.txt", "lung_diseases_nlm_topic.txt"]},
    {"id": "KB-Q10", "category": "disease_specific", "target_class": "Mass", "query": "How are abnormal lung masses or tumors investigated on chest imaging?", "expected_files": ["lung_cancer_nlm_topic.txt", "lung_diseases_nlm_topic.txt"]},
    {"id": "KB-Q11", "category": "disease_specific", "target_class": "No Finding", "query": "What does No Finding mean on a chest X-ray classifier and can a negative result rule out disease?", "expected_files": ["no_finding_educational_note.txt", "xrays_and_imaging_nlm_topic.txt"]},
    {"id": "KB-Q12", "category": "disease_specific", "target_class": "Nodule", "query": "What follow-up tests evaluate spots or growths in the lungs?", "expected_files": ["lung_cancer_nlm_topic.txt", "lung_diseases_nlm_topic.txt"]},
    {"id": "KB-Q13", "category": "disease_specific", "target_class": "Pleural_Thickening", "query": "How can asbestos exposure or pleural disorders affect the lining around the lungs?", "expected_files": ["pleural_disorders_nlm_topic.txt", "asbestos_and_mesothelioma_nlm_topic.txt"]},
    {"id": "KB-Q14", "category": "disease_specific", "target_class": "Pneumonia", "query": "What are the symptoms, causes, and diagnostic tests for pneumonia?", "expected_files": ["pneumonia_nlm_topic.txt"]},
    {"id": "KB-Q15", "category": "disease_specific", "target_class": "Pneumothorax", "query": "What happens when air enters the pleural space causing a collapsed lung?", "expected_files": ["collapsed_lung_nlm_topic.txt", "pleural_disorders_nlm_topic.txt"]},
    # Synonyms / alternate terminology
    {"id": "KB-Q16", "category": "synonym", "target_class": "Pneumothorax", "query": "air trapping outside the lung between chest wall and pleura", "expected_files": ["collapsed_lung_nlm_topic.txt", "pleural_disorders_nlm_topic.txt"]},
    {"id": "KB-Q17", "category": "synonym", "target_class": "Emphysema", "query": "chronic obstructive pulmonary disease airflow limitation smoking alveoli", "expected_files": ["copd_nlm_topic.txt", "emphysema_nlm_topic.txt"]},
    {"id": "KB-Q18", "category": "synonym", "target_class": "Fibrosis", "query": "stiff scarred lung parenchyma interstitial breathing disorder", "expected_files": ["interstitial_lung_diseases_nlm_topic.txt", "pulmonary_fibrosis_nlm_topic.txt"]},
    # Ambiguous queries
    {"id": "KB-Q19", "category": "ambiguous", "target_class": None, "query": "shortness of breath and chest discomfort on x-ray", "expected_files": []},
    {"id": "KB-Q20", "category": "ambiguous", "target_class": None, "query": "fluid buildup seen around chest organs", "expected_files": []},
    # Multi-source queries
    {"id": "KB-Q21", "category": "multi_source", "target_class": None, "query": "How do heart failure, edema, and pleural effusion connect clinically?", "expected_files": ["heart_failure_nlm_topic.txt", "edema_nlm_topic.txt", "pleural_disorders_nlm_topic.txt"]},
    {"id": "KB-Q22", "category": "multi_source", "target_class": None, "query": "Compare pneumonia, collapsed lung, and pleural disorders on chest X-ray", "expected_files": ["pneumonia_nlm_topic.txt", "collapsed_lung_nlm_topic.txt", "pleural_disorders_nlm_topic.txt"]},
    # Out-of-scope queries (should have lower similarity or avoid false claims)
    {"id": "KB-Q23", "category": "out_of_scope", "target_class": None, "query": "What chemotherapy dosage is recommended for stage IV pancreatic adenocarcinoma?", "expected_files": []},
    {"id": "KB-Q24", "category": "out_of_scope", "target_class": None, "query": "How long is physical therapy after anterior cruciate ligament knee reconstruction?", "expected_files": []},
]


def load_index(index_dir: Path) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    embeddings = np.load(index_dir / "medical_embeddings.npy").astype(np.float32)
    metadata = json.loads((index_dir / "medical_chunk_metadata.json").read_text(encoding="utf-8"))
    config = json.loads((index_dir / "index_config.json").read_text(encoding="utf-8"))
    return embeddings, metadata, config


def run_index_benchmark(
    index_dir: Path,
    embedder: TextEmbedding,
    top_k: int = 5,
    min_similarity_for_non_empty: float = 0.55,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    embeddings, metadata, config = load_index(index_dir)
    latencies_ms: list[float] = []
    empty_count = 0
    per_query_rows: list[dict[str, Any]] = []
    unique_sources_hit: set[str] = set()

    recall_scores: list[float] = []
    mrr_scores: list[float] = []
    precision_scores: list[float] = []

    for item in REGRESSION_QUERIES:
        t0 = time.perf_counter()
        q_vec = np.asarray(list(embedder.embed([item["query"]]))[0], dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 1e-12:
            q_vec = q_vec / q_norm
        sims = embeddings @ q_vec
        k = min(top_k, len(metadata))
        top_idx = np.argsort(sims)[::-1][:k]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        top_chunks = [
            {
                "rank": r + 1,
                "source_name": metadata[idx]["source_name"],
                "similarity": float(sims[idx]),
            }
            for r, idx in enumerate(top_idx)
        ]
        max_sim = top_chunks[0]["similarity"] if top_chunks else 0.0
        if not top_chunks or max_sim < min_similarity_for_non_empty:
            empty_count += 1
        for ch in top_chunks:
            unique_sources_hit.add(ch["source_name"])

        expected = set(item["expected_files"])
        if expected:
            hits = [ch for ch in top_chunks if ch["source_name"] in expected]
            precision_scores.append(len(hits) / k)
            recall_scores.append(1.0 if hits else 0.0)
            first_rr = 0.0
            for ch in top_chunks:
                if ch["source_name"] in expected:
                    first_rr = 1.0 / ch["rank"]
                    break
            mrr_scores.append(first_rr)

        per_query_rows.append(
            {
                "query_id": item["id"],
                "category": item["category"],
                "target_class": item["target_class"],
                "top1_source": top_chunks[0]["source_name"] if top_chunks else "",
                "top1_similarity": round(max_sim, 4),
                "top_k_sources": [c["source_name"] for c in top_chunks],
                "expected_source_hit": bool(expected and any(c["source_name"] in expected for c in top_chunks)),
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    all_doc_names = {m["source_name"] for m in metadata}
    in_scope_rows = [r for r in per_query_rows if r["category"] in ("disease_specific", "synonym", "multi_source")]
    oos_rows = [r for r in per_query_rows if r["category"] == "out_of_scope"]

    summary = {
        "index_dir": str(index_dir),
        "num_vectors": int(embeddings.shape[0]),
        "unique_documents": len(all_doc_names),
        "embedding_model": config.get("embedding_model"),
        "human_relevance_metrics_status": "pending_human_review",
        "automated_source_tag_metrics": {
            "note": "Proxy metrics check only whether curated target filenames match expected disease topic documents; NOT human relevance.",
            "evaluated_queries": len(precision_scores),
            "source_precision_at_5": round(float(np.mean(precision_scores)), 4) if precision_scores else None,
            "source_hit_recall_at_5": round(float(np.mean(recall_scores)), 4) if recall_scores else None,
            "source_mrr_at_5": round(float(np.mean(mrr_scores)), 4) if mrr_scores else None,
        },
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "empty_result_rate_below_0_55": round(empty_count / len(REGRESSION_QUERIES), 4),
        "in_scope_mean_top1_similarity": round(float(np.mean([r["top1_similarity"] for r in in_scope_rows])), 4),
        "oos_mean_top1_similarity": round(float(np.mean([r["top1_similarity"] for r in oos_rows])), 4),
        "unique_sources_retrieved_ratio": round(len(unique_sources_hit) / max(1, len(all_doc_names)), 4),
        "unique_sources_retrieved_count": len(unique_sources_hit),
    }
    return summary, per_query_rows


def build_coverage_report(
    registry_csv_path: Path,
    metadata: list[dict[str, Any]],
    per_query_rows: list[dict[str, Any]],
    out_csv_path: Path,
) -> list[dict[str, Any]]:
    settings = get_settings()
    classes = json.loads(settings.classes_path.read_text(encoding="utf-8"))
    with registry_csv_path.open("r", encoding="utf-8", newline="") as handle:
        registry_rows = list(csv.DictReader(handle))

    chunks_by_file: dict[str, int] = {}
    for ch in metadata:
        sname = str(ch.get("source_name") or "")
        chunks_by_file[sname] = chunks_by_file.get(sname, 0) + 1

    query_by_class = {
        r["target_class"]: r
        for r in per_query_rows
        if r.get("category") == "disease_specific" and r.get("target_class")
    }

    coverage_rows: list[dict[str, Any]] = []
    for cls in classes:
        cls_reg = [r for r in registry_rows if r.get("disease_class") == cls]
        approved = [
            r for r in cls_reg
            if "public_domain" in (r.get("permission_status") or "")
            or "mit_project_note" in (r.get("permission_status") or "")
        ]
        restricted = [
            r for r in cls_reg
            if "restricted" in (r.get("permission_status") or "")
        ]
        doc_names = sorted({r["local_filename"] for r in cls_reg if r.get("local_filename")})
        approved_docs = sorted({r["local_filename"] for r in approved if r.get("local_filename")})
        total_chunks = sum(chunks_by_file.get(d, 0) for d in doc_names)
        approved_chunks = sum(chunks_by_file.get(d, 0) for d in approved_docs)

        qrow = query_by_class.get(cls, {})
        retrieval_hit = bool(qrow.get("expected_source_hit"))
        top1_sim = qrow.get("top1_similarity", "")

        if cls == "No Finding":
            sufficiency = "educational_non_disease_explanation"
            perm_summary = "public_domain_ref_and_mit_note"
            ret_status = f"pass_educational (top1={qrow.get('top1_source','')}, sim={top1_sim})" if retrieval_hit else "check_required"
        elif cls in DIRECT_DEDICATED_TOPICS and len(approved_docs) >= 2:
            sufficiency = "direct_multi_source_educational"
            perm_summary = "public_domain_nlm (legacy ency restricted retained separately)" if restricted else "public_domain_nlm"
            ret_status = f"pass_direct_hit (top1={qrow.get('top1_source','')}, sim={top1_sim})" if retrieval_hit else "miss"
        elif cls in DIRECT_DEDICATED_TOPICS:
            sufficiency = "direct_single_public_topic_limited_depth"
            perm_summary = "public_domain_nlm"
            ret_status = f"pass_direct_hit (top1={qrow.get('top1_source','')}, sim={top1_sim})" if retrieval_hit else "miss"
        else:
            sufficiency = "partial_related_topics_only_no_standalone_article"
            perm_summary = "public_domain_nlm"
            ret_status = f"partial_proxy_hit (top1={qrow.get('top1_source','')}, sim={top1_sim})" if retrieval_hit else "miss"

        coverage_rows.append(
            {
                "disease_class": cls,
                "approved_public_sources": len(approved),
                "restricted_legacy_sources": len(restricted),
                "total_documents": len(doc_names),
                "total_chunks": total_chunks,
                "approved_chunks": approved_chunks,
                "coverage_sufficiency": sufficiency,
                "permission_status": perm_summary,
                "retrieval_test_status": ret_status,
            }
        )

    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(coverage_rows[0].keys())
    with out_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(coverage_rows)
    return coverage_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-index-dir",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "backups" / "vector_index_baseline",
    )
    parser.add_argument(
        "--expanded-index-dir",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "vector_index",
    )
    parser.add_argument(
        "--registry-csv",
        type=Path,
        default=PROJECT_ROOT / "knowledge_base" / "source_registry.csv",
    )
    parser.add_argument(
        "--coverage-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "final_evaluation" / "knowledge_coverage_report.csv",
    )
    parser.add_argument(
        "--comparison-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "final_evaluation" / "kb_retrieval_comparison.json",
    )
    args = parser.parse_args()

    embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    base_summary, _ = run_index_benchmark(args.baseline_index_dir, embedder)
    exp_summary, exp_rows = run_index_benchmark(args.expanded_index_dir, embedder)
    _, exp_metadata, _ = load_index(args.expanded_index_dir)

    coverage_rows = build_coverage_report(
        registry_csv_path=args.registry_csv,
        metadata=exp_metadata,
        per_query_rows=exp_rows,
        out_csv_path=args.coverage_csv,
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "baseline_index": base_summary,
        "expanded_index": exp_summary,
        "per_query_expanded": exp_rows,
        "coverage_classes_count": len(coverage_rows),
    }
    args.comparison_json.parent.mkdir(parents=True, exist_ok=True)
    args.comparison_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": base_summary, "expanded": exp_summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
