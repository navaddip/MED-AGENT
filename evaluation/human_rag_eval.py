"""Human RAG evaluation schemas, template builders, and metric computations.

Strictly separates human-confirmed annotations from automated pipeline outputs:
when zero human labels are provided, metrics remain ``None`` and overall status
is reported as ``pending_human_review`` without substituting heuristic or
LLM-drafted judgments.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

RELEVANCE_LABELS = (
    "Relevant",
    "Partially relevant",
    "Irrelevant",
    "Unable to assess",
)

GROUNDING_LABELS = (
    "Supported",
    "Partially supported",
    "Unsupported",
    "Unable to assess",
)

HUMAN_REVIEW_DATASET_VERSION = "v2_open_kb_31_sources"

RELEVANCE_COLUMNS = (
    "review_id",
    "query_id",
    "query_text",
    "retrieved_passage_id",
    "source_title",
    "source_url",
    "retrieval_rank",
    "similarity_score",
    "passage_excerpt",
    "reviewer_relevance_label",
    "reviewer_comment",
    "reviewer_id",
    "review_timestamp",
)

GROUNDING_COLUMNS = (
    "review_id",
    "answer_id",
    "query",
    "generated_answer",
    "claim_index",
    "claim_text",
    "citation_id",
    "source_url",
    "human_support_label",
    "unsupported_claim_indicator",
    "reviewer_comments",
    "reviewer_id",
    "review_timestamp",
)

RELEVANCE_COLUMNS_V2 = (
    "review_id",
    "dataset_version",
    "generated_at",
    "kb_version",
    "query_id",
    "query_category",
    "target_class",
    "query_text",
    "source_id",
    "source_name",
    "retrieved_passage_id",
    "source_title",
    "source_url",
    "retrieval_rank",
    "similarity_score",
    "passage_excerpt",
    "reviewer_relevance_label",
    "reviewer_comment",
    "reviewer_id",
    "review_timestamp",
)

GROUNDING_COLUMNS_V2 = (
    "review_id",
    "dataset_version",
    "generated_at",
    "kb_version",
    "answer_id",
    "query_category",
    "target_class",
    "llm_model",
    "answer_status",
    "query",
    "generated_answer",
    "claim_index",
    "claim_text",
    "citation_id",
    "cited_source_ids",
    "cited_chunk_ids",
    "source_url",
    "cited_passage_excerpts",
    "human_support_label",
    "unsupported_claim_indicator",
    "reviewer_comments",
    "reviewer_id",
    "review_timestamp",
)

_TITLE_RE = re.compile(r"^Source title:\s*(.+)$", re.MULTILINE)
_URL_RE = re.compile(r"^Source URL:\s*(https?://\S+)$", re.MULTILINE)
_CITE_TAG_RE = re.compile(r"\[(S\d+)\]")
_ABBREV_SAFE_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bU\.S)(?<!\be\.g)(?<!\bi\.e)(?<!\bDr)(?<!\bvs)(?<!\bFig)(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])"
)


def load_source_registry_lookup(registry_csv_path: Path) -> dict[str, Any]:
    """Load canonical source_id, URL, and title mappings indexed by filename and source_id."""
    if not registry_csv_path.exists():
        return {"by_filename": {}, "known_source_ids": set(), "known_urls": set()}
    by_filename: dict[str, dict[str, Any]] = {}
    known_source_ids: set[str] = set()
    known_urls: set[str] = set()
    with registry_csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            sid = str(row.get("source_id") or "").strip()
            fname = str(row.get("local_filename") or "").strip()
            title = str(row.get("source_title") or "").strip()
            url = str(row.get("source_url") or "").strip()
            perm = str(row.get("permission_status") or "").strip()
            if sid:
                known_source_ids.add(sid)
            if url:
                known_urls.add(url)
            if fname:
                entry = by_filename.setdefault(
                    fname,
                    {
                        "source_ids": [],
                        "source_title": title or fname,
                        "source_url": url,
                        "permission_status": perm,
                    },
                )
                if sid and sid not in entry["source_ids"]:
                    entry["source_ids"].append(sid)
                if url and not entry["source_url"]:
                    entry["source_url"] = url
                if title and entry["source_title"] == fname:
                    entry["source_title"] = title
    for entry in by_filename.values():
        entry["source_id_str"] = "; ".join(entry["source_ids"])
    return {
        "by_filename": by_filename,
        "known_source_ids": known_source_ids,
        "known_urls": known_urls,
    }


def build_kb_version_tag(index_config: dict[str, Any], metadata: list[dict[str, Any]]) -> str:
    """Construct a deterministic human-readable identifier for the exact KB index snapshot."""
    unique_sources = {str(m.get("source_name") or "").strip() for m in metadata if m.get("source_name")}
    built_at = str(index_config.get("built_at") or index_config.get("created_at") or "unknown").strip()
    return f"{len(unique_sources)}sources_{len(metadata)}chunks|{built_at}"


def extract_answer_claims(answer_text: str) -> list[str]:
    """Split a generated MedAgent response into reviewable atomic claims cleanly."""
    cleaned = str(answer_text or "").replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    claims: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower().strip("*#: ")
        if low in {"answer", "reference", "references", "[answer]", "[reference]", "[references]", "sources"}:
            continue
        if re.fullmatch(r"(?:\[S\d+\]\s*[,;]?\s*)+", line):
            continue
        line = re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", line).strip()
        if not line:
            continue
        parts = [p.strip() for p in _ABBREV_SAFE_SENTENCE_SPLIT_RE.split(line) if p.strip()]
        for part in parts:
            if len(part) >= 4:
                claims.append(part)
    return claims


def normalize_label(value: str | None, allowed: tuple[str, ...]) -> str:
    """Validate and canonicalize a label string against an allowed taxonomy."""
    raw = (value or "").strip()
    if not raw:
        return ""
    lookup = {label.lower(): label for label in allowed}
    key = re.sub(r"\s+", " ", raw).lower()
    if key not in lookup:
        raise ValueError(f"Invalid label {value!r}; allowed values are: {', '.join(allowed)}")
    return lookup[key]


def extract_source_metadata_map(chunk_metadata_path: Path) -> dict[str, dict[str, str]]:
    """Build a mapping from source_name to title and URL using explicit fields or chunk headers."""
    if not chunk_metadata_path.exists():
        return {}
    chunks = json.loads(chunk_metadata_path.read_text(encoding="utf-8"))
    by_source: dict[str, dict[str, str]] = {}
    for chunk in chunks:
        source_name = str(chunk.get("source_name") or "").strip()
        text = str(chunk.get("text") or "")
        title_match = _TITLE_RE.search(text)
        url_match = _URL_RE.search(text)
        entry = by_source.setdefault(source_name, {"source_title": source_name, "source_url": ""})
        explicit_title = str(chunk.get("source_title") or "").strip()
        explicit_url = str(chunk.get("source_url") or "").strip()
        if title_match:
            entry["source_title"] = title_match.group(1).strip()
        elif explicit_title and entry["source_title"] == source_name:
            entry["source_title"] = explicit_title
        if url_match:
            entry["source_url"] = url_match.group(1).strip()
        elif explicit_url and not entry["source_url"]:
            entry["source_url"] = explicit_url
    return by_source


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv_rows(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})


def build_relevance_review_dataset(
    retrieval_csv_path: Path,
    manual_review_csv_path: Path,
    chunk_metadata_path: Path,
    out_csv_path: Path,
    template_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Export retrieval review template & dataset without filling human labels."""
    retrieval_rows = _read_csv_rows(retrieval_csv_path)
    manual_rows = _read_csv_rows(manual_review_csv_path) if manual_review_csv_path.exists() else []
    source_meta = extract_source_metadata_map(chunk_metadata_path)

    preview_lookup: dict[tuple[str, str, str], str] = {}
    for mrow in manual_rows:
        key = (
            str(mrow.get("question_id") or "").strip(),
            str(mrow.get("chunk_id") or "").strip(),
            str(mrow.get("rank") or "").strip(),
        )
        preview_lookup[key] = str(mrow.get("chunk_text_preview") or "").strip()

    export_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(retrieval_rows, start=1):
        qid = str(row.get("question_id") or "").strip()
        chunk_id = str(row.get("chunk_id") or "").strip()
        rank = str(row.get("rank") or "").strip()
        source_name = str(row.get("source_name") or "").strip()
        text = str(row.get("text") or "")

        meta = source_meta.get(source_name, {})
        title_match = _TITLE_RE.search(text)
        url_match = _URL_RE.search(text)
        source_title = (
            title_match.group(1).strip() if title_match else meta.get("source_title", source_name)
        )
        source_url = url_match.group(1).strip() if url_match else meta.get("source_url", "")

        excerpt = preview_lookup.get((qid, chunk_id, rank)) or re.sub(r"\s+", " ", text).strip()[:320]
        export_rows.append(
            {
                "review_id": f"REL-{idx:04d}",
                "query_id": qid,
                "query_text": str(row.get("question") or "").strip(),
                "retrieved_passage_id": chunk_id,
                "source_title": source_title,
                "source_url": source_url,
                "retrieval_rank": int(rank) if rank.isdigit() else rank,
                "similarity_score": round(float(row["similarity"]), 6) if row.get("similarity") else "",
                "passage_excerpt": excerpt,
                # Strictly empty: must only be filled by human reviewers.
                "reviewer_relevance_label": "",
                "reviewer_comment": "",
                "reviewer_id": "",
                "review_timestamp": "",
            }
        )

    if template_csv_path is not None:
        _write_csv_rows(template_csv_path, RELEVANCE_COLUMNS, [])
    _write_csv_rows(out_csv_path, RELEVANCE_COLUMNS, export_rows)
    return {
        "rows_exported": len(export_rows),
        "unique_queries": len({r["query_id"] for r in export_rows}),
        "out_csv": str(out_csv_path),
        "template_csv": str(template_csv_path) if template_csv_path else None,
    }


def build_grounding_review_dataset(
    grounding_csv_path: Path,
    answer_results_json_path: Path,
    out_csv_path: Path,
    template_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Export answer grounding review template & dataset without filling human labels."""
    grounding_rows = _read_csv_rows(grounding_csv_path)
    answers_list = json.loads(answer_results_json_path.read_text(encoding="utf-8"))
    answers_by_qid = {str(item.get("question_id") or "").strip(): item for item in answers_list}

    export_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(grounding_rows, start=1):
        qid = str(row.get("question_id") or "").strip()
        ans_obj = answers_by_qid.get(qid, {})
        sources_map = ans_obj.get("sources") or {}

        raw_cites = str(row.get("cited_ids_on_claim") or "").strip()
        cite_ids = [c.strip() for c in raw_cites.split(",") if c.strip()]
        urls: list[str] = []
        for cid in cite_ids:
            src_info = sources_map.get(cid)
            if isinstance(src_info, dict) and src_info.get("source_url"):
                url = str(src_info["source_url"]).strip()
                if url and url not in urls:
                    urls.append(url)

        export_rows.append(
            {
                "review_id": f"GRD-{idx:04d}",
                "answer_id": qid,
                "query": str(ans_obj.get("query") or "").strip(),
                "generated_answer": str(ans_obj.get("answer") or "").strip(),
                "claim_index": str(row.get("claim_index") or "").strip(),
                "claim_text": str(row.get("claim_text") or "").strip(),
                "citation_id": ", ".join(cite_ids),
                "source_url": "; ".join(urls),
                # Strictly empty: must only be filled by human reviewers.
                "human_support_label": "",
                "unsupported_claim_indicator": "",
                "reviewer_comments": "",
                "reviewer_id": "",
                "review_timestamp": "",
            }
        )

    if template_csv_path is not None:
        _write_csv_rows(template_csv_path, GROUNDING_COLUMNS, [])
    _write_csv_rows(out_csv_path, GROUNDING_COLUMNS, export_rows)
    return {
        "rows_exported": len(export_rows),
        "unique_answers": len({r["answer_id"] for r in export_rows}),
        "out_csv": str(out_csv_path),
        "template_csv": str(template_csv_path) if template_csv_path else None,
    }


def _load_eval_queries(queries_json_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(queries_json_path.read_text(encoding="utf-8"))
    queries = payload.get("queries") if isinstance(payload, dict) else payload
    if not isinstance(queries, list) or not queries:
        raise ValueError(f"Expected non-empty query list in {queries_json_path}")
    seen_qids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for item in queries:
        qid = str(item.get("query_id") or "").strip()
        qtext = str(item.get("query") or "").strip()
        if not qid or not qtext:
            raise ValueError(f"Invalid query entry missing query_id or query: {item}")
        if qid in seen_qids:
            raise ValueError(f"Duplicate query_id detected in query suite: {qid}")
        seen_qids.add(qid)
        normalized.append(
            {
                "query_id": qid,
                "category": str(item.get("category") or "general").strip(),
                "target_class": str(item.get("target_class") or "NONE").strip(),
                "expected_scope": str(item.get("expected_scope") or "in_scope").strip(),
                "query": qtext,
            }
        )
    return normalized


def build_v2_relevance_review_dataset(
    queries_json_path: Path,
    index_dir: Path,
    registry_csv_path: Path,
    out_csv_path: Path,
    template_csv_path: Path | None = None,
    snapshot_json_path: Path | None = None,
    top_k: int = 5,
    retriever: Any | None = None,
    dataset_version: str = HUMAN_REVIEW_DATASET_VERSION,
) -> dict[str, Any]:
    """Retrieve passages across the active KB and export a traceability-verified v2 relevance review CSV."""
    queries = _load_eval_queries(queries_json_path)
    meta_path = index_dir / "medical_chunk_metadata.json"
    cfg_path = index_dir / "index_config.json"
    chunk_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    index_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    kb_version = build_kb_version_tag(index_config, chunk_metadata)

    reg_lookup = load_source_registry_lookup(registry_csv_path)
    by_filename = reg_lookup["by_filename"]
    known_chunk_ids = {str(m.get("chunk_id") or "").strip() for m in chunk_metadata if m.get("chunk_id")}
    known_source_names = {str(m.get("source_name") or "").strip() for m in chunk_metadata if m.get("source_name")}
    known_source_ids = reg_lookup["known_source_ids"]
    source_meta_fallback = extract_source_metadata_map(meta_path)

    if retriever is None:
        from app.config import Settings
        from app.services.retriever import MedicalKnowledgeRetriever

        settings = Settings(project_root=index_dir.parents[1])
        object.__setattr__(settings, "embeddings_path", index_dir / "medical_embeddings.npy")
        object.__setattr__(settings, "chunk_metadata_path", meta_path)
        object.__setattr__(settings, "index_config_path", cfg_path)
        retriever = MedicalKnowledgeRetriever(settings=settings)

    generated_at = datetime.now(timezone.utc).isoformat()
    export_rows: list[dict[str, Any]] = []
    snapshot_queries: list[dict[str, Any]] = []
    unique_sources_hit: set[str] = set()
    unique_chunks_hit: set[str] = set()
    review_counter = 0

    for qitem in queries:
        chunks = retriever.retrieve(qitem["query"], top_k=top_k)
        enriched_chunks: list[dict[str, Any]] = []
        for rank_idx, ch in enumerate(chunks, start=1):
            review_counter += 1
            sname = str(ch.get("source_name") or "").strip()
            cid = str(ch.get("chunk_id") or "").strip()
            reg_info = by_filename.get(sname, {})
            meta_info = source_meta_fallback.get(sname, {})

            source_id_str = reg_info.get("source_id_str", "")
            source_title = reg_info.get("source_title") or meta_info.get("source_title") or sname
            source_url = str(ch.get("source_url") or reg_info.get("source_url") or meta_info.get("source_url") or "").strip()
            excerpt = re.sub(r"\s+", " ", str(ch.get("text") or "")).strip()[:1200]
            rank_val = int(ch.get("rank", rank_idx))
            sim_val = round(float(ch.get("similarity", 0.0)), 6)

            if sname:
                unique_sources_hit.add(sname)
            if cid:
                unique_chunks_hit.add(cid)

            enriched = dict(ch)
            enriched["rank"] = rank_val
            enriched["source_id"] = source_id_str
            enriched["source_title"] = source_title
            enriched["source_url"] = source_url
            enriched_chunks.append(enriched)

            export_rows.append(
                {
                    "review_id": f"REL2-{review_counter:04d}",
                    "dataset_version": dataset_version,
                    "generated_at": generated_at,
                    "kb_version": kb_version,
                    "query_id": qitem["query_id"],
                    "query_category": qitem["category"],
                    "target_class": qitem["target_class"],
                    "query_text": qitem["query"],
                    "source_id": source_id_str,
                    "source_name": sname,
                    "retrieved_passage_id": cid,
                    "source_title": source_title,
                    "source_url": source_url,
                    "retrieval_rank": rank_val,
                    "similarity_score": sim_val,
                    "passage_excerpt": excerpt,
                    # Strictly blank: never auto-filled or inferred.
                    "reviewer_relevance_label": "",
                    "reviewer_comment": "",
                    "reviewer_id": "",
                    "review_timestamp": "",
                }
            )

        snapshot_queries.append({**qitem, "retrieved_chunks": enriched_chunks})

    if template_csv_path is not None:
        _write_csv_rows(template_csv_path, RELEVANCE_COLUMNS_V2, [])
    _write_csv_rows(out_csv_path, RELEVANCE_COLUMNS_V2, export_rows)

    str_rows = [{k: str(v) for k, v in row.items()} for row in export_rows]
    validation_check = compute_relevance_metrics(
        str_rows,
        strict_validation=True,
        known_chunk_ids=known_chunk_ids,
        known_source_names=known_source_names,
        known_source_ids=known_source_ids if known_source_ids else None,
        require_traceable_urls=True,
    )

    if snapshot_json_path is not None:
        snapshot_json_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_payload = {
            "dataset_version": dataset_version,
            "generated_at": generated_at,
            "kb_version": kb_version,
            "top_k": top_k,
            "queries": snapshot_queries,
        }
        snapshot_json_path.write_text(json.dumps(snapshot_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "dataset_generation": "complete",
        "schema_validation": "passed",
        "human_review_status": validation_check["status"],
        "human_metrics_status": "unavailable_pending_human_labels",
        "dataset_version": dataset_version,
        "generated_at": generated_at,
        "kb_version": kb_version,
        "rows_exported": len(export_rows),
        "unique_queries": len(queries),
        "unique_sources_retrieved": len(unique_sources_hit),
        "unique_chunks_retrieved": len(unique_chunks_hit),
        "total_kb_sources": len(known_source_names),
        "total_kb_chunks": len(known_chunk_ids),
        "sources_list": sorted(unique_sources_hit),
        "out_csv": str(out_csv_path),
        "template_csv": str(template_csv_path) if template_csv_path else None,
        "snapshot_json": str(snapshot_json_path) if snapshot_json_path else None,
    }


def build_v2_grounding_review_dataset(
    queries_json_path: Path,
    index_dir: Path,
    registry_csv_path: Path,
    out_csv_path: Path,
    template_csv_path: Path | None = None,
    answers_json_path: Path | None = None,
    snapshot_json_path: Path | None = None,
    top_k: int = 5,
    retriever: Any | None = None,
    answer_generator: Any | None = None,
    allow_offline_fallback: bool = False,
    dataset_version: str = HUMAN_REVIEW_DATASET_VERSION,
) -> dict[str, Any]:
    """Generate live MedAgent RAG answers and export a traceability-verified v2 grounding review CSV."""
    meta_path = index_dir / "medical_chunk_metadata.json"
    cfg_path = index_dir / "index_config.json"
    chunk_metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    index_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    kb_version = build_kb_version_tag(index_config, chunk_metadata)

    reg_lookup = load_source_registry_lookup(registry_csv_path)
    by_filename = reg_lookup["by_filename"]
    known_chunk_ids = {str(m.get("chunk_id") or "").strip() for m in chunk_metadata if m.get("chunk_id")}
    known_source_names = {str(m.get("source_name") or "").strip() for m in chunk_metadata if m.get("source_name")}
    known_source_ids = reg_lookup["known_source_ids"]
    chunk_by_id = {str(m.get("chunk_id") or "").strip(): m for m in chunk_metadata if m.get("chunk_id")}

    snapshot_map: dict[str, dict[str, Any]] = {}
    if snapshot_json_path is not None and snapshot_json_path.is_file():
        snap = json.loads(snapshot_json_path.read_text(encoding="utf-8"))
        if snap.get("kb_version") == kb_version:
            snapshot_map = {q["query_id"]: q for q in snap.get("queries", []) if q.get("query_id")}

    queries = _load_eval_queries(queries_json_path)

    if not snapshot_map and retriever is None:
        from app.config import Settings
        from app.services.retriever import MedicalKnowledgeRetriever

        settings = Settings(project_root=index_dir.parents[1])
        object.__setattr__(settings, "embeddings_path", index_dir / "medical_embeddings.npy")
        object.__setattr__(settings, "chunk_metadata_path", meta_path)
        object.__setattr__(settings, "index_config_path", cfg_path)
        retriever = MedicalKnowledgeRetriever(settings=settings)

    if answer_generator is None:
        from app.config import get_settings
        from app.services.answer_generator import GroundedAnswerGenerator

        answer_generator = GroundedAnswerGenerator(settings=get_settings())

    generated_at = datetime.now(timezone.utc).isoformat()
    export_rows: list[dict[str, Any]] = []
    answer_records: list[dict[str, Any]] = []
    cited_chunk_set: set[str] = set()
    status_counts: Counter[str] = Counter()
    review_counter = 0

    for qitem in queries:
        qid = qitem["query_id"]
        if qid in snapshot_map:
            evidence = snapshot_map[qid].get("retrieved_chunks", [])
        else:
            evidence = retriever.retrieve(qitem["query"], top_k=top_k)

        gen = answer_generator.generate_answer(
            query=qitem["query"],
            evidence=evidence,
            allow_offline_fallback=allow_offline_fallback,
            apply_topic_gate=True,
        )
        ans_text = str(gen.get("answer") or "").strip()
        ans_status = str(gen.get("status") or "unknown").strip()
        status_counts[ans_status] += 1
        llm_model = str(gen.get("model") or "")
        sources_map = gen.get("sources") or {}

        claims = extract_answer_claims(ans_text)
        if not claims:
            claims = [ans_text]

        for c_idx, claim in enumerate(claims, start=1):
            review_counter += 1
            cite_ids = sorted(set(_CITE_TAG_RE.findall(claim)))
            urls: list[str] = []
            c_source_ids: list[str] = []
            c_chunk_ids: list[str] = []
            excerpts: list[str] = []

            for cid_tag in cite_ids:
                src_info = sources_map.get(cid_tag)
                if not isinstance(src_info, dict):
                    continue
                ch_id = str(src_info.get("chunk_id") or "").strip()
                sname = str(src_info.get("source_name") or "").strip()
                url = str(src_info.get("source_url") or chunk_by_id.get(ch_id, {}).get("source_url") or "").strip()
                txt = re.sub(r"\s+", " ", str(src_info.get("text") or "")).strip()[:400]
                reg_info = by_filename.get(sname, {})
                for sid_tok in reg_info.get("source_ids", []):
                    if sid_tok not in c_source_ids:
                        c_source_ids.append(sid_tok)
                if ch_id and ch_id not in c_chunk_ids:
                    c_chunk_ids.append(ch_id)
                    cited_chunk_set.add(ch_id)
                if url and url not in urls:
                    urls.append(url)
                if txt:
                    excerpts.append(f"[{cid_tag}] {txt}")

            export_rows.append(
                {
                    "review_id": f"GRD2-{review_counter:04d}",
                    "dataset_version": dataset_version,
                    "generated_at": generated_at,
                    "kb_version": kb_version,
                    "answer_id": qid,
                    "query_category": qitem["category"],
                    "target_class": qitem["target_class"],
                    "llm_model": llm_model,
                    "answer_status": ans_status,
                    "query": qitem["query"],
                    "generated_answer": ans_text,
                    "claim_index": c_idx,
                    "claim_text": claim,
                    "citation_id": ", ".join(cite_ids),
                    "cited_source_ids": "; ".join(c_source_ids),
                    "cited_chunk_ids": "; ".join(c_chunk_ids),
                    "source_url": "; ".join(urls),
                    "cited_passage_excerpts": " | ".join(excerpts),
                    # Strictly blank: never auto-filled or inferred.
                    "human_support_label": "",
                    "unsupported_claim_indicator": "",
                    "reviewer_comments": "",
                    "reviewer_id": "",
                    "review_timestamp": "",
                }
            )

        answer_records.append(
            {
                "query_id": qid,
                "category": qitem["category"],
                "target_class": qitem["target_class"],
                "expected_scope": qitem["expected_scope"],
                "kb_version": kb_version,
                **gen,
            }
        )

    if answers_json_path is not None:
        answers_json_path.parent.mkdir(parents=True, exist_ok=True)
        answers_json_path.write_text(
            json.dumps(
                {
                    "dataset_version": dataset_version,
                    "generated_at": generated_at,
                    "kb_version": kb_version,
                    "total_queries": len(answer_records),
                    "status_counts": dict(status_counts),
                    "answers": answer_records,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    if template_csv_path is not None:
        _write_csv_rows(template_csv_path, GROUNDING_COLUMNS_V2, [])
    _write_csv_rows(out_csv_path, GROUNDING_COLUMNS_V2, export_rows)

    str_rows = [{k: str(v) for k, v in row.items()} for row in export_rows]
    validation_check = compute_grounding_metrics(
        str_rows,
        strict_validation=True,
        known_chunk_ids=known_chunk_ids,
        known_source_ids=known_source_ids if known_source_ids else None,
        require_traceable_urls=True,
    )

    return {
        "dataset_generation": "complete",
        "schema_validation": "passed",
        "human_review_status": validation_check["status"],
        "human_metrics_status": "unavailable_pending_human_labels",
        "dataset_version": dataset_version,
        "generated_at": generated_at,
        "kb_version": kb_version,
        "rows_exported": len(export_rows),
        "unique_answers": len(answer_records),
        "answer_status_counts": dict(status_counts),
        "unique_cited_chunks": len(cited_chunk_set),
        "out_csv": str(out_csv_path),
        "template_csv": str(template_csv_path) if template_csv_path else None,
        "answers_json": str(answers_json_path) if answers_json_path else None,
    }


def _compute_inter_reviewer_agreement(
    item_reviewer_labels: dict[tuple[str, ...], dict[str, str]],
) -> dict[str, Any]:
    """Compute pairwise percent agreement and Cohen's kappa for multi-reviewer items."""
    multi_items = {k: v for k, v in item_reviewer_labels.items() if len(v) >= 2}
    if not multi_items:
        return {
            "status": "not_applicable_single_or_no_reviewer",
            "shared_items_count": 0,
            "reviewer_pair_count": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
        }

    pair_records: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for labels_by_rev in multi_items.values():
        for rev_a, rev_b in combinations(sorted(labels_by_rev.keys()), 2):
            pair_records[(rev_a, rev_b)].append((labels_by_rev[rev_a], labels_by_rev[rev_b]))

    all_pairs_agree = 0
    all_pairs_total = 0
    kappas: dict[str, float | None] = {}
    for (rev_a, rev_b), pairs in pair_records.items():
        n = len(pairs)
        agree = sum(1 for a, b in pairs if a == b)
        all_pairs_agree += agree
        all_pairs_total += n
        po = agree / n
        counts_a = Counter(a for a, _ in pairs)
        counts_b = Counter(b for _, b in pairs)
        categories = set(counts_a.keys()) | set(counts_b.keys())
        pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
        if abs(1.0 - pe) < 1e-12:
            kappa = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
        else:
            kappa = (po - pe) / (1.0 - pe)
        kappas[f"{rev_a}__vs__{rev_b}"] = round(float(kappa), 4)

    disagreements = [
        {
            "item_key": " | ".join(k),
            "labels_by_reviewer": dict(sorted(labels_by_rev.items())),
        }
        for k, labels_by_rev in sorted(multi_items.items())
        if len(set(labels_by_rev.values())) > 1
    ]

    mean_kappa = (
        round(sum(v for v in kappas.values() if v is not None) / len(kappas), 4)
        if kappas
        else None
    )
    return {
        "status": "computed",
        "shared_items_count": len(multi_items),
        "reviewer_pair_count": len(pair_records),
        "percent_agreement": round(all_pairs_agree / all_pairs_total, 4) if all_pairs_total else None,
        "cohens_kappa": mean_kappa,
        "pairwise_cohens_kappa": kappas,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }


def _build_by_query_rank(
    item_reviewer_labels: dict[tuple[str, ...], dict[str, str]],
) -> dict[str, dict[int, list[str]]]:
    by_query_rank: dict[str, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    for (qid, _pid, rank_str), rev_map in item_reviewer_labels.items():
        if rank_str.isdigit() and int(rank_str) > 0:
            by_query_rank[qid][int(rank_str)].extend(rev_map.values())
    return by_query_rank


def compute_relevance_metrics(
    rows: list[dict[str, str]],
    strict_validation: bool = False,
    known_chunk_ids: set[str] | None = None,
    known_source_names: set[str] | None = None,
    known_source_ids: set[str] | None = None,
    require_traceable_urls: bool = False,
) -> dict[str, Any]:
    """Compute human relevance and Precision@K metrics strictly from human labels."""
    if strict_validation and rows:
        header_keys = set(rows[0].keys())
        required_cols = {"query_id", "retrieved_passage_id", "retrieval_rank", "reviewer_relevance_label"}
        missing_cols = sorted(required_cols - header_keys)
        if missing_cols:
            raise ValueError(f"Relevance CSV missing required columns: {missing_cols}")

    label_counts = {label: 0 for label in RELEVANCE_LABELS}
    reviewed_rows = 0
    item_reviewer_labels: dict[tuple[str, ...], dict[str, str]] = defaultdict(dict)
    duplicate_entries: list[dict[str, Any]] = []
    missing_identifiers: list[dict[str, Any]] = []
    missing_reviewer_ids: list[dict[str, Any]] = []
    invalid_source_references: list[dict[str, Any]] = []
    seen_review_ids: set[str] = set()
    seen_unreviewed_pairs: set[tuple[str, str]] = set()
    seen_unreviewed_ranks: set[tuple[str, int]] = set()

    unique_pairs: set[tuple[str, str, int]] = set()
    unique_queries: set[str] = set()
    unique_sources: set[str] = set()
    dataset_versions: set[str] = set()
    kb_versions: set[str] = set()

    for idx, row in enumerate(rows):
        row_num = idx + 1
        review_id = str(row.get("review_id") or "").strip()
        qid = str(row.get("query_id") or "").strip()
        pid = str(row.get("retrieved_passage_id") or "").strip()
        rank_raw = str(row.get("retrieval_rank") or "").strip()
        rank = int(rank_raw) if rank_raw.isdigit() else 0
        raw_rev_id = str(row.get("reviewer_id") or "").strip()

        if str(row.get("dataset_version") or "").strip():
            dataset_versions.add(str(row["dataset_version"]).strip())
        if str(row.get("kb_version") or "").strip():
            kb_versions.add(str(row["kb_version"]).strip())
        sname = str(row.get("source_name") or row.get("source_title") or "").strip()
        if sname:
            unique_sources.add(sname)

        label = normalize_label(row.get("reviewer_relevance_label"), RELEVANCE_LABELS)

        if not qid or not pid or rank <= 0:
            missing_identifiers.append(
                {"row": row_num, "review_id": review_id, "query_id": qid, "retrieved_passage_id": pid, "retrieval_rank": rank_raw}
            )
        if review_id:
            if review_id in seen_review_ids and not raw_rev_id:
                duplicate_entries.append({"row": row_num, "review_id": review_id, "reason": "duplicate_review_id_without_reviewer"})
            seen_review_ids.add(review_id)

        if qid and pid and not label and not raw_rev_id:
            if (qid, pid) in seen_unreviewed_pairs:
                duplicate_entries.append(
                    {"row": row_num, "review_id": review_id, "item_key": f"{qid}|{pid}", "reason": "duplicate_unreviewed_query_passage_pair"}
                )
            seen_unreviewed_pairs.add((qid, pid))
            if rank > 0:
                if (qid, rank) in seen_unreviewed_ranks:
                    duplicate_entries.append(
                        {"row": row_num, "review_id": review_id, "item_key": f"{qid}|rank={rank}", "reason": "duplicate_unreviewed_query_rank"}
                    )
                seen_unreviewed_ranks.add((qid, rank))

        # Source reference & traceability validation
        src_url = str(row.get("source_url") or "").strip()
        if (require_traceable_urls or "source_url" in row) and not src_url.startswith(("http://", "https://")):
            invalid_source_references.append(
                {"row": row_num, "review_id": review_id, "query_id": qid, "reason": "missing_or_invalid_source_url", "value": src_url}
            )
        if known_chunk_ids is not None and pid and pid not in known_chunk_ids:
            invalid_source_references.append(
                {"row": row_num, "review_id": review_id, "query_id": qid, "reason": "unknown_chunk_id", "value": pid}
            )
        if known_source_names is not None and "source_name" in row:
            row_sname = str(row.get("source_name") or "").strip()
            if not row_sname or row_sname not in known_source_names:
                invalid_source_references.append(
                    {"row": row_num, "review_id": review_id, "query_id": qid, "reason": "unknown_source_name", "value": row_sname}
                )
        if known_source_ids is not None and "source_id" in row:
            raw_sids = str(row.get("source_id") or "").strip()
            tokens = [t.strip() for t in re.split(r"[;,]", raw_sids) if t.strip()]
            unknown_sids = [t for t in tokens if t not in known_source_ids]
            if not tokens or unknown_sids:
                invalid_source_references.append(
                    {"row": row_num, "review_id": review_id, "query_id": qid, "reason": "unknown_or_missing_source_id", "value": raw_sids}
                )

        if qid:
            unique_queries.add(qid)
        if qid and pid:
            unique_pairs.add((qid, pid, rank))

        if not label:
            continue

        if not raw_rev_id:
            missing_reviewer_ids.append({"row": row_num, "review_id": review_id, "query_id": qid, "retrieved_passage_id": pid})
        rev_id = raw_rev_id or f"anonymous_{idx}"
        item_key = (qid, pid, str(rank))

        if rev_id in item_reviewer_labels[item_key]:
            duplicate_entries.append(
                {
                    "row": row_num,
                    "review_id": review_id,
                    "item_key": f"{qid}|{pid}|rank={rank}",
                    "reviewer_id": rev_id,
                    "reason": "duplicate_same_reviewer_on_item",
                }
            )
            continue

        reviewed_rows += 1
        label_counts[label] += 1
        item_reviewer_labels[item_key][rev_id] = label

    validation_summary = {
        "duplicate_entries": duplicate_entries,
        "missing_identifiers": missing_identifiers,
        "missing_reviewer_ids_on_labeled_rows": missing_reviewer_ids,
        "invalid_source_references": invalid_source_references,
        "total_issues": (
            len(duplicate_entries)
            + len(missing_identifiers)
            + len(missing_reviewer_ids)
            + len(invalid_source_references)
        ),
    }
    if strict_validation and validation_summary["total_issues"] > 0:
        raise ValueError(f"Relevance validation failed: {validation_summary}")

    by_query_rank = _build_by_query_rank(item_reviewer_labels)
    total_rows = len(rows)
    if reviewed_rows == 0:
        return {
            "status": "pending_human_review",
            "total_records": total_rows,
            "unique_query_passage_pairs": len(unique_pairs),
            "unique_queries": len(unique_queries),
            "unique_sources": len(unique_sources),
            "dataset_versions": sorted(dataset_versions),
            "kb_versions": sorted(kb_versions),
            "reviewed_records": 0,
            "reviewed_unique_pairs": 0,
            "pending_records": len(unique_pairs) or total_rows,
            "label_counts": label_counts,
            "assessable_denominator": 0,
            "relevant_proportion_strict": None,
            "relevant_or_partial_proportion": None,
            "precision_at_k": {"P@1": None, "P@3": None, "P@5": None},
            "precision_at_k_denominators": {"P@1": 0, "P@3": 0, "P@5": 0},
            "inter_reviewer_agreement": {
                "status": "pending_human_review",
                "shared_items_count": 0,
                "reviewer_pair_count": 0,
                "percent_agreement": None,
                "cohens_kappa": None,
                "disagreement_count": 0,
                "disagreements": [],
            },
            "validation": validation_summary,
        }

    assessable = (
        label_counts["Relevant"]
        + label_counts["Partially relevant"]
        + label_counts["Irrelevant"]
    )
    rel_strict = round(label_counts["Relevant"] / assessable, 4) if assessable else None
    rel_lenient = (
        round((label_counts["Relevant"] + label_counts["Partially relevant"]) / assessable, 4)
        if assessable
        else None
    )

    p_at_k: dict[str, float | None] = {}
    p_at_k_lenient: dict[str, float | None] = {}
    p_denoms: dict[str, int] = {}
    for k in (1, 3, 5):
        query_precisions_strict: list[float] = []
        query_precisions_lenient: list[float] = []
        for qid, rank_dict in by_query_rank.items():
            ranks_present = [r for r in range(1, k + 1) if r in rank_dict]
            if len(ranks_present) < k:
                continue
            strict_hits = 0.0
            lenient_hits = 0.0
            assessable_ranks = 0
            for r in ranks_present:
                labels = [lbl for lbl in rank_dict[r] if lbl != "Unable to assess"]
                if not labels:
                    continue
                assessable_ranks += 1
                strict_hits += sum(1 for lbl in labels if lbl == "Relevant") / len(labels)
                lenient_hits += (
                    sum(1 for lbl in labels if lbl in ("Relevant", "Partially relevant"))
                    / len(labels)
                )
            if assessable_ranks == k:
                query_precisions_strict.append(strict_hits / k)
                query_precisions_lenient.append(lenient_hits / k)
        key = f"P@{k}"
        p_denoms[key] = len(query_precisions_strict)
        p_at_k[key] = (
            round(sum(query_precisions_strict) / len(query_precisions_strict), 4)
            if query_precisions_strict
            else None
        )
        p_at_k_lenient[key] = (
            round(sum(query_precisions_lenient) / len(query_precisions_lenient), 4)
            if query_precisions_lenient
            else None
        )

    agreement = _compute_inter_reviewer_agreement(item_reviewer_labels)
    reviewed_unique_count = len(item_reviewer_labels)
    pending_count = max(0, len(unique_pairs) - reviewed_unique_count)
    status = "completed" if pending_count == 0 and len(unique_pairs) > 0 else "partial_human_review"
    return {
        "status": status,
        "total_records": total_rows,
        "unique_query_passage_pairs": len(unique_pairs),
        "unique_queries": len(unique_queries),
        "unique_sources": len(unique_sources),
        "dataset_versions": sorted(dataset_versions),
        "kb_versions": sorted(kb_versions),
        "reviewed_records": reviewed_rows,
        "reviewed_unique_pairs": reviewed_unique_count,
        "pending_records": pending_count,
        "label_counts": label_counts,
        "assessable_denominator": assessable,
        "relevant_proportion_strict": rel_strict,
        "relevant_or_partial_proportion": rel_lenient,
        "precision_at_k": p_at_k,
        "precision_at_k_including_partial": p_at_k_lenient,
        "precision_at_k_denominators": p_denoms,
        "inter_reviewer_agreement": agreement,
        "validation": validation_summary,
    }


def compute_grounding_metrics(
    rows: list[dict[str, str]],
    strict_validation: bool = False,
    known_chunk_ids: set[str] | None = None,
    known_source_ids: set[str] | None = None,
    require_traceable_urls: bool = False,
) -> dict[str, Any]:
    """Compute human answer-grounding and unsupported-claim metrics."""
    if strict_validation and rows:
        header_keys = set(rows[0].keys())
        required_cols = {"answer_id", "claim_text", "human_support_label"}
        missing_cols = sorted(required_cols - header_keys)
        if missing_cols:
            raise ValueError(f"Grounding CSV missing required columns: {missing_cols}")

    label_counts = {label: 0 for label in GROUNDING_LABELS}
    reviewed_rows = 0
    indicator_mismatch_count = 0
    inconsistent_annotations: list[dict[str, Any]] = []
    duplicate_entries: list[dict[str, Any]] = []
    missing_identifiers: list[dict[str, Any]] = []
    missing_reviewer_ids: list[dict[str, Any]] = []
    invalid_source_references: list[dict[str, Any]] = []
    item_reviewer_labels: dict[tuple[str, ...], dict[str, str]] = defaultdict(dict)
    unique_claims: set[tuple[str, str, str]] = set()
    unique_answers: set[str] = set()
    dataset_versions: set[str] = set()
    kb_versions: set[str] = set()
    seen_review_ids: set[str] = set()
    seen_unreviewed_claims: set[tuple[str, str, str]] = set()

    for idx, row in enumerate(rows):
        row_num = idx + 1
        review_id = str(row.get("review_id") or "").strip()
        aid = str(row.get("answer_id") or "").strip()
        cidx = str(row.get("claim_index") or idx).strip()
        ctext = str(row.get("claim_text") or "").strip()
        raw_rev_id = str(row.get("reviewer_id") or "").strip()

        if str(row.get("dataset_version") or "").strip():
            dataset_versions.add(str(row["dataset_version"]).strip())
        if str(row.get("kb_version") or "").strip():
            kb_versions.add(str(row["kb_version"]).strip())

        label = normalize_label(row.get("human_support_label"), GROUNDING_LABELS)

        if not aid or not ctext:
            missing_identifiers.append(
                {"row": row_num, "review_id": review_id, "answer_id": aid, "claim_index": cidx}
            )
        if review_id:
            if review_id in seen_review_ids and not raw_rev_id:
                duplicate_entries.append({"row": row_num, "review_id": review_id, "reason": "duplicate_review_id_without_reviewer"})
            seen_review_ids.add(review_id)

        if aid and ctext and not label and not raw_rev_id:
            ukey = (aid, cidx, ctext)
            if ukey in seen_unreviewed_claims:
                duplicate_entries.append(
                    {"row": row_num, "review_id": review_id, "item_key": f"{aid}|claim={cidx}", "reason": "duplicate_unreviewed_claim"}
                )
            seen_unreviewed_claims.add(ukey)

        # Validate cited source references when citations appear
        cite_str = str(row.get("citation_id") or "").strip()
        if cite_str:
            src_url = str(row.get("source_url") or "").strip()
            if (require_traceable_urls or "source_url" in row) and "http" not in src_url:
                invalid_source_references.append(
                    {"row": row_num, "review_id": review_id, "answer_id": aid, "reason": "cited_claim_missing_source_url", "citation_id": cite_str}
                )
            if known_chunk_ids is not None and "cited_chunk_ids" in row:
                raw_chunks = [c.strip() for c in str(row.get("cited_chunk_ids") or "").split(";") if c.strip()]
                unknown_chunks = [c for c in raw_chunks if c not in known_chunk_ids]
                if not raw_chunks or unknown_chunks:
                    invalid_source_references.append(
                        {"row": row_num, "review_id": review_id, "answer_id": aid, "reason": "unknown_or_missing_cited_chunk_ids", "value": str(row.get("cited_chunk_ids") or "")}
                    )
            if known_source_ids is not None and "cited_source_ids" in row:
                raw_sids = [s.strip() for s in re.split(r"[;,]", str(row.get("cited_source_ids") or "")) if s.strip()]
                unknown_sids = [s for s in raw_sids if s not in known_source_ids]
                if not raw_sids or unknown_sids:
                    invalid_source_references.append(
                        {"row": row_num, "review_id": review_id, "answer_id": aid, "reason": "unknown_or_missing_cited_source_ids", "value": str(row.get("cited_source_ids") or "")}
                    )

        if aid:
            unique_answers.add(aid)
        if aid and ctext:
            unique_claims.add((aid, cidx, ctext))

        if not label:
            continue

        raw_ind = str(row.get("unsupported_claim_indicator") or "").strip().lower()
        if raw_ind:
            if raw_ind in {"true", "yes", "1", "false", "no", "0"}:
                ind_bool = raw_ind in {"true", "yes", "1"}
                if ind_bool != (label == "Unsupported"):
                    indicator_mismatch_count += 1
                    inconsistent_annotations.append(
                        {
                            "row": row_num,
                            "review_id": review_id,
                            "answer_id": aid,
                            "human_support_label": label,
                            "unsupported_claim_indicator": raw_ind,
                            "reason": "indicator_contradicts_support_label",
                        }
                    )
            else:
                inconsistent_annotations.append(
                    {
                        "row": row_num,
                        "review_id": review_id,
                        "answer_id": aid,
                        "human_support_label": label,
                        "unsupported_claim_indicator": raw_ind,
                        "reason": "malformed_indicator_value",
                    }
                )

        if not raw_rev_id:
            missing_reviewer_ids.append({"row": row_num, "review_id": review_id, "answer_id": aid, "claim_index": cidx})
        rev_id = raw_rev_id or f"anonymous_{idx}"
        item_key = (aid, cidx, ctext)

        if rev_id in item_reviewer_labels[item_key]:
            duplicate_entries.append(
                {
                    "row": row_num,
                    "review_id": review_id,
                    "item_key": f"{aid}|claim={cidx}",
                    "reviewer_id": rev_id,
                    "reason": "duplicate_same_reviewer_on_claim",
                }
            )
            continue

        reviewed_rows += 1
        label_counts[label] += 1
        item_reviewer_labels[item_key][rev_id] = label

    validation_summary = {
        "duplicate_entries": duplicate_entries,
        "missing_identifiers": missing_identifiers,
        "missing_reviewer_ids_on_labeled_rows": missing_reviewer_ids,
        "inconsistent_annotations": inconsistent_annotations,
        "invalid_source_references": invalid_source_references,
        "total_issues": (
            len(duplicate_entries)
            + len(missing_identifiers)
            + len(missing_reviewer_ids)
            + len(inconsistent_annotations)
            + len(invalid_source_references)
        ),
    }
    if strict_validation and validation_summary["total_issues"] > 0:
        raise ValueError(f"Grounding validation failed: {validation_summary}")

    total_rows = len(rows)
    if reviewed_rows == 0:
        return {
            "status": "pending_human_review",
            "total_records": total_rows,
            "unique_claims": len(unique_claims),
            "unique_answers": len(unique_answers),
            "dataset_versions": sorted(dataset_versions),
            "kb_versions": sorted(kb_versions),
            "reviewed_records": 0,
            "reviewed_unique_claims": 0,
            "pending_records": len(unique_claims) or total_rows,
            "label_counts": label_counts,
            "assessable_denominator": 0,
            "citation_support_proportion_strict": None,
            "citation_support_proportion_including_partial": None,
            "unsupported_claim_proportion": None,
            "indicator_mismatch_count": 0,
            "inter_reviewer_agreement": {
                "status": "pending_human_review",
                "shared_items_count": 0,
                "reviewer_pair_count": 0,
                "percent_agreement": None,
                "cohens_kappa": None,
                "disagreement_count": 0,
                "disagreements": [],
            },
            "validation": validation_summary,
        }

    assessable = (
        label_counts["Supported"]
        + label_counts["Partially supported"]
        + label_counts["Unsupported"]
    )
    support_strict = round(label_counts["Supported"] / assessable, 4) if assessable else None
    support_lenient = (
        round((label_counts["Supported"] + label_counts["Partially supported"]) / assessable, 4)
        if assessable
        else None
    )
    unsupported_prop = round(label_counts["Unsupported"] / assessable, 4) if assessable else None
    agreement = _compute_inter_reviewer_agreement(item_reviewer_labels)
    reviewed_unique_count = len(item_reviewer_labels)
    pending_count = max(0, len(unique_claims) - reviewed_unique_count)
    status = "completed" if pending_count == 0 and len(unique_claims) > 0 else "partial_human_review"

    return {
        "status": status,
        "total_records": total_rows,
        "unique_claims": len(unique_claims),
        "unique_answers": len(unique_answers),
        "dataset_versions": sorted(dataset_versions),
        "kb_versions": sorted(kb_versions),
        "reviewed_records": reviewed_rows,
        "reviewed_unique_claims": reviewed_unique_count,
        "pending_records": pending_count,
        "label_counts": label_counts,
        "assessable_denominator": assessable,
        "citation_support_proportion_strict": support_strict,
        "citation_support_proportion_including_partial": support_lenient,
        "unsupported_claim_proportion": unsupported_prop,
        "indicator_mismatch_count": indicator_mismatch_count,
        "inter_reviewer_agreement": agreement,
        "validation": validation_summary,
    }


def evaluate_human_rag_files(
    relevance_csv_path: Path,
    grounding_csv_path: Path,
    out_json_path: Path,
    out_md_path: Path,
    strict_validation: bool = False,
    chunk_metadata_path: Path | None = None,
    registry_csv_path: Path | None = None,
    require_traceable_urls: bool = False,
) -> dict[str, Any]:
    """Compute overall human RAG metrics from review CSVs and write structured status reports."""
    rel_rows = _read_csv_rows(relevance_csv_path)
    grd_rows = _read_csv_rows(grounding_csv_path)

    known_chunk_ids: set[str] | None = None
    known_source_names: set[str] | None = None
    if chunk_metadata_path is not None and chunk_metadata_path.is_file():
        meta_list = json.loads(chunk_metadata_path.read_text(encoding="utf-8"))
        known_chunk_ids = {str(m.get("chunk_id") or "").strip() for m in meta_list if m.get("chunk_id")}
        known_source_names = {str(m.get("source_name") or "").strip() for m in meta_list if m.get("source_name")}

    known_source_ids: set[str] | None = None
    if registry_csv_path is not None and registry_csv_path.is_file():
        reg = load_source_registry_lookup(registry_csv_path)
        known_source_ids = reg["known_source_ids"] or None

    rel_metrics = compute_relevance_metrics(
        rel_rows,
        strict_validation=strict_validation,
        known_chunk_ids=known_chunk_ids,
        known_source_names=known_source_names,
        known_source_ids=known_source_ids,
        require_traceable_urls=require_traceable_urls,
    )
    grd_metrics = compute_grounding_metrics(
        grd_rows,
        strict_validation=strict_validation,
        known_chunk_ids=known_chunk_ids,
        known_source_ids=known_source_ids,
        require_traceable_urls=require_traceable_urls,
    )

    if rel_metrics["status"] == "pending_human_review" and grd_metrics["status"] == "pending_human_review":
        overall_status = "pending_human_review"
        human_metrics_status = "unavailable_pending_human_labels"
    elif rel_metrics["status"] == "completed" and grd_metrics["status"] == "completed":
        overall_status = "completed"
        human_metrics_status = "computed"
    else:
        overall_status = "partial_human_review"
        human_metrics_status = "partial_human_labels_only"

    total_schema_issues = (
        rel_metrics["validation"]["total_issues"] + grd_metrics["validation"]["total_issues"]
    )
    schema_validation_status = "passed" if total_schema_issues == 0 else "issues_detected"

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "workflow_states": {
            "dataset_generation": "complete",
            "schema_and_reference_validation": schema_validation_status,
            "human_review": overall_status,
            "human_evaluation_metrics": human_metrics_status,
        },
        "relevance_source": str(relevance_csv_path),
        "grounding_source": str(grounding_csv_path),
        "validated_against_kb_metadata": str(chunk_metadata_path) if chunk_metadata_path and chunk_metadata_path.is_file() else None,
        "validated_against_source_registry": str(registry_csv_path) if registry_csv_path and registry_csv_path.is_file() else None,
        "policy_note": (
            "Human relevance and grounding metrics remain unavailable (null) until "
            "human-confirmed labels exist. Model-generated or agent-drafted labels are never substituted."
        ),
        "relevance_evaluation": rel_metrics,
        "grounding_evaluation": grd_metrics,
    }

    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Human RAG Evaluation Report",
        "",
        f"- **Generated At:** `{summary['generated_at']}`",
        f"- **Dataset Generation:** `complete` (`dataset_versions={rel_metrics.get('dataset_versions') or ['legacy_v1']}`)",
        f"- **Schema & Reference Validation:** `{schema_validation_status}` (`total_issues={total_schema_issues}`)",
        f"- **Human Review Status:** `{overall_status}`",
        f"- **Human Evaluation Metrics Status:** `{human_metrics_status}`",
        f"- **Relevance CSV:** `{relevance_csv_path}`",
        f"- **Grounding CSV:** `{grounding_csv_path}`",
        "",
        "> **Policy:** Human-confirmed labels only. Zero automated or LLM-as-judge labels are substituted; human evaluation metrics remain unavailable (`null`) until actual human annotations exist.",
        "",
        "## 1. Retrieval Relevance Evaluation",
        "",
        f"- **Status:** `{rel_metrics['status']}`",
        f"- **KB Version(s):** `{rel_metrics.get('kb_versions') or ['legacy_v1']}`",
        f"- **Reviewed / Pending / Total Records:** `{rel_metrics['reviewed_records']} reviewed / {rel_metrics['pending_records']} pending / {rel_metrics['total_records']} total` (`{rel_metrics['unique_query_passage_pairs']}` unique pairs across `{rel_metrics['unique_queries']}` queries & `{rel_metrics.get('unique_sources', 'n/a')}` unique sources)",
        f"- **Assessable Denominator (excl. Unable to assess & unreviewed):** `{rel_metrics['assessable_denominator']}`",
        f"- **Relevant Proportion (Strict):** `{rel_metrics['relevant_proportion_strict']}`",
        f"- **Relevant + Partially Relevant Proportion:** `{rel_metrics['relevant_or_partial_proportion']}`",
        f"- **Precision@K (Strict):** `P@1={rel_metrics['precision_at_k']['P@1']}`, `P@3={rel_metrics['precision_at_k']['P@3']}`, `P@5={rel_metrics['precision_at_k']['P@5']}` (query denominators: `{rel_metrics['precision_at_k_denominators']}`)",
        f"- **Inter-Reviewer Agreement:** `{rel_metrics['inter_reviewer_agreement']['status']}` (`percent={rel_metrics['inter_reviewer_agreement']['percent_agreement']}`, `kappa={rel_metrics['inter_reviewer_agreement']['cohens_kappa']}`, `disagreements={rel_metrics['inter_reviewer_agreement']['disagreement_count']}`)",
        f"- **Validation Issues (`duplicates / missing IDs / missing reviewers / invalid source refs`):** `{len(rel_metrics['validation']['duplicate_entries'])} / {len(rel_metrics['validation']['missing_identifiers'])} / {len(rel_metrics['validation']['missing_reviewer_ids_on_labeled_rows'])} / {len(rel_metrics['validation'].get('invalid_source_references', []))}`",
        "",
        "### Label Counts (Relevance)",
        "",
        "| Label | Count |",
        "|---|---|",
    ]
    for k, v in rel_metrics["label_counts"].items():
        md_lines.append(f"| {k} | {v} |")

    md_lines.extend(
        [
            "",
            "## 2. Answer Grounding Evaluation",
            "",
            f"- **Status:** `{grd_metrics['status']}`",
            f"- **KB Version(s):** `{grd_metrics.get('kb_versions') or ['legacy_v1']}`",
            f"- **Reviewed / Pending / Total Claim Records:** `{grd_metrics['reviewed_records']} reviewed / {grd_metrics['pending_records']} pending / {grd_metrics['total_records']} total` (`{grd_metrics['unique_claims']}` unique claims across `{grd_metrics['unique_answers']}` answers)",
            f"- **Assessable Denominator (excl. Unable to assess & unreviewed):** `{grd_metrics['assessable_denominator']}`",
            f"- **Citation Support Proportion (Strict):** `{grd_metrics['citation_support_proportion_strict']}`",
            f"- **Citation Support Proportion (Supported + Partially Supported):** `{grd_metrics['citation_support_proportion_including_partial']}`",
            f"- **Unsupported Claim Proportion:** `{grd_metrics['unsupported_claim_proportion']}`",
            f"- **Inter-Reviewer Agreement:** `{grd_metrics['inter_reviewer_agreement']['status']}` (`percent={grd_metrics['inter_reviewer_agreement']['percent_agreement']}`, `kappa={grd_metrics['inter_reviewer_agreement']['cohens_kappa']}`, `disagreements={grd_metrics['inter_reviewer_agreement']['disagreement_count']}`)",
            f"- **Validation Issues (`duplicates / missing IDs / missing reviewers / inconsistent indicators / invalid source refs`):** `{len(grd_metrics['validation']['duplicate_entries'])} / {len(grd_metrics['validation']['missing_identifiers'])} / {len(grd_metrics['validation']['missing_reviewer_ids_on_labeled_rows'])} / {len(grd_metrics['validation']['inconsistent_annotations'])} / {len(grd_metrics['validation'].get('invalid_source_references', []))}`",
            "",
            "### Label Counts (Grounding)",
            "",
            "| Label | Count |",
            "|---|---|",
        ]
    )
    for k, v in grd_metrics["label_counts"].items():
        md_lines.append(f"| {k} | {v} |")

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary
