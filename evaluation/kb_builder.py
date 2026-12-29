"""Knowledge-base ingestion, chunking, FastEmbed vector indexing, and integrity validation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DOCS_DIR = PROJECT_ROOT / "knowledge_base" / "raw_docs"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "knowledge_base" / "processed"
DEFAULT_INDEX_DIR = PROJECT_ROOT / "knowledge_base" / "vector_index"
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "knowledge_base" / "backups" / "vector_index_previous"
DEFAULT_REGISTRY_CSV = PROJECT_ROOT / "knowledge_base" / "source_registry.csv"

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200

_TITLE_RE = re.compile(r"^Source title:\s*(.+)$", re.MULTILINE)
_URL_RE = re.compile(r"^Source URL:\s*(https?://\S+)$", re.MULTILINE)
_ACCESSED_RE = re.compile(r"^Accessed:\s*(.+)$", re.MULTILINE)


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_source_registry(registry_csv_path: Path) -> list[dict[str, str]]:
    """Load curated source registry rows if present."""
    if not registry_csv_path.exists():
        return []
    with registry_csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def chunk_text_sliding_window(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text using a deterministic character sliding window matching NB06 baseline."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
    cleaned = text.strip()
    if not cleaned:
        return []
    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
        start += step
    return chunks


def extract_document_provenance(
    path: Path,
    text: str,
    registry_by_file: dict[str, list[dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Extract source title, canonical URL, access timestamp, and disease tags."""
    title_match = _TITLE_RE.search(text)
    url_match = _URL_RE.search(text)
    accessed_match = _ACCESSED_RE.search(text)

    source_title = title_match.group(1).strip() if title_match else path.stem
    source_url = url_match.group(1).strip() if url_match else ""
    accessed_at = (
        accessed_match.group(1).strip()
        if accessed_match
        else datetime.now(timezone.utc).isoformat()
    )

    reg_rows = (registry_by_file or {}).get(path.name, [])
    disease_tags = sorted(
        {str(r.get("disease_class") or "").strip() for r in reg_rows if r.get("disease_class")}
    )
    permission_status = (
        str(reg_rows[0].get("permission_status") or "").strip()
        if reg_rows
        else "unspecified"
    )
    if not source_url and reg_rows:
        source_url = str(reg_rows[0].get("source_url") or "").strip()
    if source_title == path.stem and reg_rows and reg_rows[0].get("source_title"):
        source_title = str(reg_rows[0]["source_title"]).strip()

    doc_id = hashlib.sha1(f"{path.name}|{source_url}".encode("utf-8")).hexdigest()[:16]
    return {
        "document_id": doc_id,
        "source_name": path.name,
        "source_path": str(Path("knowledge_base") / "raw_docs" / path.name),
        "file_type": path.suffix.lstrip(".") or "txt",
        "source_title": source_title,
        "source_url": source_url,
        "disease_tags": disease_tags,
        "permission_status": permission_status,
        "character_count": len(text),
        "word_count": len(text.split()),
        "page_count": 1,
        "extracted_at": accessed_at,
        "sha256": sha256_text(text),
    }


def validate_index_integrity(
    embeddings: np.ndarray,
    metadata: list[dict[str, Any]],
    index_config: dict[str, Any],
) -> dict[str, Any]:
    """Verify shape parity, dimension consistency, finite values, unit norms, and source URLs."""
    if embeddings.ndim != 2:
        raise ValueError(f"Embeddings must be 2D, got shape {embeddings.shape}")
    if len(metadata) != embeddings.shape[0]:
        raise ValueError(
            f"Metadata count ({len(metadata)}) does not match embedding rows ({embeddings.shape[0]})."
        )
    if embeddings.shape[0] == 0:
        raise ValueError("Knowledge index cannot be empty.")

    expected_dim = int(index_config.get("embedding_dimension", embeddings.shape[1]))
    if embeddings.shape[1] != expected_dim:
        raise ValueError(
            f"Embedding dimension {embeddings.shape[1]} != index_config dimension {expected_dim}."
        )
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Embeddings contain NaN or Inf values.")

    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all((norms > 0.98) & (norms < 1.02)):
        min_norm = float(norms.min())
        max_norm = float(norms.max())
        raise ValueError(
            f"Embeddings must be L2-normalized near 1.0 (observed min={min_norm:.4f}, max={max_norm:.4f})."
        )

    missing_urls = [
        m.get("chunk_id") or m.get("source_name")
        for m in metadata
        if not str(m.get("source_url") or "").startswith("http")
    ]
    if missing_urls:
        raise ValueError(
            f"All chunks must have traceable HTTP/HTTPS source URLs; missing for: {missing_urls[:5]}"
        )

    return {
        "valid": True,
        "num_vectors": int(embeddings.shape[0]),
        "embedding_dimension": int(embeddings.shape[1]),
        "min_norm": round(float(norms.min()), 6),
        "max_norm": round(float(norms.max()), 6),
        "unique_sources": len({m.get("source_name") for m in metadata}),
    }


def backup_existing_index(index_dir: Path, backup_dir: Path) -> Path | None:
    """Preserve an immutable snapshot of an existing vector index before updating."""
    required = ("medical_embeddings.npy", "medical_chunk_metadata.json", "index_config.json")
    if not all((index_dir / name).exists() for name in required):
        return None
    if backup_dir.exists() and all((backup_dir / name).exists() for name in required):
        return backup_dir
    backup_dir.mkdir(parents=True, exist_ok=True)
    for name in required:
        shutil.copy2(index_dir / name, backup_dir / name)
    return backup_dir


def _embed_texts(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Compute L2-normalized FastEmbed vectors cleanly on Windows networks."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    embedder = TextEmbedding(model_name=model_name)
    vecs = np.asarray(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (vecs / norms).astype(np.float32)


def rebuild_knowledge_index(
    raw_docs_dir: Path = DEFAULT_RAW_DOCS_DIR,
    registry_csv_path: Path = DEFAULT_REGISTRY_CSV,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    backup_dir: Path | None = DEFAULT_BACKUP_DIR,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embed_fn: Any = None,
    exclude_restricted: bool = False,
) -> dict[str, Any]:
    """Ingest raw docs, chunk text, compute/validate L2 embeddings, and save artifacts."""
    txt_files = sorted(p for p in raw_docs_dir.glob("*.txt") if p.is_file())
    if not txt_files:
        raise FileNotFoundError(f"No raw .txt knowledge documents found in {raw_docs_dir}")

    registry_rows = load_source_registry(registry_csv_path)
    reg_by_file: dict[str, list[dict[str, str]]] = {}
    for row in registry_rows:
        fname = str(row.get("local_filename") or "").strip()
        if fname:
            reg_by_file.setdefault(fname, []).append(row)

    documents: list[dict[str, Any]] = []
    chunk_records: list[dict[str, Any]] = []
    skipped_restricted: list[str] = []

    for txt_path in txt_files:
        raw_text = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw_text:
            continue
        prov = extract_document_provenance(txt_path, raw_text, reg_by_file)
        if exclude_restricted and "restricted" in str(prov.get("permission_status") or "").lower():
            skipped_restricted.append(txt_path.name)
            continue
        if not prov["source_url"]:
            raise ValueError(f"Document {txt_path.name} is missing a traceable Source URL.")
        documents.append(prov)

        chunks = chunk_text_sliding_window(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for c_idx, c_text in enumerate(chunks):
            cid = hashlib.sha1(f"{prov['document_id']}|{c_idx}|{c_text[:80]}".encode("utf-8")).hexdigest()[:20]
            chunk_records.append(
                {
                    "chunk_id": cid,
                    "document_id": prov["document_id"],
                    "source_name": prov["source_name"],
                    "source_path": prov["source_path"],
                    "source_title": prov["source_title"],
                    "source_url": prov["source_url"],
                    "disease_tags": prov["disease_tags"],
                    "permission_status": prov["permission_status"],
                    "chunk_index": c_idx,
                    "chunk_sha256": sha256_text(c_text),
                    "text": c_text,
                }
            )

    if not chunk_records:
        raise ValueError("Chunking produced zero chunks from raw_docs.")

    texts = [r["text"] for r in chunk_records]
    embeddings = (
        embed_fn(texts)
        if embed_fn is not None
        else _embed_texts(texts, model_name=embedding_model_name)
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    index_config = {
        "embedding_model": embedding_model_name,
        "embedding_dimension": int(embeddings.shape[1]),
        "number_of_vectors": int(embeddings.shape[0]),
        "chunk_size_chars": int(chunk_size),
        "chunk_overlap_chars": int(chunk_overlap),
        "normalization": "L2",
        "similarity_metric": "cosine_similarity",
        "index_type": "NumPy brute-force",
        "built_at": datetime.now(timezone.utc).isoformat(),
    }

    validation = validate_index_integrity(embeddings, chunk_records, index_config)

    preserved_backup = backup_existing_index(index_dir, backup_dir) if backup_dir else None

    chunks_dir = processed_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    (processed_dir / "documents.json").write_text(
        json.dumps(documents, indent=2), encoding="utf-8"
    )
    with (chunks_dir / "medical_chunks.jsonl").open("w", encoding="utf-8") as jlf:
        for rec in chunk_records:
            jlf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with (chunks_dir / "medical_chunks.csv").open("w", encoding="utf-8", newline="") as csvf:
        fieldnames = [
            "chunk_id",
            "document_id",
            "source_name",
            "source_title",
            "source_url",
            "chunk_index",
            "text",
        ]
        writer = csv.DictWriter(csvf, fieldnames=fieldnames)
        writer.writeheader()
        for rec in chunk_records:
            writer.writerow({k: rec[k] for k in fieldnames})

    np.save(index_dir / "medical_embeddings.npy", embeddings)
    (index_dir / "medical_chunk_metadata.json").write_text(
        json.dumps(chunk_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (index_dir / "index_config.json").write_text(
        json.dumps(index_config, indent=2), encoding="utf-8"
    )

    return {
        "backup_dir": str(preserved_backup) if preserved_backup else None,
        "documents_indexed": len(documents),
        "chunks_indexed": len(chunk_records),
        "skipped_restricted_files": skipped_restricted,
        "index_dir": str(index_dir),
        "validation": validation,
    }
