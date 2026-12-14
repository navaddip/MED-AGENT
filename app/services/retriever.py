"""Medical knowledge base vector retrieval service using FastEmbed and NumPy cosine search."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from fastembed import TextEmbedding

from app.config import KB_LIMITATION_TEXT, Settings, get_settings


class IndexNotFoundError(FileNotFoundError):
    """Raised when required vector index, metadata, or config files are missing."""


class IndexIntegrityError(ValueError):
    """Raised when vector embeddings and chunk metadata fail dimension or normalization checks."""


class EmptyQueryError(ValueError):
    """Raised when a retrieval query is empty or whitespace-only."""


class MedicalKnowledgeRetriever:
    """Loads FastEmbed and the precomputed L2-normalized vector index once for fast retrieval."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_model: Any | None = None,
        load_on_init: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_model = embedding_model
        self.embeddings: np.ndarray | None = None
        self.metadata: list[dict[str, Any]] = []
        self.index_config: dict[str, Any] = {}
        self.source_url_map: dict[str, str] = {}
        self.embedding_dimension: int | None = None

        if load_on_init:
            self.load_index()

    def load_index(self) -> None:
        """Load vector embeddings, chunk metadata, index config, and FastEmbed model."""
        emb_path = self.settings.embeddings_path
        meta_path = self.settings.chunk_metadata_path
        cfg_path = self.settings.index_config_path

        for label, path in [
            ("vector embeddings", emb_path),
            ("chunk metadata", meta_path),
            ("index config", cfg_path),
        ]:
            if not Path(path).is_file():
                raise IndexNotFoundError(f"Missing required {label} file: {path}")

        try:
            index_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            chunk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vectors = np.load(emb_path).astype(np.float32)
        except Exception as exc:
            raise IndexIntegrityError(f"Failed reading vector index artifacts: {exc}") from exc

        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise IndexIntegrityError(f"Invalid vector index shape: {vectors.shape}")
        if not isinstance(chunk_meta, list) or len(chunk_meta) != vectors.shape[0]:
            raise IndexIntegrityError(
                f"Vector count ({vectors.shape[0]}) does not match metadata count ({len(chunk_meta) if isinstance(chunk_meta, list) else type(chunk_meta)})"
            )

        expected_dim = int(index_cfg.get("embedding_dimension", vectors.shape[1]))
        if vectors.shape[1] != expected_dim:
            raise IndexIntegrityError(
                f"Embedding dimension mismatch: file has {vectors.shape[1]}, index_config specifies {expected_dim}"
            )
        if not np.isfinite(vectors).all():
            raise IndexIntegrityError("Vector index contains non-finite values.")

        norms = np.linalg.norm(vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise IndexIntegrityError("Vector embeddings are not L2-normalized to unit length.")

        self.index_config = index_cfg
        self.metadata = chunk_meta
        self.embeddings = vectors
        self.embedding_dimension = expected_dim
        self.source_url_map = self._extract_source_urls(chunk_meta, self.settings.raw_docs_dir)

        if self.embedding_model is None:
            model_name = index_cfg.get("embedding_model", self.settings.embedding_model_name)
            self.embedding_model = TextEmbedding(model_name=model_name)

    def _extract_source_urls(
        self,
        chunk_meta: list[dict[str, Any]],
        raw_docs_dir: Path,
    ) -> dict[str, str]:
        urls: dict[str, str] = {}
        for item in chunk_meta:
            src_name = item.get("source_name")
            if not src_name or src_name in urls:
                continue
            direct_url = str(item.get("source_url") or "").strip()
            if direct_url.startswith("http"):
                urls[src_name] = direct_url.rstrip(".,)")
                continue
            if raw_docs_dir.is_dir():
                doc_path = raw_docs_dir / src_name
                if doc_path.is_file():
                    head = doc_path.read_text(encoding="utf-8", errors="replace")[:4000]
                    match = re.search(r"Source URL:\s*(https?://\S+)", head, flags=re.IGNORECASE)
                    if match:
                        urls[src_name] = match.group(1).rstrip(".,)")
        return urls

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Embed a query string and return top-k descending cosine similarity chunks."""
        if not isinstance(query, str) or not query.strip():
            raise EmptyQueryError("Query must be a non-empty string.")

        k_req = self.settings.default_top_k if top_k is None else top_k
        if isinstance(k_req, bool) or not isinstance(k_req, int) or k_req < 1:
            raise ValueError(f"top_k must be a positive integer, got {k_req!r}")

        if self.embeddings is None or self.embedding_model is None:
            raise IndexNotFoundError("Vector index is not loaded.")

        q_vec = np.asarray(list(self.embedding_model.query_embed([query.strip()]))[0], dtype=np.float32)
        if q_vec.shape != (self.embeddings.shape[1],):
            raise IndexIntegrityError(
                f"Query embedding dimension {q_vec.shape} does not match index dimension {(self.embeddings.shape[1],)}"
            )

        norm = float(np.linalg.norm(q_vec))
        if norm == 0.0 or not np.isfinite(norm):
            raise IndexIntegrityError("Query embedding has zero or non-finite L2 norm.")
        q_vec = q_vec / norm

        similarities = self.embeddings @ q_vec
        k = min(k_req, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:k]

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            meta = self.metadata[int(idx)]
            src_name = meta.get("source_name", "unknown")
            results.append({
                "rank": rank,
                "similarity": float(similarities[int(idx)]),
                "chunk_id": meta.get("chunk_id", ""),
                "document_id": meta.get("document_id", ""),
                "source_name": src_name,
                "source_path": meta.get("source_path", src_name),
                "source_url": self.source_url_map.get(src_name),
                "chunk_index": int(meta.get("chunk_index", 0)),
                "text": meta["text"],
            })
        return results

    def get_index_metadata(self) -> dict[str, Any]:
        """Return safe vector-index and coverage summary metadata."""
        return {
            "embedding_model": self.index_config.get("embedding_model", self.settings.embedding_model_name),
            "embedding_dimension": self.embedding_dimension,
            "number_of_chunks": len(self.metadata),
            "documents": sorted(self.source_url_map.keys() or {m.get("source_name", "") for m in self.metadata}),
            "limitation_notice": KB_LIMITATION_TEXT,
        }
