"""Unit tests for MedicalKnowledgeRetriever service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.config import get_settings
from app.services.retriever import (
    EmptyQueryError,
    IndexIntegrityError,
    IndexNotFoundError,
    MedicalKnowledgeRetriever,
)


class _DummyEmbeddingModel:
    """Fast deterministic embedding mock for isolated error/dimension unit tests."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def query_embed(self, texts: list[str]):
        vec = np.zeros(self.dim, dtype=np.float32)
        vec[0] = 1.0
        yield vec


@pytest.fixture(scope="module")
def real_retriever() -> MedicalKnowledgeRetriever:
    return MedicalKnowledgeRetriever(settings=get_settings())


def test_retriever_returns_valid_descending_chunks(real_retriever: MedicalKnowledgeRetriever) -> None:
    results = real_retriever.retrieve("What is atelectasis?", top_k=5)
    assert len(results) == 5
    sims = [r["similarity"] for r in results]
    assert sims == sorted(sims, reverse=True)
    assert results[0]["source_name"] == "atelectasis_medlineplus.txt"
    assert results[0]["chunk_id"]
    assert results[0]["source_url"].startswith("https://")
    assert len(results[0]["text"]) > 50


def test_retriever_rejects_empty_and_invalid_queries(real_retriever: MedicalKnowledgeRetriever) -> None:
    with pytest.raises(EmptyQueryError):
        real_retriever.retrieve("")
    with pytest.raises(EmptyQueryError):
        real_retriever.retrieve("   \n\t  ")
    with pytest.raises(ValueError):
        real_retriever.retrieve("atelectasis", top_k=0)
    with pytest.raises(ValueError):
        real_retriever.retrieve("atelectasis", top_k=True)


def test_missing_index_raises_index_not_found_error(tmp_path: Path) -> None:
    settings = get_settings()
    object.__setattr__(settings, "embeddings_path", tmp_path / "missing_embeddings.npy")
    with pytest.raises(IndexNotFoundError, match="Missing required vector embeddings"):
        MedicalKnowledgeRetriever(settings=settings, embedding_model=_DummyEmbeddingModel(384))


def test_dimension_mismatch_raises_index_integrity_error(tmp_path: Path) -> None:
    emb_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "meta.json"
    cfg_path = tmp_path / "cfg.json"

    arr = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    np.save(emb_path, arr)
    meta_path.write_text(
        json.dumps([{"chunk_id": "1", "text": "a"}, {"chunk_id": "2", "text": "b"}]),
        encoding="utf-8",
    )
    cfg_path.write_text(json.dumps({"embedding_dimension": 384}), encoding="utf-8")

    settings = get_settings()
    object.__setattr__(settings, "embeddings_path", emb_path)
    object.__setattr__(settings, "chunk_metadata_path", meta_path)
    object.__setattr__(settings, "index_config_path", cfg_path)

    with pytest.raises(IndexIntegrityError, match="dimension mismatch"):
        MedicalKnowledgeRetriever(settings=settings, embedding_model=_DummyEmbeddingModel(384))
