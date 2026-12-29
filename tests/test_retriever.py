"""Unit tests and optional real-FastEmbed integration tests for MedicalKnowledgeRetriever."""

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
from tests.conftest import DeterministicMockEmbedder, PROJECT_ROOT


@pytest.fixture(scope="module")
def isolated_retriever(synthetic_workspace: dict) -> MedicalKnowledgeRetriever:
    return MedicalKnowledgeRetriever(
        settings=synthetic_workspace["settings"],
        embedding_model=synthetic_workspace["embedder"],
    )


@pytest.mark.unit
def test_retriever_returns_valid_descending_chunks(isolated_retriever: MedicalKnowledgeRetriever) -> None:
    results = isolated_retriever.retrieve("What is atelectasis?", top_k=5)
    assert len(results) == 5
    sims = [r["similarity"] for r in results]
    assert sims == sorted(sims, reverse=True)
    assert "atelectasis" in results[0]["source_name"].lower() or "collapsed_lung" in results[0]["source_name"].lower()
    assert results[0]["chunk_id"]
    assert results[0]["source_url"].startswith("https://")
    assert len(results[0]["text"]) > 20


@pytest.mark.unit
def test_retriever_rejects_empty_and_invalid_queries(isolated_retriever: MedicalKnowledgeRetriever) -> None:
    with pytest.raises(EmptyQueryError):
        isolated_retriever.retrieve("")
    with pytest.raises(EmptyQueryError):
        isolated_retriever.retrieve("   \n\t  ")
    with pytest.raises(ValueError):
        isolated_retriever.retrieve("atelectasis", top_k=0)
    with pytest.raises(ValueError):
        isolated_retriever.retrieve("atelectasis", top_k=True)


@pytest.mark.unit
def test_missing_index_raises_index_not_found_error(tmp_path: Path) -> None:
    settings = get_settings(PROJECT_ROOT)
    object.__setattr__(settings, "embeddings_path", tmp_path / "missing_embeddings.npy")
    with pytest.raises(IndexNotFoundError, match="Missing required vector embeddings"):
        MedicalKnowledgeRetriever(settings=settings, embedding_model=DeterministicMockEmbedder(384))


@pytest.mark.unit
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

    settings = get_settings(PROJECT_ROOT)
    object.__setattr__(settings, "embeddings_path", emb_path)
    object.__setattr__(settings, "chunk_metadata_path", meta_path)
    object.__setattr__(settings, "index_config_path", cfg_path)

    with pytest.raises(IndexIntegrityError, match="dimension mismatch"):
        MedicalKnowledgeRetriever(settings=settings, embedding_model=DeterministicMockEmbedder(384))


@pytest.mark.unit
def test_tracked_vector_index_loads_and_scores_cleanly_offline() -> None:
    """Verify the tracked repository vector_index/ loads, normalizes, and retrieves deterministically without network."""
    settings = get_settings(PROJECT_ROOT)
    ret = MedicalKnowledgeRetriever(
        settings=settings,
        embedding_model=DeterministicMockEmbedder(384),
    )
    assert ret.embeddings is not None
    assert ret.embeddings.shape[1] == 384
    assert len(ret.metadata) == ret.embeddings.shape[0]
    results = ret.retrieve("What causes pulmonary edema?", top_k=3)
    assert len(results) == 3
    assert all(r["source_url"].startswith("https://") for r in results)


@pytest.mark.integration
@pytest.mark.fastembed
def test_real_active_kb_fastembed_retrieval() -> None:
    """Run live BAAI/bge-small-en-v1.5 query embedding against the tracked knowledge base."""
    settings = get_settings(PROJECT_ROOT)
    try:
        retriever = MedicalKnowledgeRetriever(settings=settings)
    except Exception as exc:
        pytest.skip(f"FastEmbed model unavailable in current environment (cache/network required): {exc}")

    results = retriever.retrieve("What causes pulmonary edema?", top_k=5)
    assert len(results) == 5
    sims = [r["similarity"] for r in results]
    assert sims == sorted(sims, reverse=True)
    assert results[0]["chunk_id"]
    assert results[0]["source_url"].startswith("https://")
