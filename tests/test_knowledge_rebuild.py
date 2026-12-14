"""Unit and integration tests for Phase 2 knowledge-base rebuild and validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.kb_builder import (
    DEFAULT_INDEX_DIR,
    DEFAULT_REGISTRY_CSV,
    load_source_registry,
    rebuild_knowledge_index,
    validate_index_integrity,
)


def _dummy_embed_fn(texts: list[str]) -> np.ndarray:
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(len(texts), 16)).astype(np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    return (raw / norms).astype(np.float32)


def test_rebuild_creates_backup_and_validates_parity(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_docs"
    proc_dir = tmp_path / "processed"
    idx_dir = tmp_path / "vector_index"
    bak_dir = tmp_path / "backup"
    raw_dir.mkdir(parents=True)
    idx_dir.mkdir(parents=True)

    # Seed a mock previous index to verify non-destructive backup
    np.save(idx_dir / "medical_embeddings.npy", np.ones((2, 16), dtype=np.float32))
    (idx_dir / "medical_chunk_metadata.json").write_text("[]", encoding="utf-8")
    (idx_dir / "index_config.json").write_text("{}", encoding="utf-8")

    (raw_dir / "pneumonia_test.txt").write_text(
        "Source title: Pneumonia Overview\n"
        "Source URL: https://medlineplus.gov/pneumonia.html\n"
        "Accessed: 2026-12-14T00:00:00Z\n\n"
        + ("Pneumonia is a lung infection affecting alveoli. " * 40),
        encoding="utf-8",
    )

    result = rebuild_knowledge_index(
        raw_docs_dir=raw_dir,
        registry_csv_path=tmp_path / "missing_registry.csv",
        processed_dir=proc_dir,
        index_dir=idx_dir,
        backup_dir=bak_dir,
        chunk_size=600,
        chunk_overlap=100,
        embed_fn=_dummy_embed_fn,
    )
    assert Path(result["backup_dir"]).exists()
    assert (bak_dir / "medical_chunk_metadata.json").read_text(encoding="utf-8") == "[]"
    assert result["documents_indexed"] == 1
    assert result["chunks_indexed"] >= 2

    emb = np.load(idx_dir / "medical_embeddings.npy")
    meta = json.loads((idx_dir / "medical_chunk_metadata.json").read_text(encoding="utf-8"))
    cfg = json.loads((idx_dir / "index_config.json").read_text(encoding="utf-8"))
    val = validate_index_integrity(emb, meta, cfg)
    assert val["valid"] is True
    assert len(meta) == emb.shape[0]
    assert all(m["source_url"] == "https://medlineplus.gov/pneumonia.html" for m in meta)


def test_missing_source_url_raises_during_rebuild_and_validation(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_docs"
    raw_dir.mkdir()
    (raw_dir / "orphan_doc.txt").write_text(
        "Source title: Unsourced Note\n\nSome clinical text without a source URL.",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing a traceable Source URL"):
        rebuild_knowledge_index(
            raw_docs_dir=raw_dir,
            registry_csv_path=tmp_path / "no_reg.csv",
            processed_dir=tmp_path / "proc",
            index_dir=tmp_path / "idx",
            backup_dir=None,
            embed_fn=_dummy_embed_fn,
        )

    emb = _dummy_embed_fn(["chunk 1", "chunk 2"])
    cfg = {"embedding_dimension": 16}
    bad_meta = [
        {"chunk_id": "1", "source_name": "a.txt", "source_url": ""},
        {"chunk_id": "2", "source_name": "b.txt", "source_url": "https://medlineplus.gov/x.html"},
    ]
    with pytest.raises(ValueError, match="source URLs"):
        validate_index_integrity(emb, bad_meta, cfg)


def test_metadata_embedding_parity_and_norm_failures() -> None:
    emb = _dummy_embed_fn(["a", "b", "c"])
    meta = [
        {"chunk_id": "1", "source_url": "https://example.org/1"},
        {"chunk_id": "2", "source_url": "https://example.org/2"},
    ]
    with pytest.raises(ValueError, match="does not match embedding rows"):
        validate_index_integrity(emb, meta, {"embedding_dimension": 16})

    bad_emb = emb * 5.0
    meta3 = meta + [{"chunk_id": "3", "source_url": "https://example.org/3"}]
    with pytest.raises(ValueError, match="L2-normalized"):
        validate_index_integrity(bad_emb, meta3, {"embedding_dimension": 16})


def test_project_source_registry_and_active_index_integrity() -> None:
    if DEFAULT_REGISTRY_CSV.exists():
        reg_rows = load_source_registry(DEFAULT_REGISTRY_CSV)
        assert len(reg_rows) >= 15
        assert all(r.get("source_url", "").startswith("https://") for r in reg_rows)

    emb = np.load(DEFAULT_INDEX_DIR / "medical_embeddings.npy")
    meta = json.loads((DEFAULT_INDEX_DIR / "medical_chunk_metadata.json").read_text(encoding="utf-8"))
    cfg = json.loads((DEFAULT_INDEX_DIR / "index_config.json").read_text(encoding="utf-8"))
    assert len(meta) == emb.shape[0]
    assert emb.shape[1] == cfg["embedding_dimension"]
    assert np.all(np.isfinite(emb))
