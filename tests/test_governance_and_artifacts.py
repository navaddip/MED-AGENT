"""Automated checks verifying licensing, open-content governance, and artifact readiness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from evaluation.kb_builder import DEFAULT_INDEX_DIR, DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DOCS_DIR, DEFAULT_REGISTRY_CSV

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.unit
def test_license_and_governance_documents_present_and_nonempty() -> None:
    license_file = PROJECT_ROOT / "LICENSE"
    notices = PROJECT_ROOT / "THIRD_PARTY_NOTICES.md"
    data_gov = PROJECT_ROOT / "docs" / "DATA_GOVERNANCE.md"
    model_lic = PROJECT_ROOT / "docs" / "MODEL_AND_CONTENT_LICENSES.md"
    content_audit = PROJECT_ROOT / "docs" / "CONTENT_GOVERNANCE_AUDIT.md"
    ext_lim = PROJECT_ROOT / "docs" / "EXTERNAL_VALIDATION_LIMITATIONS.md"

    for doc in (license_file, notices, data_gov, model_lic, content_audit, ext_lim):
        assert doc.is_file(), f"Missing required governance document: {doc}"
        assert doc.stat().st_size > 200, f"Document appears empty or stubbed: {doc}"

    lic_norm = " ".join(license_file.read_text(encoding="utf-8").split())
    assert "MIT License" in lic_norm
    assert "NOT a clinical" in lic_norm or "NOT be used for diagnosis" in lic_norm

    notices_text = notices.read_text(encoding="utf-8")
    for token in (
        "Wang",
        "Llama 3.2 Community License",
        "BAAI/bge-small-en-v1.5",
        "National Library of Medicine",
        "NHLBI",
        "National Cancer Institute",
        "PMC5579422",
        "PMC13051549",
        "PMC2553409",
        "PMC6612134",
        "PMC6024675",
        "PMC4938621",
        "PMC13045688",
    ):
        assert token in notices_text, f"Missing third-party notice token: {token}"


@pytest.mark.unit
def test_no_restricted_ency_content_in_active_corpus_or_sample_reports() -> None:
    with DEFAULT_REGISTRY_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    legacy = [r for r in rows if r["source_id"].startswith("LEGACY-ENCY") or "restricted" in (r.get("permission_status") or "").lower()]
    assert len(legacy) == 0, f"Restricted rows still in source_registry.csv: {legacy}"
    assert all("/ency/" not in (r.get("source_url") or "") for r in rows)

    nlm = [r for r in rows if r["source_id"].startswith("NLM-HT")]
    assert len(nlm) >= 20
    assert all("public_domain" in r["permission_status"] for r in nlm)

    # Ensure raw_docs, processed metadata, active index, backups/baseline, and sample report contain zero /ency/ files or URLs
    assert not (DEFAULT_RAW_DOCS_DIR / "atelectasis_medlineplus.txt").exists()
    assert not (DEFAULT_RAW_DOCS_DIR / "pleural_effusion_medlineplus.txt").exists()
    assert not (DEFAULT_RAW_DOCS_DIR.parent / "backups" / "vector_index_baseline").exists()

    meta = json.loads((DEFAULT_INDEX_DIR / "medical_chunk_metadata.json").read_text(encoding="utf-8"))
    assert all("/ency/" not in str(m.get("source_url") or "") for m in meta)
    assert all(m.get("source_name") not in {"atelectasis_medlineplus.txt", "pleural_effusion_medlineplus.txt"} for m in meta)

    docs_json = (DEFAULT_PROCESSED_DIR / "documents.json").read_text(encoding="utf-8")
    assert "/ency/" not in docs_json

    sample_json = (PROJECT_ROOT / "docs" / "sample_reports" / "sample_synthetic_phantom_report.json").read_text(encoding="utf-8")
    assert "/ency/" not in sample_json
    assert "pleural_effusion_medlineplus.txt" not in sample_json


@pytest.mark.unit
def test_exclude_restricted_rebuild_omits_flagged_sources(tmp_path: Path) -> None:
    import numpy as np
    from evaluation.kb_builder import rebuild_knowledge_index

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "restricted_fixture.txt").write_text(
        "Source title: Restricted Fixture\nSource URL: https://example.org/restricted\n\nRestricted placeholder.",
        encoding="utf-8",
    )
    (raw_dir / "open_fixture.txt").write_text(
        "Source title: Collapsed Lung\nSource URL: https://medlineplus.gov/collapsedlung.html\n\nPublic domain body text.",
        encoding="utf-8",
    )
    reg_csv = tmp_path / "source_registry.csv"
    with reg_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["source_id", "disease_class", "local_filename", "source_title", "source_url", "permission_status"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "source_id": "REST-01",
                "disease_class": "Atelectasis",
                "local_filename": "restricted_fixture.txt",
                "source_title": "Restricted Fixture",
                "source_url": "https://example.org/restricted",
                "permission_status": "restricted_third_party_do_not_redistribute",
            }
        )
        writer.writerow(
            {
                "source_id": "NLM-HT-01",
                "disease_class": "Atelectasis",
                "local_filename": "open_fixture.txt",
                "source_title": "Collapsed Lung",
                "source_url": "https://medlineplus.gov/collapsedlung.html",
                "permission_status": "public_domain_us_gov_nlm_with_attribution",
            }
        )

    def _dummy_embed(texts: list[str]) -> np.ndarray:
        arr = np.ones((len(texts), 8), dtype=np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        return arr

    summary = rebuild_knowledge_index(
        raw_docs_dir=raw_dir,
        registry_csv_path=reg_csv,
        processed_dir=tmp_path / "proc",
        index_dir=tmp_path / "idx",
        backup_dir=None,
        embed_fn=_dummy_embed,
        exclude_restricted=True,
    )
    assert summary["documents_indexed"] == 1
    assert summary["skipped_restricted_files"] == ["restricted_fixture.txt"]
    meta = json.loads((tmp_path / "idx" / "medical_chunk_metadata.json").read_text(encoding="utf-8"))
    assert all("restricted" not in str(m.get("source_url") or "") for m in meta)


@pytest.mark.unit
def test_fresh_clone_required_assets_documented_and_gitignored() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("*.pth", "data/raw/", ".venv"):
        assert pattern in gitignore

    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    release_text = (PROJECT_ROOT / "docs" / "RELEASE_READINESS.md").read_text(encoding="utf-8")
    for doc_blob in (readme_text, release_text):
        assert "best_model.pth" in doc_blob
        assert "optimal_thresholds.json" in doc_blob


@pytest.mark.integration
@pytest.mark.artifacts
def test_local_disease_classes_and_optimal_thresholds_alignment() -> None:
    classes_path = PROJECT_ROOT / "data" / "processed" / "disease_classes.json"
    thresh_path = PROJECT_ROOT / "outputs" / "evaluation" / "optimal_thresholds.json"
    if not classes_path.is_file() or not thresh_path.is_file():
        pytest.skip(
            "Missing gitignored local files: data/processed/disease_classes.json or outputs/evaluation/optimal_thresholds.json"
        )
    classes = json.loads(classes_path.read_text(encoding="utf-8"))
    thresholds = json.loads(thresh_path.read_text(encoding="utf-8"))
    assert len(classes) == 15
    assert list(thresholds.keys()) == classes
