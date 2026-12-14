"""Automated checks verifying licensing, governance files, and artifact readiness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from evaluation.kb_builder import DEFAULT_REGISTRY_CSV

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_license_and_governance_documents_present_and_nonempty() -> None:
    license_file = PROJECT_ROOT / "LICENSE"
    notices = PROJECT_ROOT / "THIRD_PARTY_NOTICES.md"
    data_gov = PROJECT_ROOT / "docs" / "DATA_GOVERNANCE.md"
    model_lic = PROJECT_ROOT / "docs" / "MODEL_AND_CONTENT_LICENSES.md"
    ext_lim = PROJECT_ROOT / "docs" / "EXTERNAL_VALIDATION_LIMITATIONS.md"

    for doc in (license_file, notices, data_gov, model_lic, ext_lim):
        assert doc.is_file(), f"Missing required governance document: {doc}"
        assert doc.stat().st_size > 200, f"Document appears empty or stubbed: {doc}"

    lic_norm = " ".join(license_file.read_text(encoding="utf-8").split())
    assert "MIT License" in lic_norm
    assert "A.D.A.M." in lic_norm
    assert "NOT a clinical" in lic_norm or "NOT be used for diagnosis" in lic_norm

    notices_text = notices.read_text(encoding="utf-8")
    assert "Wang" in notices_text
    assert "Llama 3.2 Community License" in notices_text
    assert "BAAI/bge-small-en-v1.5" in notices_text
    assert "National Library of Medicine" in notices_text


def test_source_registry_marks_adam_restriction_and_nlm_public_domain() -> None:
    with DEFAULT_REGISTRY_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    legacy = [r for r in rows if r["source_id"].startswith("LEGACY-ENCY")]
    assert len(legacy) == 2
    assert all("restricted" in r["permission_status"] for r in legacy)

    nlm = [r for r in rows if r["source_id"].startswith("NLM-HT")]
    assert len(nlm) >= 15
    assert all("public_domain" in r["permission_status"] for r in nlm)
    assert all("/ency/" not in r["source_url"] for r in nlm)


def test_fresh_clone_required_assets_documented_and_gitignored() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("*.pth", "data/raw/", ".venv"):
        assert pattern in gitignore

    classes = json.loads((PROJECT_ROOT / "data" / "processed" / "disease_classes.json").read_text(encoding="utf-8"))
    thresholds = json.loads((PROJECT_ROOT / "outputs" / "evaluation" / "optimal_thresholds.json").read_text(encoding="utf-8"))
    assert len(classes) == 15
    assert list(thresholds.keys()) == classes
