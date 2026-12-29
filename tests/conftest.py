"""Shared pytest fixtures and environment capability guards for fresh-clone and workstation runs."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests
from PIL import Image

from app.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]

NIH_15_CLASSES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "No Finding",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

SYNTHETIC_THRESHOLDS = {
    "Atelectasis": 0.69,
    "Cardiomegaly": 0.95,
    "Consolidation": 0.83,
    "Edema": 0.94,
    "Effusion": 0.79,
    "Emphysema": 0.85,
    "Fibrosis": 0.77,
    "Hernia": 0.95,
    "Infiltration": 0.66,
    "Mass": 0.80,
    "No Finding": 0.25,
    "Nodule": 0.72,
    "Pleural_Thickening": 0.82,
    "Pneumonia": 0.87,
    "Pneumothorax": 0.85,
}


def has_real_checkpoint_and_sample_image() -> tuple[bool, str]:
    """Return whether real DenseNet121 weights, thresholds, and NIH sample image exist locally."""
    req = [
        PROJECT_ROOT / "models" / "checkpoints" / "best_model.pth",
        PROJECT_ROOT / "data" / "processed" / "disease_classes.json",
        PROJECT_ROOT / "data" / "processed" / "test_metadata.csv",
        PROJECT_ROOT / "outputs" / "evaluation" / "optimal_thresholds.json",
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in req if not p.is_file()]
    if missing:
        return False, f"Missing gitignored local artifacts: {', '.join(missing)}"
    img_root = PROJECT_ROOT / "data" / "raw" / "images"
    if not any(img_root.rglob("00000076_000.png")):
        return False, "Sample NIH image 00000076_000.png not present under data/raw/images"
    return True, "ok"


def has_ollama_server() -> bool:
    """Check quickly whether local Ollama is reachable through the app's HTTP client."""
    from app.config import get_settings
    from app.services.answer_generator import GroundedAnswerGenerator

    health = GroundedAnswerGenerator(settings=get_settings()).check_health(timeout=1.5)
    return bool(health.get("reachable") and health.get("model_available"))


class DeterministicMockEmbedder:
    """Offline topic-aligned 384-d unit-norm embedder for fresh-clone unit & API tests."""

    _TOPICS = {
        "atelectasis": 0,
        "collapsed lung": 0,
        "effusion": 1,
        "fluid around": 1,
        "edema": 2,
        "cardiomegaly": 3,
        "heart": 3,
        "pneumonia": 4,
    }

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode_text(self, text: str) -> np.ndarray:
        lower = text.lower()
        vec = np.zeros(self.dim, dtype=np.float32)
        matched = False
        for kw, idx in self._TOPICS.items():
            if kw in lower:
                vec[idx] += 2.0
                matched = True
        if not matched:
            # Stable orthogonal fallback outside covered clinical topic slots [0..4]
            slot = 10 + (sum(ord(ch) for ch in re.sub(r"\W+", "", lower)) % (self.dim - 10))
            vec[slot] = 1.0
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 0 else vec

    def query_embed(self, texts: list[str]):
        for t in texts:
            yield self.encode_text(t)


@pytest.fixture(scope="session")
def synthetic_xray_png_bytes() -> tuple[str, bytes]:
    """Generate a deterministic 224x224 grayscale chest phantom PNG in memory (no NIH dataset needed)."""
    import io

    yy, xx = np.mgrid[0:224, 0:224]
    base = np.full((224, 224), 40.0, dtype=np.float32)
    lung_l = (((xx - 72) / 34.0) ** 2 + ((yy - 110) / 58.0) ** 2) <= 1.0
    lung_r = (((xx - 152) / 34.0) ** 2 + ((yy - 110) / 58.0) ** 2) <= 1.0
    base[lung_l] = 155.0
    base[lung_r] = 155.0
    heart = (((xx - 116) / 24.0) ** 2 + ((yy - 134) / 30.0) ** 2) <= 1.0
    base[heart] = 95.0
    buf = io.BytesIO()
    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="L").save(buf, format="PNG")
    return "synthetic_phantom_cxr.png", buf.getvalue()


@pytest.fixture(scope="session")
def synthetic_workspace(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_xray_png_bytes: tuple[str, bytes],
) -> dict[str, Any]:
    """Create an isolated complete mock workspace (weights when torch present, classes, calibration, PNG, 384-d KB) in tmp_path."""
    ws = tmp_path_factory.mktemp("medagent_isolated_ws")
    models_dir = ws / "models" / "checkpoints"
    data_proc_dir = ws / "data" / "processed"
    eval_dir = ws / "outputs" / "evaluation"
    cal_dir = ws / "outputs" / "calibration"
    kb_raw_dir = ws / "knowledge_base" / "raw_docs"
    kb_idx_dir = ws / "knowledge_base" / "vector_index"
    tmp_uploads_dir = ws / "tmp" / "uploads"

    for d in (models_dir, data_proc_dir, eval_dir, cal_dir, kb_raw_dir, kb_idx_dir, tmp_uploads_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Save valid synthetic DenseNet121 checkpoint when torch is installed (CPU fast init, strict=True compatible)
    ckpt_path = models_dir / "best_model.pth"
    try:
        import torch
        from app.services.classifier import build_densenet121
    except ImportError:
        torch = None
        build_densenet121 = None

    if torch is not None and build_densenet121 is not None:
        torch.manual_seed(42)
        model = build_densenet121(num_classes=len(NIH_15_CLASSES))
        torch.save(
            {
                "epoch": 1,
                "validation_loss": 0.97627,
                "model_state_dict": model.state_dict(),
            },
            ckpt_path,
        )

    classes_path = data_proc_dir / "disease_classes.json"
    classes_path.write_text(json.dumps(NIH_15_CLASSES, indent=2), encoding="utf-8")

    thresholds_path = eval_dir / "optimal_thresholds.json"
    thresholds_path.write_text(json.dumps(SYNTHETIC_THRESHOLDS, indent=2), encoding="utf-8")

    cal_thresh_map = {c: 0.2 if c != "No Finding" else 0.45 for c in NIH_15_CLASSES}
    cal_params = {
        "selected_method": "per_class_platt_scaling",
        "thresholds_by_method": {"per_class_platt_scaling": cal_thresh_map},
        "methods": {
            "per_class_platt_scaling": {
                "method": "per_class_platt_scaling",
                "parameters": {
                    c: {"scale": 0.8, "bias": -2.5 if c != "No Finding" else 0.2, "support_positive": 100}
                    for c in NIH_15_CLASSES
                },
            }
        },
    }
    cal_path = cal_dir / "calibration_parameters.json"
    cal_path.write_text(json.dumps(cal_params, indent=2), encoding="utf-8")

    img_name, img_bytes = synthetic_xray_png_bytes
    sample_img_path = ws / img_name
    sample_img_path.write_bytes(img_bytes)

    # Build aligned synthetic 384-d KB (6 clean chunks, zero restricted /ency/ URLs)
    embedder = DeterministicMockEmbedder(dim=384)
    sample_docs = [
        (
            "collapsed_lung_nlm_topic.txt",
            "Collapsed Lung (MedlinePlus Health Topic)",
            "https://medlineplus.gov/collapsedlung.html",
            "Atelectasis is the collapse of part or, much less commonly, all of a lung caused by blocked air passages.",
        ),
        (
            "atelectasis_clinical_overview.txt",
            "Atelectasis Clinical Educational Overview",
            "https://medlineplus.gov/collapsedlung.html",
            "Atelectasis reduces lung volume on chest radiography and may result from airway mucus plugging or compression.",
        ),
        (
            "pleural_disorders_nlm_topic.txt",
            "Pleural Disorders (MedlinePlus Health Topic)",
            "https://medlineplus.gov/pleuraldisorders.html",
            "Pleural effusion is a buildup of fluid around the lungs inside the pleural space between chest tissues.",
        ),
        (
            "pulmonary_edema_imaging_pmc13051549.txt",
            "Pulmonary edema imaging review",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC13051549/",
            "Pulmonary edema reflects abnormal alveolar or interstitial fluid buildup seen as Kerley B lines on CXR.",
        ),
        (
            "cardiomegaly_ctr_radiography_pmc5579422.txt",
            "Cardiomegaly radiographic CTR study",
            "https://pmc.ncbi.nlm.nih.gov/articles/PMC5579422/",
            "Cardiomegaly is assessed on PA chest radiography using cardiothoracic ratio enlargement above 0.50.",
        ),
        (
            "pneumonia_diagnosis_nhlbi_public_domain.txt",
            "Pneumonia Causes and Diagnosis (NHLBI)",
            "https://www.nhlbi.nih.gov/health/pneumonia/diagnosis",
            "Pneumonia causes lung alveoli to fill with fluid or pus, producing visible airspace opacity on chest X-rays.",
        ),
    ]

    meta_list = []
    vectors = []
    for idx, (fname, title, url, body) in enumerate(sample_docs):
        raw_p = kb_raw_dir / fname
        raw_p.write_text(f"Source title: {title}\nSource URL: {url}\n\n{body}\n", encoding="utf-8")
        vectors.append(embedder.encode_text(f"{title} {body}"))
        meta_list.append(
            {
                "chunk_id": f"synth-chunk-{idx:02d}",
                "document_id": f"synth-doc-{idx:02d}",
                "source_name": fname,
                "source_path": fname,
                "source_title": title,
                "source_url": url,
                "chunk_index": 0,
                "text": body,
            }
        )

    emb_path = kb_idx_dir / "medical_embeddings.npy"
    meta_path = kb_idx_dir / "medical_chunk_metadata.json"
    cfg_path = kb_idx_dir / "index_config.json"
    np.save(emb_path, np.stack(vectors).astype(np.float32))
    meta_path.write_text(json.dumps(meta_list, indent=2), encoding="utf-8")
    cfg_path.write_text(
        json.dumps(
            {
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "embedding_dimension": 384,
                "num_chunks": len(meta_list),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    settings = Settings(project_root=ws, device_preference="cpu")
    object.__setattr__(settings, "checkpoint_path", ckpt_path)
    object.__setattr__(settings, "classes_path", classes_path)
    object.__setattr__(settings, "thresholds_path", thresholds_path)
    object.__setattr__(settings, "calibration_parameters_path", cal_path)
    object.__setattr__(settings, "embeddings_path", emb_path)
    object.__setattr__(settings, "chunk_metadata_path", meta_path)
    object.__setattr__(settings, "index_config_path", cfg_path)
    object.__setattr__(settings, "raw_docs_dir", kb_raw_dir)
    object.__setattr__(settings, "upload_temp_dir", tmp_uploads_dir)

    return {
        "root": ws,
        "settings": settings,
        "sample_image_path": sample_img_path,
        "sample_image_bytes": img_bytes,
        "sample_image_name": img_name,
        "embedder": embedder,
        "ckpt_path": ckpt_path,
        "classes_path": classes_path,
        "thresholds_path": thresholds_path,
        "cal_path": cal_path,
        "emb_path": emb_path,
        "meta_path": meta_path,
        "cfg_path": cfg_path,
        "kb_raw_dir": kb_raw_dir,
        "tmp_uploads_dir": tmp_uploads_dir,
    }
