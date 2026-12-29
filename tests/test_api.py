"""API unit and integration tests for FastAPI endpoints in app.main (fresh-clone runnable)."""

from __future__ import annotations

import base64
from dataclasses import replace
from pathlib import Path

import pytest
import requests

pytest.importorskip("torch", reason="PyTorch is required for FastAPI classifier and Grad-CAM tests")
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.services.answer_generator import GroundedAnswerGenerator
from app.services.classifier import ChestXrayClassifier
from app.services.explainability import GradCAMExplainer
from app.services.pipeline import MedAgentPipeline
from app.services.retriever import MedicalKnowledgeRetriever

pytestmark = [pytest.mark.unit, pytest.mark.integration, pytest.mark.torch]


class _FakeHttpResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _StubOllamaTransport:
    """Controllable mock transport for testing online, offline, and guardrail paths."""

    def __init__(self) -> None:
        self.online = True
        self.next_answer: str | None = None

    def get(self, url: str, **_kwargs):
        if not self.online:
            raise requests.ConnectionError("Simulated offline Ollama host")
        if url.endswith("/api/version"):
            return _FakeHttpResponse({"version": "0.40.19"})
        if url.endswith("/api/tags"):
            return _FakeHttpResponse({"models": [{"name": "llama3.2:3b"}]})
        raise AssertionError(f"Unexpected GET url: {url}")

    def post(self, _url: str, json: dict, **_kwargs):
        if not self.online:
            raise requests.ConnectionError("Simulated offline Ollama host")
        user_msg = json["messages"][-1]["content"]
        if self.next_answer is not None:
            content = self.next_answer
        elif "atelectasis" in user_msg.lower():
            content = (
                "Atelectasis refers to the collapse of part or, less commonly, all of a lung [S1]. "
                "Please consult a qualified clinician."
            )
        else:
            content = (
                "Pleural effusion is a buildup of fluid around the lungs [S1]. "
                "Please consult a qualified clinician."
            )
        return _FakeHttpResponse({
            "model": "llama3.2:3b",
            "message": {"content": content},
            "total_duration": 1500000,
            "prompt_eval_count": 480,
            "eval_count": 30,
        })


@pytest.fixture(scope="module")
def sample_xray_bytes(synthetic_workspace: dict) -> tuple[str, bytes]:
    return synthetic_workspace["sample_image_name"], synthetic_workspace["sample_image_bytes"]


@pytest.fixture(scope="module")
def api_context(synthetic_workspace: dict, tmp_path_factory: pytest.TempPathFactory):
    base_settings = synthetic_workspace["settings"]
    temp_upload_dir = tmp_path_factory.mktemp("api_uploads")
    settings = replace(
        base_settings,
        ollama_max_retries=1,
        ollama_retry_backoff_seconds=0.0,
    )
    object.__setattr__(settings, "upload_temp_dir", temp_upload_dir)

    stub = _StubOllamaTransport()
    clf = ChestXrayClassifier(settings=settings)
    exp = GradCAMExplainer(clf)
    ret = MedicalKnowledgeRetriever(settings=settings, embedding_model=synthetic_workspace["embedder"])
    gen = GroundedAnswerGenerator(settings=settings, http_post=stub.post, http_get=stub.get)
    pipeline = MedAgentPipeline(
        settings=settings,
        classifier=clf,
        explainer=exp,
        retriever=ret,
        answer_generator=gen,
    )
    app = create_app(settings=settings, pipeline=pipeline)
    with TestClient(app) as client:
        yield client, stub, temp_upload_dir, settings, pipeline


def _assert_no_temp_uploads(upload_dir: Path) -> None:
    if upload_dir.exists():
        leftovers = [p.name for p in upload_dir.iterdir()]
        assert leftovers == [], f"Leftover temp upload files detected: {leftovers}"


def test_1_health_endpoint(api_context) -> None:
    client, stub, temp_dir, _, _ = api_context
    stub.online = True
    stub.next_answer = None

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["retriever_loaded"] is True
    assert body["ollama"]["reachable"] is True
    assert body["ollama"]["model_available"] is True
    assert "NOT a clinical diagnosis" in body["disclaimer"]

    # Health still reports 200 ok with reachable=False when Ollama is down
    stub.online = False
    resp_off = client.get("/health")
    assert resp_off.status_code == 200
    assert resp_off.json()["ollama"]["reachable"] is False
    stub.online = True
    _assert_no_temp_uploads(temp_dir)


def test_2_model_info_endpoint(api_context) -> None:
    client, _, temp_dir, _, pipeline = api_context
    expected_chunks = len(pipeline.retriever.metadata)
    expected_docs = len({m["source_name"] for m in pipeline.retriever.metadata})
    resp = client.get("/model-info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"]["num_classes"] == 15
    assert body["model"]["normalization"]["mean"] == [0.5]
    assert body["model"]["normalization"]["std"] == [0.5]
    assert body["knowledge_base"]["number_of_chunks"] == expected_chunks
    assert len(body["knowledge_base"]["documents"]) == expected_docs
    assert any("uncalibrated" in lim.lower() for lim in body["limitations"])
    _assert_no_temp_uploads(temp_dir)


def test_3_predict_endpoint_and_upload_validation(api_context, sample_xray_bytes, tmp_path: Path) -> None:
    client, _, temp_dir, settings, pipeline = api_context
    img_name, img_bytes = sample_xray_bytes

    # Valid X-ray image
    resp = client.post(
        "/predict",
        files={"file": (img_name, img_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["image_filename"] == img_name
    assert len(body["predictions"]) == 15
    assert 0.0 <= body["top_probability"] <= 1.0
    assert body["model_metadata"]["num_classes"] == 15
    _assert_no_temp_uploads(temp_dir)

    # Path traversal characters sanitized in reported filename
    resp_san = client.post(
        "/predict",
        files={"file": ("../../bad path?.png", img_bytes, "image/png")},
    )
    assert resp_san.status_code == 200
    assert "/" not in resp_san.json()["image_filename"]
    assert ".." not in resp_san.json()["image_filename"]
    _assert_no_temp_uploads(temp_dir)

    # Corrupt non-image payload disguised as .png -> 400
    resp_bad = client.post(
        "/predict",
        files={"file": ("corrupt.png", b"definitely not a png image", "image/png")},
    )
    assert resp_bad.status_code == 400
    assert resp_bad.json()["error_type"] == "InvalidImageError"
    _assert_no_temp_uploads(temp_dir)

    # Empty upload -> 400
    resp_empty = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert resp_empty.status_code == 400
    assert resp_empty.json()["error_type"] == "InvalidImageError"
    _assert_no_temp_uploads(temp_dir)

    # Unsupported extension -> 415
    resp_pdf = client.post(
        "/predict",
        files={"file": ("report.pdf", b"%PDF-1.4 sample", "application/pdf")},
    )
    assert resp_pdf.status_code == 415
    assert resp_pdf.json()["error_type"] == "UnsupportedFileTypeError"
    _assert_no_temp_uploads(temp_dir)

    # Oversized upload against small limit -> 413
    small_temp_dir = tmp_path / "small_uploads"
    small_settings = replace(settings, max_upload_bytes=128)
    object.__setattr__(small_settings, "upload_temp_dir", small_temp_dir)
    small_app = create_app(settings=small_settings, pipeline=pipeline)
    with TestClient(small_app) as small_client:
        resp_big = small_client.post(
            "/predict",
            files={"file": (img_name, img_bytes, "image/png")},
        )
        assert resp_big.status_code == 413
        assert resp_big.json()["error_type"] == "FileTooLargeError"
    _assert_no_temp_uploads(small_temp_dir)


def test_4_explain_endpoint(api_context, sample_xray_bytes) -> None:
    client, _, temp_dir, _, _ = api_context
    img_name, img_bytes = sample_xray_bytes

    resp = client.post(
        "/explain",
        files={"file": (img_name, img_bytes, "image/png")},
        data={"target_class": "Effusion"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["image_filename"] == img_name
    assert body["target_class"] == "Effusion"
    assert body["hooks_cleaned"] is True
    assert body["heatmap_shape"] == [224, 224]
    decoded_png = base64.b64decode(body["overlay_base64"])
    assert decoded_png.startswith(b"\x89PNG")
    _assert_no_temp_uploads(temp_dir)

    # Invalid target class -> 400
    resp_bad = client.post(
        "/explain",
        files={"file": (img_name, img_bytes, "image/png")},
        data={"target_class": "InvalidDiseaseName"},
    )
    assert resp_bad.status_code == 400
    assert resp_bad.json()["error_type"] == "InvalidTargetClassError"
    _assert_no_temp_uploads(temp_dir)


def test_5_retrieve_endpoint(api_context) -> None:
    client, _, temp_dir, _, pipeline = api_context
    expected_chunks = len(pipeline.retriever.metadata)

    resp = client.post("/retrieve", json={"query": "What is atelectasis?", "top_k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["top_k"] == 3
    assert len(body["results"]) == 3
    assert any("atelectasis" in item["source_name"].lower() or "collapsed_lung" in item["source_name"].lower() for item in body["results"])
    assert body["knowledge_base"]["number_of_chunks"] == expected_chunks

    # Whitespace-only query -> 400 EmptyQueryError
    resp_ws = client.post("/retrieve", json={"query": "   ", "top_k": 3})
    assert resp_ws.status_code == 400
    assert resp_ws.json()["error_type"] == "EmptyQueryError"

    # Empty query rejected by schema validation -> 422
    resp_empty = client.post("/retrieve", json={"query": "", "top_k": 3})
    assert resp_empty.status_code == 422
    _assert_no_temp_uploads(temp_dir)


def test_6_ask_endpoint_supported_oos_and_offline(api_context) -> None:
    client, stub, temp_dir, _, _ = api_context
    stub.online = True
    stub.next_answer = None

    # Supported query with valid citation
    resp = client.post("/ask", json={"question": "What is atelectasis?", "top_k": 4})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["citation_check"]["all_identifiers_valid"] is True
    assert body["citation_check"]["valid_ids"] == ["S1"]
    assert "S1" in body["sources"]
    assert any("knowledge base" in lim.lower() for lim in body["limitations"])

    # Out-of-scope confabulation attempt blocked by guardrails
    stub.next_answer = "The typical starting dosage of metformin for diabetes is 500 mg daily."
    resp_oos = client.post(
        "/ask",
        json={"question": "What is the dosage of metformin for diabetes?", "top_k": 4},
    )
    assert resp_oos.status_code == 200
    body_oos = resp_oos.json()
    assert body_oos["status"] == "ok"
    assert any("oos_confabulation_blocked" in t for t in body_oos["guardrails_triggered"])
    assert "insufficient" in body_oos["answer"].lower()
    assert "500 mg" not in body_oos["answer"]
    stub.next_answer = None

    # Ollama offline graceful degradation
    stub.online = False
    resp_off = client.post("/ask", json={"question": "What is pleural effusion?", "top_k": 3})
    assert resp_off.status_code == 200
    body_off = resp_off.json()
    assert body_off["status"] == "llm_offline"
    assert body_off["model"] is None
    assert len(body_off["warnings"]) >= 1
    assert body_off["citation_check"]["all_identifiers_valid"] is True
    stub.online = True
    _assert_no_temp_uploads(temp_dir)


def test_7_analyze_endpoint_and_cors_headers(api_context, sample_xray_bytes) -> None:
    client, stub, temp_dir, _, _ = api_context
    stub.online = True
    stub.next_answer = None
    img_name, img_bytes = sample_xray_bytes

    resp = client.post(
        "/analyze",
        files={"file": (img_name, img_bytes, "image/png")},
        data={
            "question": "What is pleural effusion?",
            "explain_class": "Effusion",
            "include_gradcam": "true",
            "top_k": "5",
        },
        headers={"Origin": "http://localhost:5173"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    body = resp.json()
    assert body["project"] == "MedAgent"
    assert body["input"]["image_filename"] == img_name
    assert len(body["model_predictions"]["predictions"]) == 15
    assert body["explainability"]["target_class"] == "Effusion"
    assert body["explainability"]["hooks_cleaned"] is True
    assert base64.b64decode(body["explainability"]["overlay_base64"]).startswith(b"\x89PNG")
    assert len(body["retrieved_evidence"]) == 5
    assert body["generated_answer"]["status"] == "ok"
    assert body["generated_answer"]["citation_validation"]["valid_ids"] == ["S1"]
    assert len(body["limitations"]) >= 3
    _assert_no_temp_uploads(temp_dir)

    # Disallowed origin must not receive Access-Control-Allow-Origin
    resp_evil_cors = client.post(
        "/analyze",
        files={"file": (img_name, img_bytes, "image/png")},
        data={"include_gradcam": "false", "top_k": "3"},
        headers={"Origin": "https://evil.example"},
    )
    assert resp_evil_cors.status_code == 200
    assert resp_evil_cors.headers.get("access-control-allow-origin") is None
    assert resp_evil_cors.json()["explainability"] is None
    _assert_no_temp_uploads(temp_dir)


def test_8_chat_route_and_gradcam_plusplus(api_context, sample_xray_bytes) -> None:
    client, stub, temp_dir, _, _ = api_context
    stub.online = True
    stub.next_answer = None
    img_name, img_bytes = sample_xray_bytes

    # POST /chat accepts both `query` and `question`
    resp_chat = client.post("/chat", json={"query": "What is atelectasis?", "top_k": 4})
    assert resp_chat.status_code == 200
    body_chat = resp_chat.json()
    assert body_chat["status"] == "ok"
    assert body_chat["citation_check"]["all_identifiers_valid"] is True
    assert "S1" in body_chat["sources"]

    # POST /explain with method="gradcam++"
    resp_gpp = client.post(
        "/explain",
        files={"file": (img_name, img_bytes, "image/png")},
        data={"target_class": "Effusion", "method": "gradcam++"},
    )
    assert resp_gpp.status_code == 200
    body_gpp = resp_gpp.json()
    assert body_gpp["method"] == "Grad-CAM++"
    assert body_gpp["target_class"] == "Effusion"
    assert body_gpp["hooks_cleaned"] is True
    assert base64.b64decode(body_gpp["overlay_base64"]).startswith(b"\x89PNG")
    _assert_no_temp_uploads(temp_dir)


def test_9_missing_index_mode_and_calibration_separation(
    api_context,
    sample_xray_bytes,
    synthetic_workspace: dict,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Verify raw vs calibrated separation in /predict and graceful startup when vector index is missing."""
    client, _, temp_dir, settings, _ = api_context
    img_name, img_bytes = sample_xray_bytes

    # 1. Raw vs calibrated score separation when calibration_parameters.json is present
    resp_pred = client.post("/predict", files={"file": (img_name, img_bytes, "image/png")})
    assert resp_pred.status_code == 200
    pred_body = resp_pred.json()
    first = pred_body["predictions"][0]
    assert first["score_type"] == "raw_uncalibrated_sigmoid"
    assert 0.0 <= first["probability"] <= 1.0
    if settings.calibration_parameters_path.is_file():
        assert isinstance(first["calibrated_probability"], float)
        assert isinstance(first["calibrated_threshold"], float)
        assert isinstance(first["calibrated_positive"], bool)
        assert pred_body["model_metadata"]["calibration"]["available"] is True

    # 2. Missing vector index mode: FastAPI still starts, /health reports degraded, /predict works, /analyze degrades cleanly
    missing_emb = tmp_path / "missing_index" / "medical_embeddings.npy"
    monkeypatch.setenv("MEDAGENT_PROJECT_ROOT", str(synthetic_workspace["root"]))
    monkeypatch.setenv("MEDAGENT_DEVICE", "cpu")
    monkeypatch.setenv("MEDAGENT_EMBEDDINGS_PATH", str(missing_emb))
    monkeypatch.setenv("MEDAGENT_TEMP_DIR", str(tmp_path / "degraded_uploads"))
    degraded_settings = get_settings()
    degraded_app = create_app(settings=degraded_settings)
    with TestClient(degraded_app) as dclient:
        h_resp = dclient.get("/health")
        assert h_resp.status_code == 200
        h_body = h_resp.json()
        assert h_body["status"] == "degraded"
        assert h_body["model_loaded"] is True
        assert h_body["retriever_loaded"] is False

        r_resp = dclient.post("/retrieve", json={"query": "atelectasis", "top_k": 3})
        assert r_resp.status_code == 503
        assert r_resp.json()["error_type"] == "IndexNotFoundError"

        a_resp = dclient.post(
            "/analyze",
            files={"file": (img_name, img_bytes, "image/png")},
            data={"question": "What is atelectasis?", "include_gradcam": "false", "top_k": "3"},
        )
        assert a_resp.status_code == 200
        a_body = a_resp.json()
        assert len(a_body["model_predictions"]["predictions"]) == 15
        assert a_body["retrieved_evidence"] == []
        assert any("Retriever unavailable" in w for w in a_body["warnings"])
    _assert_no_temp_uploads(temp_dir)


def test_10_logging_privacy_no_phi_or_temp_paths_and_prompt_scope(
    api_context,
    sample_xray_bytes,
    caplog,
) -> None:
    """Verify logs omit filenames/temp paths/PII and SYSTEM_PROMPT reflects expanded KB scope."""
    import logging
    from app.services.answer_generator import SYSTEM_PROMPT

    assert "only Atelectasis and Pleural Effusion" not in SYSTEM_PROMPT

    client, stub, temp_dir, _, _ = api_context
    stub.online = True
    stub.next_answer = None
    _, img_bytes = sample_xray_bytes
    sensitive_name = "Patient_JohnDoe_MRN9981_cxr.png"

    with caplog.at_level(logging.INFO):
        resp_p = client.post("/predict", files={"file": (sensitive_name, img_bytes, "image/png")})
        assert resp_p.status_code == 200
        resp_a = client.post(
            "/analyze",
            files={"file": (sensitive_name, img_bytes, "image/png")},
            data={"question": "What is pulmonary edema?", "include_gradcam": "true", "top_k": "3"},
        )
        assert resp_a.status_code == 200
        assert resp_a.json()["explainability"]["score_type"] == "raw_uncalibrated_sigmoid"

    log_blob = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "event=http_request" in log_blob
    assert "JohnDoe" not in log_blob
    assert "MRN9981" not in log_blob
    assert sensitive_name not in log_blob
    assert str(temp_dir) not in log_blob
    _assert_no_temp_uploads(temp_dir)
