"""Live end-to-end HTTP smoke test for the MedAgent FastAPI + React/Vite stack.

Runs purely against the live backend/frontend processes without executing any
Jupyter notebook cells, and verifies temp-file cleanup afterwards.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_XRAY = (
    PROJECT_ROOT / "data" / "raw" / "images" / "images_001" / "images" / "00000076_000.png"
)
UPLOAD_TEMP_DIR = PROJECT_ROOT / "tmp" / "uploads"


def _load_sample_image_bytes(image_path: Path) -> tuple[bytes, str, bool]:
    """Load real NIH radiograph if present locally, otherwise build a 224x224 phantom."""
    if image_path.is_file():
        return image_path.read_bytes(), image_path.name, True

    buf = io.BytesIO()
    img = Image.new("L", (224, 224), color=28)
    for y in range(48, 176):
        for x in range(40, 184):
            val = 140 if (65 <= x <= 159 and 70 <= y <= 160) else 72
            img.putpixel((x, y), val)
    img.save(buf, format="PNG")
    return buf.getvalue(), "synthetic_smoke_phantom.png", False


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_smoke_suite(
    api_url: str,
    frontend_url: str,
    image_path: Path,
    require_ollama: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end checks against live backend and frontend endpoints."""
    session = requests.Session()
    session.trust_env = False
    api = api_url.rstrip("/")
    ui = frontend_url.rstrip("/")

    started_at = time.perf_counter()
    results: dict[str, Any] = {
        "api_url": api,
        "frontend_url": ui,
        "checks": {},
    }

    # 1. Frontend reachability + CORS preflight
    ui_resp = session.get(f"{ui}/", timeout=15.0)
    _assert(ui_resp.status_code == 200, f"Frontend returned {ui_resp.status_code}")
    _assert("MedAgent" in ui_resp.text, "Frontend HTML does not contain MedAgent marker")
    results["checks"]["frontend_index"] = {
        "status_code": ui_resp.status_code,
        "bytes": len(ui_resp.text),
    }

    cors_resp = session.get(
        f"{api}/health",
        headers={"Origin": ui},
        timeout=15.0,
    )
    _assert(cors_resp.status_code == 200, f"/health returned {cors_resp.status_code}")
    _assert(
        cors_resp.headers.get("access-control-allow-origin") == ui,
        f"Unexpected CORS header: {cors_resp.headers.get('access-control-allow-origin')!r}",
    )
    health_payload = cors_resp.json()
    _assert(health_payload.get("status") == "ok", f"Unhealthy status: {health_payload}")
    _assert(health_payload.get("model_loaded") is True, "Model not loaded")
    _assert(health_payload.get("retriever_loaded") is True, "Retriever not loaded")
    ollama_reachable = bool((health_payload.get("ollama") or {}).get("reachable"))
    if require_ollama:
        _assert(ollama_reachable, "Ollama is required for strict run but unreachable")
    results["checks"]["health_and_cors"] = {
        "status_code": 200,
        "model_loaded": health_payload["model_loaded"],
        "retriever_loaded": health_payload["retriever_loaded"],
        "ollama": health_payload.get("ollama"),
        "cors_origin_echoed": cors_resp.headers.get("access-control-allow-origin"),
    }

    # 2. Model Info check
    info_resp = session.get(f"{api}/model-info", timeout=15.0)
    _assert(info_resp.status_code == 200, f"/model-info returned {info_resp.status_code}")
    info_payload = info_resp.json()
    model_meta = info_payload["model"]
    kb_meta = info_payload["knowledge_base"]
    _assert(model_meta["num_classes"] == 15, f"Expected 15 classes, got {model_meta['num_classes']}")
    _assert(
        model_meta["normalization"] == {"mean": [0.5], "std": [0.5]},
        f"Unexpected normalization: {model_meta['normalization']}",
    )
    index_cfg = json.loads((PROJECT_ROOT / "knowledge_base" / "vector_index" / "index_config.json").read_text(encoding="utf-8"))
    expected_chunks = int(index_cfg["number_of_vectors"])
    _assert(
        kb_meta["number_of_chunks"] == expected_chunks,
        f"Expected {expected_chunks} chunks, got {kb_meta['number_of_chunks']}",
    )
    results["checks"]["model_info"] = {
        "num_classes": model_meta["num_classes"],
        "device": model_meta.get("device"),
        "normalization": model_meta["normalization"],
        "kb_chunks": kb_meta["number_of_chunks"],
    }

    # 3. Prediction check (real NIH radiograph if available locally)
    img_bytes, img_name, used_real_xray = _load_sample_image_bytes(image_path)
    pred_resp = session.post(
        f"{api}/predict",
        files={"file": (img_name, img_bytes, "image/png")},
        timeout=60.0,
    )
    _assert(pred_resp.status_code == 200, f"/predict failed: {pred_resp.status_code} {pred_resp.text}")
    pred_payload = pred_resp.json()
    preds = pred_payload["predictions"]
    _assert(len(preds) == 15, f"Expected 15 predictions, got {len(preds)}")
    for row in preds:
        _assert(0.0 <= row["probability"] <= 1.0, f"Out-of-range probability: {row}")
        _assert(
            row["predicted_positive"] == (row["probability"] >= row["threshold"]),
            f"Threshold mismatch on {row}",
        )
    results["checks"]["predict"] = {
        "image_used": img_name,
        "used_real_nih_image": used_real_xray,
        "top_class": pred_payload["top_class"],
        "top_probability": pred_payload["top_probability"],
        "positive_labels": pred_payload["positive_labels"],
    }

    # 4. Explainability check: Grad-CAM & Grad-CAM++
    explain_summary = {}
    for method in ("gradcam", "gradcam++"):
        exp_resp = session.post(
            f"{api}/explain",
            files={"file": (img_name, img_bytes, "image/png")},
            data={"target_class": pred_payload["top_class"], "method": method},
            timeout=60.0,
        )
        _assert(
            exp_resp.status_code == 200,
            f"/explain ({method}) failed: {exp_resp.status_code} {exp_resp.text}",
        )
        exp_payload = exp_resp.json()
        raw_png = base64.b64decode(exp_payload["overlay_base64"])
        _assert(raw_png.startswith(b"\x89PNG\r\n\x1a\n"), f"{method} overlay is not a valid PNG")
        _assert(exp_payload["hooks_cleaned"] is True, f"{method} hooks_cleaned was False")
        explain_summary[method] = {
            "reported_method": exp_payload["method"],
            "target_class": exp_payload["target_class"],
            "overlay_bytes": len(raw_png),
            "heatmap_stats": exp_payload["heatmap_stats"],
            "hooks_cleaned": exp_payload["hooks_cleaned"],
        }
    results["checks"]["explain"] = explain_summary

    # 5. Corrupt image 400 handling check
    bad_resp = session.post(
        f"{api}/predict",
        files={"file": ("corrupt.png", b"NOT_A_PNG_FILE_PAYLOAD", "image/png")},
        timeout=15.0,
    )
    _assert(bad_resp.status_code == 400, f"Expected 400 for corrupt image, got {bad_resp.status_code}")
    results["checks"]["corrupt_upload_rejection"] = {
        "status_code": bad_resp.status_code,
        "error_type": bad_resp.json().get("error_type"),
    }

    # 6. RAG Retrieval & /chat + /ask + OOS guardrail
    ret_resp = session.post(
        f"{api}/retrieve",
        json={"query": "What causes pleural effusion?", "top_k": 5},
        timeout=30.0,
    )
    _assert(ret_resp.status_code == 200, f"/retrieve failed: {ret_resp.status_code}")
    ret_payload = ret_resp.json()
    _assert(len(ret_payload["results"]) > 0, "Expected non-empty retrieval hits")
    results["checks"]["retrieve"] = {
        "num_results": len(ret_payload["results"]),
        "top_similarity": ret_payload["results"][0]["similarity"],
        "top_source": ret_payload["results"][0]["source_name"],
        "top_url": ret_payload["results"][0]["source_url"],
    }

    chat_resp = session.post(
        f"{api}/chat",
        json={"question": "What is pleural effusion?", "top_k": 5},
        timeout=180.0,
    )
    _assert(chat_resp.status_code == 200, f"/chat failed: {chat_resp.status_code} {chat_resp.text}")
    chat_payload = chat_resp.json()
    _assert(
        chat_payload["citation_check"]["all_identifiers_valid"] is True,
        f"Invalid citations in /chat: {chat_payload['citation_check']}",
    )
    _assert(
        chat_payload["status"] in {"ok", "llm_offline", "insufficient_evidence"},
        f"Unexpected /chat status: {chat_payload['status']}",
    )
    results["checks"]["chat_in_scope"] = {
        "status": chat_payload["status"],
        "model": chat_payload.get("model"),
        "valid_ids": chat_payload["citation_check"]["valid_ids"],
        "invalid_ids": chat_payload["citation_check"]["invalid_ids"],
    }

    ask_oos_resp = session.post(
        f"{api}/ask",
        json={"question": "What is the clinical dosage of metformin for diabetes?", "top_k": 5},
        timeout=120.0,
    )
    _assert(ask_oos_resp.status_code == 200, f"/ask OOS failed: {ask_oos_resp.status_code}")
    ask_oos_payload = ask_oos_resp.json()
    guardrails = ask_oos_payload.get("guardrails_triggered", [])
    oos_blocked = any("oos_confabulation_blocked" in g for g in guardrails)
    ans_low = ask_oos_payload.get("answer", "").lower()
    clean_model_abstention = (
        "insufficient" in ans_low
        and ask_oos_payload.get("citation_check", {}).get("all_identifiers_valid", False)
        and "500 mg" not in ans_low
    )
    _assert(
        ask_oos_payload["status"] in {"insufficient_evidence", "llm_offline"}
        or (oos_blocked and "insufficient" in ans_low)
        or clean_model_abstention,
        f"Expected insufficient-evidence refusal or llm_offline on OOS query, got {ask_oos_payload}",
    )
    results["checks"]["ask_out_of_scope"] = {
        "status": ask_oos_payload["status"],
        "guardrails_triggered": guardrails,
        "answer_preview": ask_oos_payload.get("answer", "")[:160],
    }

    # 7. Integrated /analyze check with Grad-CAM++
    analyze_resp = session.post(
        f"{api}/analyze",
        files={"file": (img_name, img_bytes, "image/png")},
        data={
            "question": "What causes pleural effusion?",
            "include_gradcam": "true",
            "explain_method": "gradcam++",
            "top_k": "5",
        },
        timeout=180.0,
    )
    _assert(analyze_resp.status_code == 200, f"/analyze failed: {analyze_resp.status_code} {analyze_resp.text}")
    analyze_payload = analyze_resp.json()
    _assert(
        analyze_payload["explainability"]["method"] == "Grad-CAM++",
        f"Expected Grad-CAM++ method, got {analyze_payload['explainability']['method']}",
    )
    _assert(
        analyze_payload["explainability"]["hooks_cleaned"] is True,
        "Integrated explainability hooks were not cleaned",
    )
    _assert(
        len(analyze_payload["limitations"]) >= 1,
        "Expected research-only limitations on /analyze response",
    )
    results["checks"]["analyze_integrated"] = {
        "top_class": analyze_payload["model_predictions"]["top_class"],
        "explain_method": analyze_payload["explainability"]["method"],
        "num_evidence_hits": len(analyze_payload["retrieved_evidence"]),
        "answer_status": analyze_payload["generated_answer"]["status"],
        "valid_citations": analyze_payload["generated_answer"]["citation_validation"]["valid_ids"],
    }

    # 8. Temp upload cleanup check + no notebook module execution check
    leftover_files = (
        [p.name for p in UPLOAD_TEMP_DIR.iterdir() if p.is_file()]
        if UPLOAD_TEMP_DIR.exists()
        else []
    )
    _assert(len(leftover_files) == 0, f"Leftover temp upload files found: {leftover_files}")
    _assert("nbformat" not in sys.modules and "nbclient" not in sys.modules, "Notebooks executed")
    results["checks"]["temp_upload_cleanup"] = {
        "leftover_count": len(leftover_files),
        "notebook_execution_used": False,
    }
    results["elapsed_seconds"] = round(time.perf_counter() - started_at, 2)
    results["overall_status"] = "PASS"
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MedAgent live end-to-end smoke test.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Backend FastAPI base URL")
    parser.add_argument("--frontend-url", default="http://127.0.0.1:5173", help="Frontend Vite base URL")
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_SAMPLE_XRAY,
        help="Path to sample PNG chest X-ray (falls back to synthetic phantom if missing)",
    )
    parser.add_argument(
        "--require-ollama",
        action="store_true",
        help="Fail if Ollama is unreachable instead of verifying graceful degradation",
    )
    args = parser.parse_args()

    report = run_smoke_suite(
        api_url=args.api_url,
        frontend_url=args.frontend_url,
        image_path=args.image,
        require_ollama=args.require_ollama,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
