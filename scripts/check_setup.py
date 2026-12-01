"""Pre-flight verification helper for MedAgent local artifacts, Python packages, and Ollama."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings


def check_environment(allow_ollama_offline: bool = False) -> dict[str, Any]:
    """Verify required files, packages, frontend env, and Ollama daemon connectivity."""
    settings = get_settings()
    report: dict[str, Any] = {
        "project_root": str(settings.project_root),
        "python": sys.version.split()[0],
        "artifacts": {},
        "packages": {},
        "ollama": {},
        "status": "ok",
    }

    required_files = {
        "checkpoint": settings.checkpoint_path,
        "disease_classes": settings.classes_path,
        "optimal_thresholds": settings.thresholds_path,
        "embeddings": settings.embeddings_path,
        "chunk_metadata": settings.chunk_metadata_path,
        "index_config": settings.index_config_path,
        "frontend_package_json": settings.project_root / "frontend" / "package.json",
    }

    missing_files: list[str] = []
    for label, path in required_files.items():
        exists = path.is_file()
        report["artifacts"][label] = {
            "path": str(path),
            "exists": exists,
            "size_bytes": path.stat().st_size if exists else 0,
        }
        if not exists:
            missing_files.append(f"{label} ({path})")

    required_modules = ["fastapi", "uvicorn", "torch", "torchvision", "PIL", "fastembed", "numpy", "requests"]
    missing_modules: list[str] = []
    for mod in required_modules:
        try:
            importlib.import_module(mod)
            report["packages"][mod] = "ok"
        except Exception as exc:  # noqa: BLE001
            report["packages"][mod] = f"missing ({exc})"
            missing_modules.append(mod)

    try:
        session = requests.Session()
        session.trust_env = False
        resp = session.get(f"{settings.ollama_base_url}/api/tags", timeout=5.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        model_ok = any(m == settings.ollama_model or m.startswith(f"{settings.ollama_model}:") for m in models)
        report["ollama"] = {
            "reachable": True,
            "base_url": settings.ollama_base_url,
            "expected_model": settings.ollama_model,
            "model_available": model_ok,
            "installed_models": models,
        }
    except requests.RequestException as exc:
        report["ollama"] = {
            "reachable": False,
            "base_url": settings.ollama_base_url,
            "expected_model": settings.ollama_model,
            "error": str(exc),
        }
        if not allow_ollama_offline:
            missing_files.append(f"Ollama unreachable at {settings.ollama_base_url}")

    # Warn cleanly if NIH raw images folder is absent (not required to boot app, but noted for evaluation)
    nih_dir = settings.project_root / "data" / "raw" / "images"
    report["optional_raw_dataset_present"] = nih_dir.exists()
    report["env_example_present"] = (settings.project_root / ".env.example").is_file()

    if missing_files or missing_modules:
        report["status"] = "failed"
        report["missing_artifacts"] = missing_files
        report["missing_packages"] = missing_modules
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MedAgent setup, model weights, index, and Ollama.")
    parser.add_argument(
        "--allow-ollama-offline",
        action="store_true",
        help="Do not fail exit code if Ollama is currently stopped (app degrades gracefully).",
    )
    args = parser.parse_args()

    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    result = check_environment(allow_ollama_offline=args.allow_ollama_offline)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
