"""Reusable service modules for MedAgent classification, XAI, RAG, and orchestration."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ChestXrayClassifier": ("app.services.classifier", "ChestXrayClassifier"),
    "InvalidImageError": ("app.services.classifier", "InvalidImageError"),
    "ModelLoadError": ("app.services.classifier", "ModelLoadError"),
    "GradCAMExplainer": ("app.services.explainability", "GradCAMExplainer"),
    "InvalidTargetClassError": ("app.services.explainability", "InvalidTargetClassError"),
    "EmptyQueryError": ("app.services.retriever", "EmptyQueryError"),
    "IndexIntegrityError": ("app.services.retriever", "IndexIntegrityError"),
    "IndexNotFoundError": ("app.services.retriever", "IndexNotFoundError"),
    "MedicalKnowledgeRetriever": ("app.services.retriever", "MedicalKnowledgeRetriever"),
    "GroundedAnswerGenerator": ("app.services.answer_generator", "GroundedAnswerGenerator"),
    "LLMServiceUnavailableError": ("app.services.answer_generator", "LLMServiceUnavailableError"),
    "MedAgentPipeline": ("app.services.pipeline", "MedAgentPipeline"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'app.services' has no attribute {name!r}")
    mod_name, attr_name = _EXPORTS[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr_name)
