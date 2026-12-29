"""End-to-end MedAgent pipeline orchestrating classification, Grad-CAM, retrieval, and QA."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import (
    DISCLAIMER_TEXT,
    GRADCAM_DISCLAIMER,
    KB_LIMITATION_TEXT,
    Settings,
    get_settings,
)
from app.services.answer_generator import GroundedAnswerGenerator
from app.services.classifier import ChestXrayClassifier
from app.services.explainability import GradCAMExplainer
from app.services.retriever import IndexNotFoundError, MedicalKnowledgeRetriever


class MedAgentPipeline:
    """Coordinates independent MedAgent services while keeping predictions, evidence, and LLM text separate."""

    def __init__(
        self,
        settings: Settings | None = None,
        classifier: ChestXrayClassifier | None = None,
        explainer: GradCAMExplainer | None = None,
        retriever: MedicalKnowledgeRetriever | None = None,
        answer_generator: GroundedAnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.classifier = classifier or ChestXrayClassifier(settings=self.settings)
        self.explainer = explainer or GradCAMExplainer(self.classifier)
        self.retriever_startup_error: str | None = None
        if retriever is not None:
            self.retriever = retriever
        else:
            try:
                self.retriever = MedicalKnowledgeRetriever(settings=self.settings)
            except IndexNotFoundError as exc:
                self.retriever_startup_error = str(exc)
                self.retriever = MedicalKnowledgeRetriever(settings=self.settings, load_on_init=False)
        self.answer_generator = answer_generator or GroundedAnswerGenerator(settings=self.settings)

    def _build_retrieval_query(
        self,
        user_question: str | None,
        positive_labels: list[str],
        top_class: str,
    ) -> str:
        if user_question and user_question.strip():
            return user_question.strip()
        if positive_labels:
            return "General medical information about " + ", ".join(positive_labels[:3])
        return f"General medical information about {top_class}"

    def analyze(
        self,
        image_path: str | Path,
        user_question: str | None = None,
        explain_class: str | None = None,
        include_gradcam: bool = True,
        top_k: int | None = None,
        save_overlay_path: str | Path | None = None,
        explain_method: str = "gradcam",
    ) -> dict[str, Any]:
        """Run full pipeline while isolating model outputs, retrieved sources, and LLM synthesis."""
        warnings_list: list[str] = []

        # 1. Classification
        prediction, image_tensor, gray_pil = self.classifier.predict_with_internals(image_path)

        # 2. Grad-CAM / Grad-CAM++ Explainability (hooks guaranteed removed in finally)
        explainability_payload: dict[str, Any] | None = None
        if include_gradcam:
            target_cls = explain_class or prediction["top_class"]
            gcam = self.explainer.generate_gradcam_from_inputs(
                image_tensor=image_tensor,
                gray_pil=gray_pil,
                target_class=target_cls,
                save_overlay_path=save_overlay_path,
                method=explain_method,
            )
            explainability_payload = {
                "method": gcam["method"],
                "target_layer": gcam["target_layer"],
                "target_class": gcam["target_class"],
                "class_index": gcam["class_index"],
                "probability": gcam["probability"],
                "threshold": gcam["threshold"],
                "score_type": "raw_uncalibrated_sigmoid",
                "heatmap_shape": gcam["heatmap_shape"],
                "heatmap_stats": gcam["heatmap_stats"],
                "overlay_base64": gcam["overlay_base64"],
                "saved_overlay_path": gcam["saved_overlay_path"],
                "hooks_cleaned": gcam["hooks_cleaned"],
                "attribution_note": gcam["attribution_note"],
            }

        # 3. Knowledge Retrieval
        retrieval_query = self._build_retrieval_query(
            user_question=user_question,
            positive_labels=prediction["positive_labels"],
            top_class=prediction["top_class"],
        )
        k_val = self.settings.default_top_k if top_k is None else top_k

        evidence: list[dict[str, Any]] = []
        try:
            evidence = self.retriever.retrieve(retrieval_query, top_k=k_val)
        except IndexNotFoundError as exc:
            warnings_list.append(f"Retriever unavailable: {exc}")

        # 4. Grounded Answer Generation (graceful degradation if Ollama is offline)
        generation = self.answer_generator.generate_answer(
            query=retrieval_query,
            evidence=evidence,
            allow_offline_fallback=True,
        )
        if generation.get("warnings"):
            warnings_list.extend(generation["warnings"])
        if not generation["citation_check"]["all_identifiers_valid"]:
            warnings_list.append("Answer contained unverified citation identifiers prior to filtering.")

        # Always keep model outputs, retrieved sources, and generated text cleanly separated.
        return {
            "project": "MedAgent",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "input": {
                "image_filename": Path(image_path).name,
                "user_question": user_question.strip() if user_question else None,
                "retrieval_query": retrieval_query,
            },
            "model_predictions": {
                "predictions": prediction["predictions"],
                "positive_labels": prediction["positive_labels"],
                "top_class": prediction["top_class"],
                "top_probability": prediction["top_probability"],
            },
            "explainability": explainability_payload,
            "retrieved_evidence": evidence,
            "generated_answer": {
                "status": generation["status"],
                "answer": generation["answer"],
                "citation_validation": generation["citation_check"],
                "guardrails_triggered": generation["guardrails_triggered"],
                "model": generation["model"],
                "generation_metrics": generation["generation_metrics"],
            },
            "warnings": warnings_list,
            "limitations": [
                DISCLAIMER_TEXT,
                GRADCAM_DISCLAIMER,
                KB_LIMITATION_TEXT,
                "Thresholds come from validation-set F1 selection (optimal_thresholds.json); raw classifier sigmoids are uncalibrated (validation-fitted Platt scores are returned separately when available).",
            ],
            "metadata": {
                "model": prediction["model_metadata"],
                "knowledge_base": self.retriever.get_index_metadata(),
            },
        }
