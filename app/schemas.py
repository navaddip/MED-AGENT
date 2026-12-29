"""Pydantic schemas defining MedAgent domain and FastAPI request/response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    retriever_loaded: bool
    ollama: dict[str, Any]
    disclaimer: str


class ModelInfoResponse(BaseModel):
    model: dict[str, Any]
    knowledge_base: dict[str, Any]
    limitations: list[str]


class DiseasePrediction(BaseModel):
    disease: str
    probability: float
    threshold: float
    predicted_positive: bool
    score_type: str = "raw_uncalibrated_sigmoid"
    calibrated_probability: float | None = None
    calibrated_threshold: float | None = None
    calibrated_positive: bool | None = None


class PredictResponse(BaseModel):
    image_filename: str
    top_class: str
    top_probability: float
    positive_labels: list[str]
    predictions: list[DiseasePrediction]
    model_metadata: dict[str, Any]
    limitations: list[str]


class ExplainResponse(BaseModel):
    image_filename: str
    method: str
    target_layer: str
    target_class: str
    class_index: int
    probability: float
    threshold: float
    score_type: str = "raw_uncalibrated_sigmoid"
    heatmap_shape: list[int]
    heatmap_stats: dict[str, float]
    overlay_base64: str
    hooks_cleaned: bool
    attribution_note: str


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


class RetrievedPassage(BaseModel):
    rank: int
    similarity: float
    chunk_id: str
    document_id: str
    source_name: str
    source_path: str
    source_url: str | None = None
    chunk_index: int
    text: str


class RetrieveResponse(BaseModel):
    query: str
    top_k: int
    results: list[RetrievedPassage]
    knowledge_base: dict[str, Any]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatRequest(BaseModel):
    """Flexible chat request accepting either `question` or `query`."""

    question: str | None = Field(default=None, max_length=1000)
    query: str | None = Field(default=None, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    temperature: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ensure_prompt_present(self) -> "ChatRequest":
        text = self.question if self.question is not None else self.query
        if text is None or len(text) == 0:
            raise ValueError("Provide a non-empty 'question' or 'query' field.")
        return self

    @property
    def resolved_question(self) -> str:
        return self.question if self.question is not None else (self.query or "")


class CitationValidation(BaseModel):
    cited_ids: list[str]
    valid_ids: list[str]
    invalid_ids: list[str]
    has_citations: bool
    all_identifiers_valid: bool


class AskResponse(BaseModel):
    status: str
    query: str
    answer: str
    sources: dict[str, Any]
    citation_check: CitationValidation
    guardrails_triggered: list[str]
    model: str | None = None
    warnings: list[str]
    generation_metrics: dict[str, Any] | None = None
    limitations: list[str]


class AnalyzeResponse(BaseModel):
    project: str
    generated_at: str
    input: dict[str, Any]
    model_predictions: dict[str, Any]
    explainability: dict[str, Any] | None = None
    retrieved_evidence: list[RetrievedPassage]
    generated_answer: dict[str, Any]
    warnings: list[str]
    limitations: list[str]
    metadata: dict[str, Any]


class ErrorResponse(BaseModel):
    detail: str
    error_type: str
