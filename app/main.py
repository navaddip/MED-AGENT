"""FastAPI backend exposing MedAgent classification, Grad-CAM, RAG, and integrated analysis."""

from __future__ import annotations

import logging
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import (
    DISCLAIMER_TEXT,
    GRADCAM_DISCLAIMER,
    KB_LIMITATION_TEXT,
    Settings,
    get_settings,
)
from app.schemas import (
    AnalyzeResponse,
    AskRequest,
    AskResponse,
    ChatRequest,
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from app.services.answer_generator import LLMServiceUnavailableError
from app.services.classifier import InvalidImageError, ModelLoadError
from app.services.explainability import InvalidTargetClassError
from app.services.pipeline import MedAgentPipeline
from app.services.retriever import (
    EmptyQueryError,
    IndexIntegrityError,
    IndexNotFoundError,
)

logger = logging.getLogger("medagent.api")


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file extension or MIME content-type is unsupported."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded payload exceeds the configured upload size limit."""


def _sanitize_display_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "upload.png").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or "upload.png"


async def _save_validated_upload(upload: UploadFile, settings: Settings) -> tuple[Path, str]:
    """Validate extension, MIME type, and streaming size; write to a safe UUID temp file."""
    display_name = _sanitize_display_filename(upload.filename)
    ext = Path(display_name).suffix.lower()
    if ext not in settings.allowed_image_extensions:
        raise UnsupportedFileTypeError(
            f"Unsupported image extension {ext!r}. Allowed: {', '.join(settings.allowed_image_extensions)}"
        )

    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type and not (content_type.startswith("image/") or content_type == "application/octet-stream"):
        raise UnsupportedFileTypeError(
            f"Unsupported Content-Type {content_type!r}. Expected an image MIME type."
        )

    settings.upload_temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = settings.upload_temp_dir / f"{uuid4().hex}{ext}"
    max_bytes = settings.max_upload_bytes
    total_written = 0

    try:
        with temp_path.open("wb") as out_f:
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise FileTooLargeError(
                        f"Uploaded image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
                    )
                out_f.write(chunk)
        if total_written == 0:
            raise InvalidImageError("Uploaded image file is empty.")
        return temp_path, display_name
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def _get_pipeline(request: Request) -> MedAgentPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="MedAgent services are not initialized.")
    return pipeline


def _cleanup_leftover_uploads(temp_dir: Path) -> None:
    if not temp_dir.is_dir():
        return
    for leftover in temp_dir.iterdir():
        if leftover.is_file():
            leftover.unlink(missing_ok=True)


def create_app(
    settings: Settings | None = None,
    pipeline: MedAgentPipeline | None = None,
) -> FastAPI:
    """Create and configure the MedAgent FastAPI application."""
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.settings = app_settings
        _cleanup_leftover_uploads(app_settings.upload_temp_dir)
        fastapi_app.state.pipeline = pipeline or MedAgentPipeline(settings=app_settings)
        yield
        _cleanup_leftover_uploads(app_settings.upload_temp_dir)

    fastapi_app = FastAPI(
        title="MedAgent Research Prototype API",
        version="0.1.0",
        description=(
            "Educational medical imaging & evidence-grounded RAG API combining 15-class "
            "DenseNet121 inference, Grad-CAM attribution, FastEmbed retrieval over curated "
            "public-domain NLM/NIH & CC-BY educational passages, and local Ollama synthesis. "
            "NOT FOR CLINICAL DIAGNOSIS."
        ),
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "Accept"],
    )

    @fastapi_app.middleware("http")
    async def _structured_request_log(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "event=http_request method=%s path=%s status=%d latency_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @fastapi_app.exception_handler(UnsupportedFileTypeError)
    async def _unsupported_type_handler(_req: Request, exc: UnsupportedFileTypeError) -> JSONResponse:
        return JSONResponse(
            status_code=415,
            content=ErrorResponse(detail=str(exc), error_type="UnsupportedFileTypeError").model_dump(),
        )

    @fastapi_app.exception_handler(FileTooLargeError)
    async def _too_large_handler(_req: Request, exc: FileTooLargeError) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content=ErrorResponse(detail=str(exc), error_type="FileTooLargeError").model_dump(),
        )

    @fastapi_app.exception_handler(InvalidImageError)
    async def _invalid_image_handler(_req: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_type="InvalidImageError").model_dump(),
        )

    @fastapi_app.exception_handler(InvalidTargetClassError)
    async def _invalid_class_handler(_req: Request, exc: InvalidTargetClassError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_type="InvalidTargetClassError").model_dump(),
        )

    @fastapi_app.exception_handler(EmptyQueryError)
    async def _empty_query_handler(_req: Request, exc: EmptyQueryError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_type="EmptyQueryError").model_dump(),
        )

    @fastapi_app.exception_handler(ValueError)
    async def _value_error_handler(_req: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(detail=str(exc), error_type="ValueError").model_dump(),
        )

    @fastapi_app.exception_handler(ModelLoadError)
    async def _model_load_handler(_req: Request, exc: ModelLoadError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(detail=str(exc), error_type="ModelLoadError").model_dump(),
        )

    @fastapi_app.exception_handler(IndexNotFoundError)
    async def _index_missing_handler(_req: Request, exc: IndexNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(detail=str(exc), error_type="IndexNotFoundError").model_dump(),
        )

    @fastapi_app.exception_handler(IndexIntegrityError)
    async def _index_integrity_handler(_req: Request, exc: IndexIntegrityError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(detail=str(exc), error_type="IndexIntegrityError").model_dump(),
        )

    @fastapi_app.exception_handler(LLMServiceUnavailableError)
    async def _llm_unavailable_handler(_req: Request, exc: LLMServiceUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(detail=str(exc), error_type="LLMServiceUnavailableError").model_dump(),
        )

    @fastapi_app.get("/health", response_model=HealthResponse, tags=["System"])
    async def health(request: Request) -> HealthResponse:
        pipe = _get_pipeline(request)
        model_loaded = pipe.classifier.model is not None
        retriever_loaded = pipe.retriever.embeddings is not None
        ollama_status = await run_in_threadpool(pipe.answer_generator.check_health, 2.0)
        return HealthResponse(
            status="ok" if (model_loaded and retriever_loaded) else "degraded",
            model_loaded=model_loaded,
            retriever_loaded=retriever_loaded,
            ollama=ollama_status,
            disclaimer=DISCLAIMER_TEXT,
        )

    @fastapi_app.get("/model-info", response_model=ModelInfoResponse, tags=["System"])
    async def model_info(request: Request) -> ModelInfoResponse:
        pipe = _get_pipeline(request)
        return ModelInfoResponse(
            model=pipe.classifier.get_model_metadata(),
            knowledge_base=pipe.retriever.get_index_metadata(),
            limitations=[
                DISCLAIMER_TEXT,
                GRADCAM_DISCLAIMER,
                KB_LIMITATION_TEXT,
                "Thresholds come from validation-set F1 selection (optimal_thresholds.json); raw sigmoid probabilities are uncalibrated (validation-fitted Platt scores are returned separately when available).",
            ],
        )

    @fastapi_app.post("/predict", response_model=PredictResponse, tags=["Vision"])
    async def predict(
        request: Request,
        file: UploadFile = File(...),
    ) -> PredictResponse:
        pipe = _get_pipeline(request)
        temp_path, display_name = await _save_validated_upload(file, app_settings)
        try:
            result = await run_in_threadpool(pipe.classifier.predict_image, temp_path)
            return PredictResponse(
                image_filename=display_name,
                top_class=result["top_class"],
                top_probability=result["top_probability"],
                positive_labels=result["positive_labels"],
                predictions=result["predictions"],
                model_metadata=result["model_metadata"],
                limitations=[
                    DISCLAIMER_TEXT,
                    "Thresholds come from validation-set F1 selection (optimal_thresholds.json); raw sigmoid probabilities are uncalibrated (validation-fitted Platt scores are returned separately when available).",
                ],
            )
        finally:
            temp_path.unlink(missing_ok=True)

    @fastapi_app.post("/explain", response_model=ExplainResponse, tags=["Explainability"])
    async def explain(
        request: Request,
        file: UploadFile = File(...),
        target_class: str | None = Form(default=None),
        target_class_query: str | None = Query(default=None, alias="target_class"),
        method: str = Form(default="gradcam"),
        method_query: str | None = Query(default=None, alias="method"),
    ) -> ExplainResponse:
        pipe = _get_pipeline(request)
        chosen_class = target_class if (target_class and target_class.strip()) else target_class_query
        chosen_method = method_query if (method_query and method_query.strip()) else method
        temp_path, display_name = await _save_validated_upload(file, app_settings)
        try:
            gcam = await run_in_threadpool(
                pipe.explainer.generate_gradcam,
                temp_path,
                chosen_class,
                None,
                chosen_method,
            )
            return ExplainResponse(
                image_filename=display_name,
                method=gcam["method"],
                target_layer=gcam["target_layer"],
                target_class=gcam["target_class"],
                class_index=gcam["class_index"],
                probability=gcam["probability"],
                threshold=gcam["threshold"],
                heatmap_shape=gcam["heatmap_shape"],
                heatmap_stats=gcam["heatmap_stats"],
                overlay_base64=gcam["overlay_base64"],
                hooks_cleaned=gcam["hooks_cleaned"],
                attribution_note=gcam["attribution_note"],
            )
        finally:
            temp_path.unlink(missing_ok=True)

    @fastapi_app.post("/retrieve", response_model=RetrieveResponse, tags=["RAG"])
    async def retrieve(request: Request, payload: RetrieveRequest) -> RetrieveResponse:
        pipe = _get_pipeline(request)
        results = await run_in_threadpool(pipe.retriever.retrieve, payload.query, payload.top_k)
        return RetrieveResponse(
            query=payload.query.strip(),
            top_k=payload.top_k,
            results=results,
            knowledge_base=pipe.retriever.get_index_metadata(),
        )

    @fastapi_app.post("/ask", response_model=AskResponse, tags=["RAG"])
    async def ask(request: Request, payload: AskRequest) -> AskResponse:
        pipe = _get_pipeline(request)
        evidence = await run_in_threadpool(pipe.retriever.retrieve, payload.question, payload.top_k)
        gen = await run_in_threadpool(
            pipe.answer_generator.generate_answer,
            payload.question,
            evidence,
            payload.temperature,
            None,
            None,
            True,
            True,
        )
        return AskResponse(
            status=gen["status"],
            query=gen["query"],
            answer=gen["answer"],
            sources=gen["sources"],
            citation_check=gen["citation_check"],
            guardrails_triggered=gen["guardrails_triggered"],
            model=gen["model"],
            warnings=gen["warnings"],
            generation_metrics=gen["generation_metrics"],
            limitations=[DISCLAIMER_TEXT, KB_LIMITATION_TEXT],
        )

    @fastapi_app.post("/chat", response_model=AskResponse, tags=["RAG"])
    async def chat(request: Request, payload: ChatRequest) -> AskResponse:
        """Grounded medical QA chat endpoint accepting `question` or `query`."""
        return await ask(
            request,
            AskRequest(
                question=payload.resolved_question,
                top_k=payload.top_k,
                temperature=payload.temperature,
            ),
        )

    @fastapi_app.post("/analyze", response_model=AnalyzeResponse, tags=["Integrated"])
    async def analyze(
        request: Request,
        file: UploadFile = File(...),
        question: str | None = Form(default=None),
        explain_class: str | None = Form(default=None),
        include_gradcam: bool = Form(default=True),
        top_k: int = Form(default=5, ge=1, le=20),
        explain_method: str = Form(default="gradcam"),
    ) -> AnalyzeResponse:
        pipe = _get_pipeline(request)
        temp_path, display_name = await _save_validated_upload(file, app_settings)
        try:
            report = await run_in_threadpool(
                pipe.analyze,
                temp_path,
                question,
                explain_class,
                include_gradcam,
                top_k,
                None,
                explain_method,
            )
            # Never leak internal UUID temporary filename back to caller
            report["input"]["image_filename"] = display_name
            return AnalyzeResponse(**report)
        finally:
            temp_path.unlink(missing_ok=True)

    return fastapi_app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("MEDAGENT_HOST", "127.0.0.1")
    port = int(os.getenv("MEDAGENT_PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=False)
