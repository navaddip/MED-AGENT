"""Centralized configuration and workspace path resolution for MedAgent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DISCLAIMER_TEXT = (
    "Research and educational prototype only — NOT a medical device, NOT a clinical "
    "diagnosis, and NOT a substitute for evaluation by a qualified clinician."
)

GRADCAM_DISCLAIMER = (
    "Grad-CAM / Grad-CAM++ are coarse gradient attribution maps on model.features.denseblock4, "
    "not lesion segmentation masks or proof of clinical localization."
)

KB_LIMITATION_TEXT = (
    "The expanded open-licensed knowledge base (31 sources, 216 chunks) uses curated public-domain "
    "NLM/NHLBI/NCI resources, pure CC BY open-access medical excerpts, and educational "
    "notes; coverage remains partial or indirect for non-standalone radiographic patterns "
    "(such as Infiltration and non-COPD Consolidation), relies on zero human-confirmed RAG "
    "labels yet, and is NOT clinically comprehensive or cleared for care."
)


def detect_project_root(explicit_root: str | Path | None = None) -> Path:
    """Resolve the repository root without hardcoding personal filesystem paths."""
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()

    env_root = os.getenv("MEDAGENT_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    pkg_root = Path(__file__).resolve().parent.parent
    if (pkg_root / "models").is_dir() and (pkg_root / "data").is_dir():
        return pkg_root

    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (
            (candidate / "models").is_dir()
            and (candidate / "data").is_dir()
            and (candidate / "knowledge_base").is_dir()
        ):
            return candidate
    return pkg_root


def _resolve_path(env_key: str, default_path: Path) -> Path:
    val = os.getenv(env_key)
    return Path(val).expanduser().resolve() if val else default_path


def _parse_origins() -> list[str]:
    raw = os.getenv("MEDAGENT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from defaults and environment variables."""

    project_root: Path = field(default_factory=detect_project_root)
    checkpoint_path: Path = field(init=False)
    classes_path: Path = field(init=False)
    thresholds_path: Path = field(init=False)
    calibration_parameters_path: Path = field(init=False)
    dataset_config_path: Path = field(init=False)
    training_config_path: Path = field(init=False)
    embeddings_path: Path = field(init=False)
    chunk_metadata_path: Path = field(init=False)
    index_config_path: Path = field(init=False)
    raw_docs_dir: Path = field(init=False)
    upload_temp_dir: Path = field(init=False)

    image_size: int = 224
    normalize_mean: tuple[float, ...] = (0.5,)
    normalize_std: tuple[float, ...] = (0.5,)
    device_preference: str = field(default_factory=lambda: os.getenv("MEDAGENT_DEVICE", "auto"))

    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("MEDAGENT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    default_top_k: int = field(
        default_factory=lambda: int(os.getenv("MEDAGENT_DEFAULT_TOP_K", "5"))
    )

    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    )
    ollama_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("OLLAMA_TIMEOUT", "120.0"))
    )
    ollama_max_retries: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_MAX_RETRIES", "2"))
    )
    ollama_retry_backoff_seconds: float = field(
        default_factory=lambda: float(os.getenv("OLLAMA_RETRY_BACKOFF", "0.5"))
    )
    ollama_temperature: float = field(
        default_factory=lambda: float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    )
    ollama_top_p: float = field(
        default_factory=lambda: float(os.getenv("OLLAMA_TOP_P", "0.9"))
    )
    ollama_num_ctx: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "4096"))
    )
    ollama_num_predict: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_NUM_PREDICT", "512"))
    )

    max_upload_bytes: int = field(
        default_factory=lambda: int(os.getenv("MEDAGENT_MAX_UPLOAD_MB", "15")) * 1024 * 1024
    )
    allowed_image_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
    allowed_origins: list[str] = field(default_factory=_parse_origins)

    def __post_init__(self) -> None:
        root = self.project_root
        object.__setattr__(
            self,
            "checkpoint_path",
            _resolve_path("MEDAGENT_CHECKPOINT_PATH", root / "models" / "checkpoints" / "best_model.pth"),
        )
        object.__setattr__(
            self,
            "classes_path",
            _resolve_path("MEDAGENT_CLASSES_PATH", root / "data" / "processed" / "disease_classes.json"),
        )
        object.__setattr__(
            self,
            "thresholds_path",
            _resolve_path("MEDAGENT_THRESHOLDS_PATH", root / "outputs" / "evaluation" / "optimal_thresholds.json"),
        )
        object.__setattr__(
            self,
            "calibration_parameters_path",
            _resolve_path(
                "MEDAGENT_CALIBRATION_PATH",
                root / "outputs" / "calibration" / "calibration_parameters.json",
            ),
        )
        object.__setattr__(
            self,
            "dataset_config_path",
            _resolve_path("MEDAGENT_DATASET_CONFIG_PATH", root / "data" / "processed" / "dataset_config.json"),
        )
        object.__setattr__(
            self,
            "training_config_path",
            _resolve_path("MEDAGENT_TRAINING_CONFIG_PATH", root / "outputs" / "training_config.json"),
        )
        object.__setattr__(
            self,
            "embeddings_path",
            _resolve_path(
                "MEDAGENT_EMBEDDINGS_PATH",
                root / "knowledge_base" / "vector_index" / "medical_embeddings.npy",
            ),
        )
        object.__setattr__(
            self,
            "chunk_metadata_path",
            _resolve_path(
                "MEDAGENT_METADATA_PATH",
                root / "knowledge_base" / "vector_index" / "medical_chunk_metadata.json",
            ),
        )
        object.__setattr__(
            self,
            "index_config_path",
            _resolve_path(
                "MEDAGENT_INDEX_CONFIG_PATH",
                root / "knowledge_base" / "vector_index" / "index_config.json",
            ),
        )
        object.__setattr__(
            self,
            "raw_docs_dir",
            _resolve_path("MEDAGENT_RAW_DOCS_DIR", root / "knowledge_base" / "raw_docs"),
        )
        object.__setattr__(
            self,
            "upload_temp_dir",
            _resolve_path("MEDAGENT_TEMP_DIR", root / "tmp" / "uploads"),
        )


def get_settings(project_root: str | Path | None = None) -> Settings:
    """Create a Settings instance rooted cleanly at the MedAgent workspace."""
    if project_root is not None:
        return Settings(project_root=detect_project_root(project_root))
    return Settings()
