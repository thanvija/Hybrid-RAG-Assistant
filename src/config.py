"""Centralized configuration for the Invest Telangana Hybrid RAG Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


def _get_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(value, minimum)


def _get_float_env(
    name: str,
    default: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings loaded from environment variables."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    index_dir: Path = field(default_factory=lambda: BASE_DIR / "vectorstore")
    default_pdf_name: str = os.getenv(
        "DEFAULT_PDF_NAME",
        "Invest Telangana Global Summit 2026 Report.pdf",
    )

    # Fixed-size chunking parameters
    chunk_size: int = field(default_factory=lambda: _get_int_env("CHUNK_SIZE", 800, 100))
    chunk_overlap: int = field(
        default_factory=lambda: _get_int_env("CHUNK_OVERLAP", 120, 0)
    )

    # Hybrid retrieval parameters
    top_k: int = field(default_factory=lambda: _get_int_env("RETRIEVAL_TOP_K", 5, 1))
    dense_weight: float = field(
        default_factory=lambda: _get_float_env("DENSE_WEIGHT", 0.6, 0.0, 1.0)
    )
    bm25_weight: float = field(
        default_factory=lambda: _get_float_env("BM25_WEIGHT", 0.4, 0.0, 1.0)
    )
    rrf_c: int = field(default_factory=lambda: _get_int_env("RRF_CONSTANT", 60, 1))

    # Embedding & LLM settings
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "huggingface").lower()
    hf_embedding_model: str = os.getenv(
        "HF_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    openai_embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = field(
        default_factory=lambda: _get_float_env("LLM_TEMPERATURE", 0.1, 0.0, 1.0)
    )
    llm_timeout_seconds: int = field(
        default_factory=lambda: _get_int_env("LLM_TIMEOUT_SECONDS", 45, 5)
    )
    llm_max_retries: int = field(
        default_factory=lambda: _get_int_env("LLM_MAX_RETRIES", 2, 0)
    )
    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY") or None,
        repr=False,
    )
    openai_base_url: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL") or None
    )

    # Security limits
    max_upload_size_mb: int = field(
        default_factory=lambda: _get_int_env("MAX_UPLOAD_SIZE_MB", 50, 1)
    )
    max_query_chars: int = field(
        default_factory=lambda: _get_int_env("MAX_QUERY_CHARS", 1000, 50)
    )

    @property
    def default_pdf_path(self) -> Path:
        return self.data_dir / self.default_pdf_name

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024
