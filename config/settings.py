"""Centralized application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _parse_float(name: str, default: float, min_val: float, max_val: float) -> float:
    try:
        val = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


def _parse_int(name: str, default: int, min_val: int, max_val: int) -> int:
    try:
        val = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(min_val, min(max_val, val))


@dataclass
class Settings:
    """Application-wide settings with environment variable defaults."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    uploads_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "uploads")
    vector_store_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "vector_store")
    conversations_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "conversations")

    # API Keys (loaded from env, never hardcoded or exposed in UI)
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())

    # LLM Configuration (Groq)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq"))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip())
    groq_fallback_model: str = field(
        default_factory=lambda: os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b").strip()
    )
    groq_temperature: float = field(default_factory=lambda: _parse_float("GROQ_TEMPERATURE", 0.2, 0.0, 2.0))
    groq_max_tokens: int = field(default_factory=lambda: _parse_int("GROQ_MAX_TOKENS", 2048, 64, 32768))
    groq_timeout: int = field(default_factory=lambda: _parse_int("GROQ_TIMEOUT", 60, 5, 300))
    groq_max_retries: int = field(default_factory=lambda: _parse_int("GROQ_MAX_RETRIES", 2, 0, 5))
    groq_default_models: tuple[str, ...] = (
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    )
    max_context_chars: int = field(default_factory=lambda: _parse_int("MAX_CONTEXT_CHARS", 24000, 2000, 120000))

    # Embeddings & Chunking
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    chunk_size: int = field(default_factory=lambda: _parse_int("CHUNK_SIZE", 800, 100, 4000))
    chunk_overlap: int = field(default_factory=lambda: _parse_int("CHUNK_OVERLAP", 150, 0, 1000))
    default_top_k: int = field(default_factory=lambda: _parse_int("DEFAULT_TOP_K", 5, 1, 20))

    # File Upload Limits
    max_file_size_mb: int = field(default_factory=lambda: _parse_int("MAX_FILE_SIZE_MB", 50, 1, 200))
    allowed_extensions: tuple[str, ...] = (".pdf",)

    # Web Search & Extraction
    tavily_max_results: int = field(default_factory=lambda: _parse_int("TAVILY_MAX_RESULTS", 5, 1, 15))
    request_timeout: int = field(default_factory=lambda: _parse_int("REQUEST_TIMEOUT", 15, 3, 60))
    enable_playwright_fallback: bool = field(
        default_factory=lambda: os.getenv("ENABLE_PLAYWRIGHT_FALLBACK", "true").lower() == "true"
    )
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )

    def ensure_directories(self) -> None:
        """Create required data directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.uploads_dir,
            self.vector_store_dir,
            self.conversations_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def validate_groq_config(self) -> tuple[bool, str]:
        """Validate Groq API key and model configuration before making requests."""
        if not self.groq_api_key:
            return False, "Groq API key is missing. Set GROQ_API_KEY in your .env file."
        if not self.groq_model:
            return False, "Groq model name is empty. Set GROQ_MODEL in your .env file."
        return True, ""


settings = Settings()
settings.ensure_directories()
