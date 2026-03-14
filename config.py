"""
Application configuration using pydantic-settings.

Loads from environment variables and `.env` file. Centralizes all tunable
parameters so other modules import from here instead of hard-coding values.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Document Q&A service."""

    # Anthropic
    ANTHROPIC_API_KEY: str = ""
    MODEL: str = "claude-sonnet-4-6"

    # Storage
    DATABASE_URL: str = "sqlite:///./document_qa.db"
    INDEX_DIR: str = "./indexes"

    # Embedding / RAG
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 5

    # Limits
    MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MB
    RATE_LIMIT_PER_MINUTE: int = 60

    # Logging
    LOG_LEVEL: str = "INFO"

    # CORS
    CORS_ORIGINS: str = "*"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    def ensure_dirs(self) -> None:
        """Create on-disk directories used by the app if missing."""
        Path(self.INDEX_DIR).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton accessor."""
    s = Settings()
    s.ensure_dirs()
    return s


settings = get_settings()
