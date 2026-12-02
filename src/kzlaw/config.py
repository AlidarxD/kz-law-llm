from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables / .env (prefix KZLAW_)."""

    model_config = SettingsConfigDict(
        env_prefix="KZLAW_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    data_dir: Path = Path("data")
    corpus_file: Path = PROJECT_ROOT / "configs" / "corpus.yaml"

    adilet_base_url: str = "https://adilet.zan.kz"
    adilet_timeout_s: float = 60.0
    adilet_delay_s: float = Field(1.0, description="Pause between requests, be polite")

    chunk_max_chars: int = 2000
    chunk_overlap_paragraphs: int = 1

    embedding_model: str = "e5-large"
    qdrant_url: str | None = Field(None, description="Qdrant server; embedded storage if unset")
    models_cache_dir: Path | None = None
    onnx_threads: int | None = None
    retrieval_candidates: int = 50
    rerank_candidates: int = 30

    llm_provider: Literal["gemini", "anthropic"] = "gemini"
    gemini_model: str = "gemini-2.5-flash"
    anthropic_model: str = "claude-haiku-5-5"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096

    # HTTP API (`kzlaw serve`)
    api_method: str = Field("hybrid+rerank", description="Retrieval method behind the API")
    api_max_concurrency: int = Field(
        2, ge=1, description="Searches run in parallel; the reranker is CPU-bound"
    )
    api_max_question_chars: int = 1000
    api_admin_token: SecretStr | None = Field(
        None, description="Bearer token for /v1/jobs; job endpoints are off when unset"
    )
    api_cors_origins: list[str] = Field(default_factory=list)

    # Background jobs (Celery)
    redis_url: str = "redis://localhost:6379/0"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def parsed_dir(self) -> Path:
        return self.data_dir / "parsed"

    @property
    def chunks_dir(self) -> Path:
        return self.data_dir / "chunks"


@lru_cache
def get_settings() -> Settings:
    return Settings()
