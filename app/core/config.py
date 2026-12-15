from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Production RAG Engine"
    app_version: str = "1.0.0"
    environment: str = "development"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    # Gemini LLM
    gemini_api_key: Optional[str] = Field(default=None)
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2

    # Models
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = 32
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"

    # Storage & Ingestion
    chroma_persist_dir: str = "data/chroma"
    chroma_collection_name: str = "rag_documents"
    upload_dir: str = "data/raw/uploads"
    max_file_size_mb: int = 20
    chunk_size: int = 500
    chunk_overlap: int = 100

    # Retrieval & Generation
    rrf_k: int = 60
    default_candidate_k: int = 20
    default_top_k: int = 5
    max_context_chars: int = 12000

    # API
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])

    @field_validator("chroma_persist_dir", "upload_dir", mode="after")
    @classmethod
    def _resolve_repo_relative_path(cls, value: str) -> str:
        path = Path(value)
        if not path.is_absolute():
            return str(REPO_ROOT / path)
        return value

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
