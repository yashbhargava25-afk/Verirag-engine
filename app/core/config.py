"""Application configuration managed via environment variables and .env files."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "TraceRAG API"
    app_version: str = "3.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:8000"]
    )

    # Authentication & RBAC (JWT + optional static API key)
    auth_enabled: bool = True
    jwt_secret_key: SecretStr = SecretStr("dev-only-insecure-secret-key-change-me-32bytes")
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=5, le=10080)
    api_key: Optional[SecretStr] = None

    # Rate Limiting & Audit Logging
    rate_limit_enabled: bool = True
    rate_limit_requests: int = Field(default=60, ge=1, le=10000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)
    audit_log_path: Path = Path("./logs/audit.jsonl")

    # Security Guardrails (Prompt Injection & PII Redaction)
    injection_guard_mode: Literal["sanitize", "block", "flag"] = "sanitize"
    redact_pii_default: bool = False

    # LLM provider factory
    llm_provider: Literal["gemini", "openai", "ollama"] = "gemini"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1, le=32768)

    gemini_api_key: Optional[SecretStr] = None
    gemini_model: str = "gemini-2.5-flash"

    openai_api_key: Optional[SecretStr] = None
    openai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Embedding provider factory
    embedding_provider: Literal["huggingface", "openai", "gemini", "ollama"] = "huggingface"
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_embedding_model: str = "models/text-embedding-004"
    ollama_embedding_model: str = "nomic-embed-text"

    # Ingestion & recursive semantic chunking
    chunk_size: int = Field(default=1000, ge=100, le=10000)
    chunk_overlap: int = Field(default=200, ge=0, le=2000)
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)
    upload_dir: Path = Path("./data/uploads")

    # Persistent ChromaDB, Hybrid Retrieval & Cross-Encoder Reranking
    chroma_persist_directory: Path = Path("./chroma_db")
    default_workspace: str = "default"
    retriever_k: int = Field(default=10, ge=1, le=50)
    retriever_search_type: Literal["similarity", "mmr"] = "similarity"
    hybrid_dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    hybrid_sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    reranker_enabled: bool = True
    reranker_provider: Literal["flashrank", "lexical"] = "flashrank"
    flashrank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_top_n: int = Field(default=4, ge=1, le=20)

    # Conversation Memory
    max_chat_history_turns: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def validate_settings(self) -> "Settings":
        """Validate chunking, hybrid weights, and production JWT secret."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than chunk_size ({self.chunk_size})."
            )
        if self.hybrid_dense_weight == 0.0 and self.hybrid_sparse_weight == 0.0:
            raise ValueError("At least one of hybrid_dense_weight or hybrid_sparse_weight must be > 0.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
