"""Shared pytest fixtures, fake embeddings, fake LLM, JWT helpers, and PDF builders."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import chromadb
import pymupdf
import pytest
from chromadb.config import Settings as ChromaSettings
from fastapi.testclient import TestClient
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.core.audit import AuditLogger
from app.core.config import Settings
from app.core.rate_limit import RateLimiter
from app.core.security import AccessLevel, UserRole, create_access_token
from app.main import create_app
from app.services.ingestion import IngestionService
from app.services.loader import DocumentProcessor
from app.services.memory import SessionMemoryService
from app.services.rag import RAGService
from app.services.reranker import RerankerService
from app.services.retriever import HybridRetrieverService
from app.services.security_guard import SecurityGuard
from app.services.vectorstore import VectorStoreService


class DeterministicEmbeddings(Embeddings):
    """Lightweight deterministic 8-dimensional embedding model for offline tests."""

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[:8]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeChatLLM(BaseChatModel):
    """Deterministic BaseChatModel supporting both invoke and token streaming."""

    response_text: str = "TraceRAG retrieves grounded evidence using ChromaDB and BM25 [1]."
    condense_response: str = "Reformulated standalone question about TraceRAG?"

    @property
    def _llm_type(self) -> str:
        return "fake-chat-llm"

    def _pick_reply(self, messages: list[BaseMessage]) -> str:
        system_content = str(messages[0].content) if messages else ""
        if "self-contained standalone question" in system_content:
            return self.condense_response
        return self.response_text

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        generation = ChatGeneration(message=AIMessage(content=self._pick_reply(messages)))
        return ChatResult(generations=[generation])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        reply = self._pick_reply(messages)
        for word in reply.split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))


def make_pdf_bytes(text: str) -> bytes:
    """Create a valid single-page PDF document in memory using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings pointing to temporary directories."""
    return Settings(
        environment="development",
        chroma_persist_directory=tmp_path / "chroma_db",
        upload_dir=tmp_path / "uploads",
        audit_log_path=tmp_path / "logs" / "audit.jsonl",
        chunk_size=220,
        chunk_overlap=40,
        retriever_k=6,
        reranker_provider="lexical",
        rerank_top_n=4,
        gemini_api_key="test-gemini-key",
        jwt_secret_key="unit-test-secret-key-at-least-32-bytes-long",
        rate_limit_requests=50,
        rate_limit_window_seconds=60,
    )


@pytest.fixture
def security_guard() -> SecurityGuard:
    """Provide a default SecurityGuard instance."""
    return SecurityGuard(injection_mode="sanitize")


@pytest.fixture
def audit_logger(test_settings: Settings) -> AuditLogger:
    """Provide an isolated AuditLogger writing under tmp_path."""
    return AuditLogger(test_settings.audit_log_path)


@pytest.fixture
def vector_store(test_settings: Settings) -> VectorStoreService:
    """Provide a VectorStoreService backed by a temporary PersistentClient."""
    client = chromadb.PersistentClient(
        path=str(test_settings.chroma_persist_directory),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return VectorStoreService(
        embeddings=DeterministicEmbeddings(),
        persist_directory=test_settings.chroma_persist_directory,
        default_k=test_settings.retriever_k,
        client=client,
    )


@pytest.fixture
def document_processor(test_settings: Settings, security_guard: SecurityGuard) -> DocumentProcessor:
    """Provide a DocumentProcessor using test chunk settings."""
    return DocumentProcessor(
        chunk_size=test_settings.chunk_size,
        chunk_overlap=test_settings.chunk_overlap,
        max_upload_size_mb=test_settings.max_upload_size_mb,
        security_guard=security_guard,
    )


@pytest.fixture
def hybrid_retriever(test_settings: Settings, vector_store: VectorStoreService) -> HybridRetrieverService:
    """Provide a HybridRetrieverService combining ChromaDB and BM25."""
    return HybridRetrieverService(
        vector_store=vector_store,
        dense_weight=test_settings.hybrid_dense_weight,
        sparse_weight=test_settings.hybrid_sparse_weight,
        candidate_k=test_settings.retriever_k,
    )


@pytest.fixture
def reranker(test_settings: Settings) -> RerankerService:
    """Provide a deterministic lexical RerankerService for offline tests."""
    return RerankerService(
        enabled=True,
        provider="lexical",
        top_n=test_settings.rerank_top_n,
    )


@pytest.fixture
def token_factory(test_settings: Settings):
    """Helper fixture to mint JWT headers for any user/role/clearance."""

    def _make_headers(
        user_id: str = "editor_user",
        role: UserRole = "editor",
        clearance: AccessLevel = "confidential",
    ) -> dict[str, str]:
        token = create_access_token(
            user_id=user_id,
            role=role,
            clearance=clearance,
            settings=test_settings,
        )
        return {"Authorization": f"Bearer {token}"}

    return _make_headers


@pytest.fixture
def client(
    test_settings: Settings,
    vector_store: VectorStoreService,
    document_processor: DocumentProcessor,
    hybrid_retriever: HybridRetrieverService,
    reranker: RerankerService,
    security_guard: SecurityGuard,
    audit_logger: AuditLogger,
) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient wired with offline fake LLM, RBAC, and temp ChromaDB."""
    memory = SessionMemoryService(max_turns=test_settings.max_chat_history_turns)
    ingestion_service = IngestionService(
        processor=document_processor,
        vector_store=vector_store,
        upload_dir=test_settings.upload_dir,
        audit_logger=audit_logger,
    )
    rag_service = RAGService(
        llm=FakeChatLLM(),
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        model_name="fake:test-model",
        memory=memory,
        security_guard=security_guard,
        audit_logger=audit_logger,
    )
    app = create_app(
        test_settings,
        vector_store=vector_store,
        rag_service=rag_service,
        ingestion_service=ingestion_service,
        session_memory=memory,
        audit_logger=audit_logger,
        rate_limiter=RateLimiter(
            max_requests=test_settings.rate_limit_requests,
            window_seconds=test_settings.rate_limit_window_seconds,
        ),
    )
    with TestClient(app) as test_client:
        yield test_client
