"""FastAPI application factory and lifespan lifecycle management."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import auth, chat, documents, health, qa
from app.core.audit import AuditLogger
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.llm import LLMFactory
from app.core.logging import setup_logging
from app.core.rate_limit import RateLimiter
from app.services.ingestion import IngestionService
from app.services.loader import DocumentProcessor
from app.services.memory import SessionMemoryService
from app.services.rag import RAGService
from app.services.reranker import RerankerService
from app.services.retriever import HybridRetrieverService
from app.services.security_guard import SecurityGuard
from app.services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)


def create_app(
    settings: Optional[Settings] = None,
    *,
    vector_store: Optional[VectorStoreService] = None,
    rag_service: Optional[RAGService] = None,
    ingestion_service: Optional[IngestionService] = None,
    session_memory: Optional[SessionMemoryService] = None,
    audit_logger: Optional[AuditLogger] = None,
    rate_limiter: Optional[RateLimiter] = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    active_settings = settings or get_settings()
    setup_logging(active_settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.settings = active_settings
        active_audit = audit_logger or AuditLogger(active_settings.audit_log_path)
        active_limiter = rate_limiter or RateLimiter(
            max_requests=active_settings.rate_limit_requests,
            window_seconds=active_settings.rate_limit_window_seconds,
        )
        active_memory = session_memory or SessionMemoryService(
            max_turns=active_settings.max_chat_history_turns
        )
        security_guard = SecurityGuard(injection_mode=active_settings.injection_guard_mode)

        application.state.audit_logger = active_audit
        application.state.rate_limiter = active_limiter
        application.state.session_memory = active_memory

        if vector_store is not None and rag_service is not None and ingestion_service is not None:
            application.state.vector_store = vector_store
            application.state.rag_service = rag_service
            application.state.ingestion_service = ingestion_service
        else:
            logger.info("Initializing LLM, embeddings, hybrid retriever, reranker, and ChromaDB...")
            embeddings = LLMFactory.create_embeddings(active_settings)
            llm = LLMFactory.create_llm(active_settings)

            vs = vector_store or VectorStoreService(
                embeddings=embeddings,
                persist_directory=active_settings.chroma_persist_directory,
                default_k=active_settings.retriever_k,
                search_type=active_settings.retriever_search_type,
            )
            processor = DocumentProcessor(
                chunk_size=active_settings.chunk_size,
                chunk_overlap=active_settings.chunk_overlap,
                max_upload_size_mb=active_settings.max_upload_size_mb,
                security_guard=security_guard,
            )
            ing = ingestion_service or IngestionService(
                processor=processor,
                vector_store=vs,
                upload_dir=active_settings.upload_dir,
                audit_logger=active_audit,
            )
            hybrid_retriever = HybridRetrieverService(
                vector_store=vs,
                dense_weight=active_settings.hybrid_dense_weight,
                sparse_weight=active_settings.hybrid_sparse_weight,
                candidate_k=active_settings.retriever_k,
            )
            reranker = RerankerService(
                enabled=active_settings.reranker_enabled,
                provider=active_settings.reranker_provider,
                flashrank_model=active_settings.flashrank_model,
                top_n=active_settings.rerank_top_n,
            )
            rag = rag_service or RAGService(
                llm=llm,
                hybrid_retriever=hybrid_retriever,
                reranker=reranker,
                model_name=LLMFactory.active_llm_name(active_settings),
                memory=active_memory,
                security_guard=security_guard,
                audit_logger=active_audit,
            )

            application.state.vector_store = vs
            application.state.ingestion_service = ing
            application.state.rag_service = rag
            logger.info("Application startup complete.")

        yield
        logger.info("Application shutdown complete.")

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=(
            "Hardened TraceRAG Backend: Hybrid BM25+Chroma Retrieval, Cross-Encoder Reranking, "
            "Inline Provenance Citations, SSE Chat Memory, and Document-Level RBAC"
        ),
        lifespan=lifespan,
    )

    allow_credentials = "*" not in active_settings.allowed_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.allowed_origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    application.include_router(health.router)
    application.include_router(auth.router, prefix=active_settings.api_v1_prefix)
    application.include_router(qa.router, prefix=active_settings.api_v1_prefix)
    application.include_router(chat.router, prefix=active_settings.api_v1_prefix)
    application.include_router(documents.router, prefix=active_settings.api_v1_prefix)

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.exists():
        application.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @application.get("/", include_in_schema=False)
        async def serve_frontend() -> FileResponse:
            """Serve the dark-mode TraceRAG single-page application."""
            return FileResponse(str(frontend_dir / "index.html"))

    return application


app = create_app()
