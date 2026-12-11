"""Unit tests for the LCEL RAGService with inline citations, streaming, and memory."""

import json

import pytest
from langchain_core.documents import Document

from app.services.memory import SessionMemoryService
from app.services.rag import EMPTY_CONTEXT_MESSAGE, RAGService
from app.services.reranker import RerankerService
from app.services.retriever import HybridRetrieverService
from app.services.vectorstore import VectorStoreService
from tests.conftest import FakeChatLLM


@pytest.mark.asyncio
async def test_rag_service_handles_empty_workspace(
    vector_store: VectorStoreService,
    hybrid_retriever: HybridRetrieverService,
    reranker: RerankerService,
):
    rag = RAGService(
        llm=FakeChatLLM(),
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        model_name="fake:model",
    )
    response = await rag.ask("What is TraceRAG?", workspace="empty_ws")
    assert response.answer == EMPTY_CONTEXT_MESSAGE
    assert response.sources == []
    assert response.cited_ids == []


@pytest.mark.asyncio
async def test_rag_service_returns_inline_citations_and_provenance(
    vector_store: VectorStoreService,
    hybrid_retriever: HybridRetrieverService,
    reranker: RerankerService,
):
    docs = [
        Document(
            page_content="TraceRAG combines ChromaDB dense search with BM25 keyword retrieval.",
            metadata={
                "doc_id": "hash123",
                "document_id": "hash123",
                "file_hash": "hash123",
                "filename": "guide.pdf",
                "page": 2,
                "page_number": 3,
                "chunk_index": 4,
                "char_start": 100,
                "char_end": 170,
                "owner_id": "alice",
                "access_level": "public",
            },
        )
    ]
    vector_store.add_documents("docs_ws", docs, "hash123")

    rag = RAGService(
        llm=FakeChatLLM(),
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        model_name="fake:model",
    )
    response = await rag.ask("What does TraceRAG combine?", workspace="docs_ws")

    assert "[1]" in response.answer
    assert response.cited_ids == [1]
    assert len(response.sources) == 1
    src = response.sources[0]
    assert src.citation_id == 1
    assert src.doc_id == "hash123"
    assert src.filename == "guide.pdf"
    assert src.page_number == 3
    assert src.chunk_index == 4
    assert src.char_start == 100
    assert src.char_end == 170
    assert "ChromaDB" in src.quote


@pytest.mark.asyncio
async def test_rag_stream_maintains_memory_and_reformulates_followup(
    vector_store: VectorStoreService,
    hybrid_retriever: HybridRetrieverService,
    reranker: RerankerService,
):
    docs = [
        Document(
            page_content="TraceRAG supports hybrid retrieval and SSE streaming.",
            metadata={
                "doc_id": "doc_mem",
                "document_id": "doc_mem",
                "file_hash": "doc_mem",
                "filename": "memory.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "char_start": 0,
                "char_end": 53,
                "owner_id": "alice",
                "access_level": "public",
            },
        )
    ]
    vector_store.add_documents("chat_ws", docs, "doc_mem")

    memory = SessionMemoryService(max_turns=5)
    rag = RAGService(
        llm=FakeChatLLM(),
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        model_name="fake:model",
        memory=memory,
    )

    events_turn1 = [
        raw
        async for raw in rag.stream_ask(
            "What is TraceRAG?", session_id="sess-1", workspace="chat_ws"
        )
    ]
    assert any("event: citations" in ev for ev in events_turn1)
    assert any("event: done" in ev for ev in events_turn1)

    events_turn2 = [
        raw
        async for raw in rag.stream_ask(
            "Tell me more about it?", session_id="sess-1", workspace="chat_ws"
        )
    ]
    metadata_line = next(ev for ev in events_turn2 if ev.startswith("event: metadata"))
    metadata_payload = json.loads(metadata_line.split("data: ", 1)[1])
    assert metadata_payload["standalone_question"] == "Reformulated standalone question about TraceRAG?"

    turns = await memory.get_turns("anonymous", "chat_ws", "sess-1")
    assert len(turns) == 4
