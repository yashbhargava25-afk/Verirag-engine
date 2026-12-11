"""LCEL RAG service with hybrid retrieval, reranking, inline citations, memory, and SSE."""

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from operator import itemgetter
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnableParallel

from app.core.audit import AuditLogger
from app.core.exceptions import LLMInvocationError, PromptInjectionError
from app.core.security import AuthenticatedUser
from app.models.schemas import QAResponse, SourceChunk
from app.services.memory import SessionMemoryService
from app.services.reranker import RerankerService
from app.services.retriever import HybridRetrieverService
from app.services.security_guard import SecurityGuard
from app.utils.text import extract_answer

logger = logging.getLogger(__name__)

_CITATION_TAG_RE = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = (
    "You are an accurate, grounded question-answering assistant. "
    "Answer the user's question using ONLY the numbered context sources below. "
    "Cite every factual claim inline using bracketed source numbers such as [1] or [1][2]. "
    "Never invent facts or citations not present in the provided sources. "
    "If the context does not contain enough information, explicitly state that you don't know."
)

CONDENSE_SYSTEM_PROMPT = (
    "Given the conversation history and the latest user follow-up question, "
    "rewrite the follow-up into a clear, self-contained standalone question "
    "that can be understood without the prior chat history. "
    "Do NOT answer the question—only output the reformulated standalone question."
)

EMPTY_CONTEXT_MESSAGE = (
    "No authorized relevant documents were found in this workspace to answer your question."
)


def _format_numbered_context(docs: list[Document]) -> str:
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        filename = meta.get("filename", "unknown")
        page_num = meta.get("page_number") or (
            int(meta["page"]) + 1 if meta.get("page") is not None else 1
        )
        chunk_idx = meta.get("chunk_index", 0)
        char_start = meta.get("char_start", 0)
        char_end = meta.get("char_end", len(doc.page_content))
        header = (
            f"[{idx}] (file={filename}, page={page_num}, "
            f"chunk={chunk_idx}, chars={char_start}-{char_end})"
        )
        blocks.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(blocks)


def _to_source_chunks(docs: list[Document]) -> list[SourceChunk]:
    sources: list[SourceChunk] = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        page_num = meta.get("page_number")
        if page_num is None:
            page_num = int(meta["page"]) + 1 if meta.get("page") is not None else 1
        char_start = int(meta.get("char_start") or 0)
        char_end = int(meta.get("char_end") or (char_start + len(doc.page_content)))

        sources.append(
            SourceChunk(
                citation_id=idx,
                doc_id=str(meta.get("doc_id") or meta.get("document_id") or meta.get("file_hash") or "unknown"),
                filename=str(meta.get("filename") or "unknown"),
                page_number=int(page_num),
                chunk_index=int(meta.get("chunk_index") or 0),
                char_start=char_start,
                char_end=char_end,
                quote=doc.page_content.strip(),
                score=float(meta["rerank_score"]) if meta.get("rerank_score") is not None else None,
            )
        )
    return sources


def _extract_cited_ids(answer_text: str, max_id: int) -> list[int]:
    seen: list[int] = []
    for match in _CITATION_TAG_RE.findall(answer_text):
        num = int(match)
        if 1 <= num <= max_id and num not in seen:
            seen.append(num)
    return seen


def _build_guardrail_status(docs: list[Document]) -> dict[str, str]:
    any_pii = any(bool((d.metadata or {}).get("pii_redacted")) for d in docs)
    any_flagged = any(bool((d.metadata or {}).get("security_flagged")) for d in docs)
    return {
        "prompt_injection_guard": "sanitized_chunks" if any_flagged else "passed",
        "pii_guard": "redacted_chunks" if any_pii else "clean",
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class RAGService:
    """Orchestrates security scanning, standalone reformulation, hybrid retrieval, reranking, and LCEL."""

    def __init__(
        self,
        llm: BaseChatModel,
        hybrid_retriever: HybridRetrieverService,
        reranker: RerankerService,
        model_name: str,
        *,
        memory: Optional[SessionMemoryService] = None,
        security_guard: Optional[SecurityGuard] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.llm = llm
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.model_name = model_name
        self.memory = memory or SessionMemoryService()
        self.security_guard = security_guard or SecurityGuard()
        self.audit_logger = audit_logger

        self.qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                ("human", "Question: {question}\n\nNumbered Context Sources:\n{context}"),
            ]
        )
        self.condense_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", CONDENSE_SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}"),
            ]
        )
        self.output_parser = StrOutputParser()
        self.condense_chain: Runnable[dict[str, Any], str] = (
            self.condense_prompt | self.llm | self.output_parser
        )

    async def _reformulate_if_needed(
        self, question: str, chat_history: list[BaseMessage]
    ) -> str:
        if not chat_history:
            return question
        try:
            reformulated = await self.condense_chain.ainvoke(
                {"question": question, "chat_history": chat_history}
            )
            cleaned = reformulated.strip()
            return cleaned if cleaned else question
        except Exception as exc:
            logger.warning("Standalone question reformulation failed (%s); using raw query.", exc)
            return question

    async def _retrieve_and_rerank(
        self,
        query: str,
        *,
        workspace: str,
        user: Optional[AuthenticatedUser],
        top_k: Optional[int],
    ) -> list[Document]:
        candidates = await asyncio.to_thread(
            self.hybrid_retriever.retrieve,
            query,
            workspace=workspace,
            user=user,
            top_k=top_k,
        )
        if not candidates:
            return []
        return await asyncio.to_thread(self.reranker.rerank, query, candidates)

    def _build_generation_chain(self) -> Runnable[dict[str, Any], str]:
        return (
            RunnableParallel(
                {
                    "context": itemgetter("docs") | RunnableLambda(_format_numbered_context),
                    "question": itemgetter("question"),
                }
            )
            | self.qa_prompt
            | self.llm
            | self.output_parser
        )

    def validate_query(
        self,
        question: str,
        *,
        workspace: str,
        user: Optional[AuthenticatedUser],
        client_ip: Optional[str],
    ) -> None:
        """Scan an incoming query for prompt injection and audit any blocked attempt."""
        try:
            self.security_guard.scan_query(question)
        except PromptInjectionError:
            if self.audit_logger is not None:
                self.audit_logger.log_event(
                    "prompt_injection_blocked",
                    status="blocked",
                    user_id=user.user_id if user else None,
                    role=user.role if user else None,
                    workspace=workspace,
                    client_ip=client_ip,
                    details={"query_preview": question[:120]},
                )
            raise

    async def ask(
        self,
        question: str,
        workspace: str = "default",
        top_k: Optional[int] = None,
        *,
        user: Optional[AuthenticatedUser] = None,
        client_ip: Optional[str] = None,
    ) -> QAResponse:
        """Run guarded hybrid retrieval, cross-encoder reranking, and LCEL generation."""
        self.validate_query(question, workspace=workspace, user=user, client_ip=client_ip)
        retrieval_ms = 0.0

        async def _retrieve_step(payload: dict[str, Any]) -> list[Document]:
            nonlocal retrieval_ms
            t0 = time.perf_counter()
            found = await self._retrieve_and_rerank(
                payload["question"],
                workspace=workspace,
                user=user,
                top_k=top_k,
            )
            retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return found

        retrieve_runnable = RunnableLambda(_retrieve_step)
        retrieval_step = RunnableParallel(
            {
                "docs": retrieve_runnable,
                "question": itemgetter("question"),
            }
        )
        generation_chain = self._build_generation_chain() | RunnableLambda(extract_answer)
        empty_branch = RunnableLambda(
            lambda _payload: {"answer": EMPTY_CONTEXT_MESSAGE, "docs": []}
        )
        answered_branch = RunnableParallel(
            {
                "answer": generation_chain,
                "docs": itemgetter("docs"),
            }
        )
        full_chain = retrieval_step | RunnableBranch(
            (lambda payload: not payload.get("docs"), empty_branch),
            answered_branch,
        )

        try:
            result = await full_chain.ainvoke({"question": question})
        except PromptInjectionError:
            raise
        except Exception as exc:
            logger.exception("LLM chain invocation failed in workspace '%s'", workspace)
            raise LLMInvocationError(f"Failed to generate answer: {exc}") from exc

        docs: list[Document] = result.get("docs", [])
        sources = _to_source_chunks(docs)
        cited_ids = _extract_cited_ids(result["answer"], len(sources))
        guardrails = _build_guardrail_status(docs)

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                "query",
                user_id=user.user_id if user else None,
                role=user.role if user else None,
                workspace=workspace,
                client_ip=client_ip,
                details={
                    "sources_returned": len(sources),
                    "cited_ids": cited_ids,
                    "retrieval_latency_ms": retrieval_ms,
                },
            )

        return QAResponse(
            answer=result["answer"],
            workspace=workspace,
            model=self.model_name,
            standalone_question=question,
            retrieval_latency_ms=retrieval_ms,
            guardrail_status=guardrails,
            cited_ids=cited_ids,
            sources=sources,
        )

    async def stream_ask(
        self,
        question: str,
        *,
        session_id: str,
        workspace: str = "default",
        top_k: Optional[int] = None,
        user: Optional[AuthenticatedUser] = None,
        client_ip: Optional[str] = None,
    ) -> AsyncIterator[str]:
        """Stream tokens via SSE, emit structured citations at the end, and update memory."""
        self.validate_query(question, workspace=workspace, user=user, client_ip=client_ip)

        user_id = user.user_id if user else "anonymous"
        history = await self.memory.get_history(user_id, workspace, session_id)
        standalone_question = await self._reformulate_if_needed(question, history)

        t0 = time.perf_counter()
        docs = await self._retrieve_and_rerank(
            standalone_question,
            workspace=workspace,
            user=user,
            top_k=top_k,
        )
        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        guardrails = _build_guardrail_status(docs)

        yield _sse_event(
            "metadata",
            {
                "session_id": session_id,
                "workspace": workspace,
                "standalone_question": standalone_question,
                "model": self.model_name,
                "retrieval_latency_ms": retrieval_ms,
                "guardrail_status": guardrails,
            },
        )

        if not docs:
            yield _sse_event("token", {"token": EMPTY_CONTEXT_MESSAGE})
            await self.memory.append_turn(
                user_id, workspace, session_id, question, EMPTY_CONTEXT_MESSAGE
            )
            yield _sse_event(
                "citations",
                {
                    "session_id": session_id,
                    "retrieval_latency_ms": retrieval_ms,
                    "guardrail_status": guardrails,
                    "cited_ids": [],
                    "sources": [],
                },
            )
            yield _sse_event("done", {"status": "completed"})
            return

        sources = _to_source_chunks(docs)
        generation_chain = self._build_generation_chain()
        accumulated_tokens: list[str] = []

        try:
            async for chunk in generation_chain.astream(
                {"question": standalone_question, "docs": docs}
            ):
                if chunk:
                    accumulated_tokens.append(chunk)
                    yield _sse_event("token", {"token": chunk})
        except Exception as exc:
            logger.exception("Streaming generation failed in workspace '%s'", workspace)
            yield _sse_event("error", {"error": "llm_stream_error", "detail": str(exc)})
            return

        full_answer = extract_answer("".join(accumulated_tokens))
        cited_ids = _extract_cited_ids(full_answer, len(sources))
        await self.memory.append_turn(user_id, workspace, session_id, question, full_answer)

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                "stream_query",
                user_id=user.user_id if user else None,
                role=user.role if user else None,
                workspace=workspace,
                client_ip=client_ip,
                details={
                    "session_id": session_id,
                    "sources_returned": len(sources),
                    "cited_ids": cited_ids,
                    "retrieval_latency_ms": retrieval_ms,
                },
            )

        yield _sse_event(
            "citations",
            {
                "session_id": session_id,
                "retrieval_latency_ms": retrieval_ms,
                "guardrail_status": guardrails,
                "cited_ids": cited_ids,
                "sources": [src.model_dump() for src in sources],
            },
        )
        yield _sse_event("done", {"status": "completed"})
