"""Lightweight cross-encoder reranking with FlashRank and deterministic lexical fallback."""

import logging
from typing import Any, Literal, Optional

from langchain_core.documents import Document

from app.services.retriever import tokenize_for_bm25

logger = logging.getLogger(__name__)


class RerankerService:
    """Re-scores retrieved candidate chunks and returns the top-N most relevant."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        provider: Literal["flashrank", "lexical"] = "flashrank",
        flashrank_model: str = "ms-marco-MiniLM-L-12-v2",
        top_n: int = 4,
        ranker: Optional[Any] = None,
    ) -> None:
        self.enabled = enabled
        self.provider = provider
        self.flashrank_model = flashrank_model
        self.top_n = top_n
        self._ranker = ranker

    def _get_flashrank_ranker(self) -> Optional[Any]:
        if self._ranker is not None:
            return self._ranker
        try:
            from flashrank import Ranker

            self._ranker = Ranker(model_name=self.flashrank_model, max_length=512)
            return self._ranker
        except Exception as exc:
            logger.warning(
                "FlashRank initialization failed (%s); falling back to lexical reranker.",
                exc,
            )
            return None

    def rerank(
        self,
        query: str,
        documents: list[Document],
        *,
        top_n: Optional[int] = None,
    ) -> list[Document]:
        """Re-score candidate documents and keep the top `top_n` chunks."""
        limit = top_n if top_n is not None else self.top_n
        if not documents:
            return []
        if not self.enabled or len(documents) <= 1:
            return documents[:limit]

        if self.provider == "flashrank":
            ranker = self._get_flashrank_ranker()
            if ranker is not None:
                try:
                    return self._rerank_with_flashrank(ranker, query, documents, limit)
                except Exception as exc:
                    logger.warning(
                        "FlashRank rerank failed (%s); falling back to lexical reranker.",
                        exc,
                    )

        return self._rerank_lexical(query, documents, limit)

    @staticmethod
    def _rerank_with_flashrank(
        ranker: Any,
        query: str,
        documents: list[Document],
        limit: int,
    ) -> list[Document]:
        from flashrank import RerankRequest

        passages = [
            {"id": idx, "text": doc.page_content, "meta": doc.metadata}
            for idx, doc in enumerate(documents)
        ]
        request = RerankRequest(query=query, passages=passages)
        scored = ranker.rerank(request)

        reranked: list[Document] = []
        for item in scored[:limit]:
            idx = int(item["id"])
            doc = documents[idx]
            copied = Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": float(item.get("score", 0.0))},
            )
            reranked.append(copied)
        return reranked

    @staticmethod
    def _rerank_lexical(
        query: str,
        documents: list[Document],
        limit: int,
    ) -> list[Document]:
        query_tokens = set(tokenize_for_bm25(query))
        query_lower = query.lower().strip()

        scored_docs: list[tuple[float, int, Document]] = []
        for idx, doc in enumerate(documents):
            text_lower = doc.page_content.lower()
            doc_tokens = set(tokenize_for_bm25(doc.page_content))
            overlap = len(query_tokens & doc_tokens)
            coverage = overlap / max(len(query_tokens), 1)
            phrase_bonus = 0.5 if (query_lower and query_lower in text_lower) else 0.0
            score = round(coverage + phrase_bonus, 6)
            copied = Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": score},
            )
            scored_docs.append((score, -idx, copied))

        scored_docs.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [doc for _, _, doc in scored_docs[:limit]]
