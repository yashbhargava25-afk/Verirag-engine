"""Hybrid retrieval combining dense ChromaDB vector search with sparse BM25."""

import re
from typing import Any, Optional

from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from rank_bm25 import BM25Okapi

from app.core.security import AuthenticatedUser
from app.services.vectorstore import VectorStoreService

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_./][a-zA-Z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving compound error codes, IDs, and acronyms."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if any(sep in tok for sep in ("-", "_", ".", "/")):
            sub_parts = [part for part in re.split(r"[-_./]+", tok) if part]
            if len(sub_parts) > 1:
                tokens.extend(sub_parts)
    return tokens


class BM25KeywordRetriever(BaseRetriever):
    """Sparse keyword retriever powered by BM25Okapi over authorized chunks."""

    documents: list[Document] = Field(default_factory=list)
    k: int = 10
    _bm25: Any = None

    def model_post_init(self, __context: Any) -> None:
        if self.documents:
            corpus = [tokenize_for_bm25(doc.page_content) for doc in self.documents]
            self._bm25 = BM25Okapi(corpus)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if not self.documents or self._bm25 is None:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return self.documents[: self.k]
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self.documents, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        # Return positive-scoring matches first; if none match keywords, still return top-k
        positive = [doc for doc, score in ranked if score > 0][: self.k]
        return positive if positive else [doc for doc, _ in ranked[: self.k]]


class HybridRetrieverService:
    """Builds RBAC-filtered dense + BM25 EnsembleRetriever pipelines per query."""

    def __init__(
        self,
        vector_store: VectorStoreService,
        *,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
        candidate_k: int = 10,
    ) -> None:
        self.vector_store = vector_store
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        *,
        workspace: str,
        user: Optional[AuthenticatedUser] = None,
        top_k: Optional[int] = None,
    ) -> list[Document]:
        """Retrieve hybrid dense + BM25 candidates filtered by workspace and user RBAC."""
        authorized_docs = self.vector_store.get_authorized_documents(workspace, user=user)
        if not authorized_docs:
            return []

        k = min(top_k or self.candidate_k, len(authorized_docs))
        dense_retriever = self.vector_store.get_retriever(
            workspace=workspace,
            top_k=k,
            user=user,
        )
        sparse_retriever = BM25KeywordRetriever(documents=authorized_docs, k=k)

        ensemble = EnsembleRetriever(
            retrievers=[dense_retriever, sparse_retriever],
            weights=[self.dense_weight, self.sparse_weight],
        )
        return ensemble.invoke(query)
