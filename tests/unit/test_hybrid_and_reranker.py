"""Unit tests for BM25+Chroma hybrid retrieval and FlashRank/lexical reranking."""

from langchain_core.documents import Document

from app.core.security import AuthenticatedUser
from app.services.reranker import RerankerService
from app.services.retriever import HybridRetrieverService
from app.services.vectorstore import VectorStoreService


def test_hybrid_retriever_finds_exact_error_codes_and_respects_rbac(
    vector_store: VectorStoreService,
    hybrid_retriever: HybridRetrieverService,
):
    public_doc = Document(
        page_content="Service gateway returns ERR-5042 when upstream timeout occurs.",
        metadata={
            "doc_id": "doc_pub",
            "document_id": "doc_pub",
            "file_hash": "doc_pub",
            "filename": "runbook.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "char_start": 0,
            "char_end": 62,
            "owner_id": "admin_1",
            "access_level": "public",
        },
    )
    secret_doc = Document(
        page_content="Root key rotation uses ERR-9999 emergency override token.",
        metadata={
            "doc_id": "doc_sec",
            "document_id": "doc_sec",
            "file_hash": "doc_sec",
            "filename": "vault.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "char_start": 0,
            "char_end": 58,
            "owner_id": "admin_1",
            "access_level": "restricted",
        },
    )
    vector_store.add_documents("ops", [public_doc], "doc_pub")
    vector_store.add_documents("ops", [secret_doc], "doc_sec")

    viewer = AuthenticatedUser(user_id="bob", role="viewer", clearance="internal")
    results = hybrid_retriever.retrieve("ERR-5042 timeout", workspace="ops", user=viewer)
    assert len(results) == 1
    assert results[0].metadata["doc_id"] == "doc_pub"

    # Viewer with internal clearance must NOT retrieve restricted ERR-9999 doc
    blocked = hybrid_retriever.retrieve("ERR-9999 override", workspace="ops", user=viewer)
    assert all(doc.metadata["doc_id"] != "doc_sec" for doc in blocked)

    # Admin retrieves both
    admin = AuthenticatedUser(user_id="root", role="admin", clearance="restricted")
    admin_results = hybrid_retriever.retrieve("ERR-9999 override", workspace="ops", user=admin)
    assert any(doc.metadata["doc_id"] == "doc_sec" for doc in admin_results)


def test_reranker_scores_and_limits_to_top_n_with_mock_flashrank():
    class StubFlashRank:
        def rerank(self, request):
            # Reverse order with descending synthetic scores
            n = len(request.passages)
            return [
                {"id": p["id"], "score": float(p["id"] + 1) / n}
                for p in reversed(request.passages)
            ]

    docs = [
        Document(page_content=f"Passage {i}", metadata={"chunk_index": i})
        for i in range(6)
    ]
    reranker = RerankerService(enabled=True, provider="flashrank", top_n=4, ranker=StubFlashRank())
    top_docs = reranker.rerank("query", docs)
    assert len(top_docs) == 4
    assert [d.metadata["chunk_index"] for d in top_docs] == [5, 4, 3, 2]
    assert all("rerank_score" in d.metadata for d in top_docs)
