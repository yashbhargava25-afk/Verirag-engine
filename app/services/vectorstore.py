"""Persistent ChromaDB service supporting isolated workspaces and document-level RBAC."""

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from app.core.exceptions import AuthorizationError, DocumentNotFoundError, VectorStoreError
from app.core.security import AuthenticatedUser, allowed_access_levels
from app.models.schemas import (
    DocumentListResponse,
    IndexedDocumentInfo,
    WorkspaceStatsResponse,
)
from app.utils.text import sanitize_collection_name

logger = logging.getLogger(__name__)


def build_rbac_where_filter(user: Optional[AuthenticatedUser]) -> Optional[dict[str, Any]]:
    """Construct a ChromaDB `where` clause enforcing document owner/clearance RBAC."""
    if user is None or user.role == "admin":
        return None
    permitted_levels = allowed_access_levels(user.clearance)
    return {
        "$or": [
            {"owner_id": user.user_id},
            {"access_level": {"$in": permitted_levels}},
        ]
    }


class VectorStoreService:
    """Manages persistent ChromaDB storage, workspace collections, and RBAC filtering."""

    def __init__(
        self,
        embeddings: Embeddings,
        persist_directory: Path,
        default_k: int = 10,
        search_type: str = "similarity",
        client: Optional[ClientAPI] = None,
    ) -> None:
        self.embeddings = embeddings
        self.persist_directory = Path(persist_directory)
        self.default_k = default_k
        self.search_type = search_type

        if client is not None:
            self.client = client
        else:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )

        self._stores: dict[str, Chroma] = {}

    def _get_store(self, workspace: str) -> Chroma:
        collection_name = sanitize_collection_name(workspace)
        if collection_name not in self._stores:
            self._stores[collection_name] = Chroma(
                client=self.client,
                collection_name=collection_name,
                embedding_function=self.embeddings,
            )
        return self._stores[collection_name]

    def _get_collection(self, workspace: str) -> Any:
        collection_name = sanitize_collection_name(workspace)
        return self.client.get_or_create_collection(name=collection_name)

    def has_document(self, workspace: str, file_hash: str) -> bool:
        """Check whether a document with the given SHA-256 hash exists in the workspace."""
        try:
            collection = self._get_collection(workspace)
            existing = collection.get(where={"file_hash": file_hash}, limit=1, include=[])
            return bool(existing.get("ids"))
        except Exception as exc:
            raise VectorStoreError(f"Failed to check document existence: {exc}") from exc

    def add_documents(
        self, workspace: str, documents: list[Document], file_hash: str
    ) -> int:
        """Index document chunks into the workspace collection with deterministic IDs."""
        if not documents:
            return 0
        try:
            store = self._get_store(workspace)
            ids = [f"{file_hash}_{idx}" for idx in range(len(documents))]
            store.add_documents(documents=documents, ids=ids)
            logger.info(
                "Indexed %d chunks for document '%s' in workspace '%s'",
                len(documents),
                file_hash,
                workspace,
            )
            return len(documents)
        except Exception as exc:
            raise VectorStoreError(f"Failed to add documents to ChromaDB: {exc}") from exc

    def get_authorized_documents(
        self,
        workspace: str,
        user: Optional[AuthenticatedUser] = None,
    ) -> list[Document]:
        """Return all stored chunks in `workspace` that `user` is authorized to access."""
        try:
            collection = self._get_collection(workspace)
            where_filter = build_rbac_where_filter(user)
            records = collection.get(where=where_filter, include=["documents", "metadatas"])
            texts = records.get("documents") or []
            metadatas = records.get("metadatas") or []
            docs: list[Document] = []
            for text, meta in zip(texts, metadatas):
                if text is None:
                    continue
                docs.append(Document(page_content=text, metadata=dict(meta or {})))
            return docs
        except Exception as exc:
            raise VectorStoreError(f"Failed to fetch authorized chunks: {exc}") from exc

    def list_documents(
        self,
        workspace: str,
        user: Optional[AuthenticatedUser] = None,
    ) -> DocumentListResponse:
        """Return all indexed documents visible to `user` in `workspace`."""
        try:
            collection = self._get_collection(workspace)
            where_filter = build_rbac_where_filter(user)
            records = collection.get(where=where_filter, include=["metadatas"])
            metadatas = records.get("metadatas") or []

            grouped: dict[str, dict[str, Any]] = defaultdict(
                lambda: {
                    "chunk_count": 0,
                    "pages": set(),
                    "filename": "unknown",
                    "file_hash": "",
                    "owner_id": "system",
                    "access_level": "internal",
                    "pii_redacted": False,
                    "security_flagged": False,
                    "ingested_at": None,
                }
            )
            for meta in metadatas:
                if not meta:
                    continue
                doc_id = str(meta.get("doc_id") or meta.get("document_id") or meta.get("file_hash") or "unknown")
                entry = grouped[doc_id]
                entry["chunk_count"] += 1
                if meta.get("page_number") is not None:
                    entry["pages"].add(int(meta["page_number"]))
                elif meta.get("page") is not None:
                    entry["pages"].add(int(meta["page"]) + 1)
                entry["filename"] = str(meta.get("filename") or entry["filename"])
                entry["file_hash"] = str(meta.get("file_hash") or doc_id)
                entry["owner_id"] = str(meta.get("owner_id") or entry["owner_id"])
                entry["access_level"] = str(meta.get("access_level") or entry["access_level"])
                entry["pii_redacted"] = bool(entry["pii_redacted"] or meta.get("pii_redacted"))
                entry["security_flagged"] = bool(entry["security_flagged"] or meta.get("security_flagged"))
                if meta.get("ingested_at"):
                    entry["ingested_at"] = str(meta.get("ingested_at"))

            documents = [
                IndexedDocumentInfo(
                    document_id=doc_id,
                    filename=info["filename"],
                    file_hash=info["file_hash"],
                    workspace=workspace,
                    owner_id=info["owner_id"],
                    access_level=info["access_level"],
                    pii_redacted=info["pii_redacted"],
                    security_flagged=info["security_flagged"],
                    page_count=len(info["pages"]) if info["pages"] else 1,
                    chunk_count=info["chunk_count"],
                    ingested_at=info["ingested_at"],
                )
                for doc_id, info in sorted(grouped.items(), key=lambda item: item[1]["filename"])
            ]
            total_chunks = sum(doc.chunk_count for doc in documents)
            return DocumentListResponse(
                workspace=workspace,
                total_documents=len(documents),
                total_chunks=total_chunks,
                documents=documents,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to list documents: {exc}") from exc

    def get_workspace_stats(
        self,
        workspace: str,
        user: Optional[AuthenticatedUser] = None,
    ) -> WorkspaceStatsResponse:
        """Return chunk and document counts visible to `user` in a workspace collection."""
        listing = self.list_documents(workspace, user=user)
        return WorkspaceStatsResponse(
            workspace=workspace,
            collection_name=sanitize_collection_name(workspace),
            total_documents=listing.total_documents,
            total_chunks=listing.total_chunks,
        )

    def delete_document(
        self,
        workspace: str,
        document_id: str,
        user: Optional[AuthenticatedUser] = None,
    ) -> int:
        """Delete all chunks for `document_id` if `user` owns it or has admin role."""
        try:
            collection = self._get_collection(workspace)
            existing = collection.get(where={"document_id": document_id}, include=["metadatas"])
            matched_ids = existing.get("ids") or []
            if not matched_ids:
                raise DocumentNotFoundError(
                    f"Document '{document_id}' was not found in workspace '{workspace}'."
                )

            if user is not None and user.role != "admin":
                metadatas = existing.get("metadatas") or []
                owners = {str((m or {}).get("owner_id") or "system") for m in metadatas}
                if user.user_id not in owners:
                    raise AuthorizationError(
                        f"User '{user.user_id}' is not permitted to delete document '{document_id}'."
                    )

            collection.delete(where={"document_id": document_id})
            logger.info(
                "Deleted %d chunks for document '%s' from workspace '%s'",
                len(matched_ids),
                document_id,
                workspace,
            )
            return len(matched_ids)
        except (DocumentNotFoundError, AuthorizationError):
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete document: {exc}") from exc

    def get_retriever(
        self,
        workspace: str,
        top_k: Optional[int] = None,
        user: Optional[AuthenticatedUser] = None,
    ) -> VectorStoreRetriever:
        """Return a LangChain Chroma retriever scoped to workspace and user RBAC."""
        store = self._get_store(workspace)
        k = top_k if top_k is not None else self.default_k
        search_kwargs: dict[str, Any] = {"k": k}
        where_filter = build_rbac_where_filter(user)
        if where_filter is not None:
            search_kwargs["filter"] = where_filter
        return store.as_retriever(
            search_type=self.search_type,
            search_kwargs=search_kwargs,
        )

    def health_check(self) -> bool:
        """Verify that the ChromaDB client is responsive."""
        try:
            self.client.heartbeat()
            return True
        except Exception:
            logger.exception("ChromaDB health check failed")
            return False
