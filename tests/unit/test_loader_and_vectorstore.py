"""Unit tests for strict magic-byte validation, TraceRAG chunk metadata, and RBAC."""

from pathlib import Path

import pytest

from app.core.exceptions import AuthorizationError, DocumentNotFoundError, DocumentValidationError
from app.core.security import AuthenticatedUser
from app.services.loader import DocumentProcessor
from app.services.vectorstore import VectorStoreService
from app.utils.hashing import compute_sha256_bytes
from tests.conftest import make_pdf_bytes


def test_validate_pdf_rejects_magic_byte_spoofing(document_processor: DocumentProcessor):
    with pytest.raises(DocumentValidationError, match=".pdf extension"):
        document_processor.validate_pdf_bytes("notes.txt", b"%PDF-1.4\n%%EOF")

    with pytest.raises(DocumentValidationError, match="empty"):
        document_processor.validate_pdf_bytes("empty.pdf", b"")

    with pytest.raises(DocumentValidationError, match="Windows PE executable"):
        document_processor.validate_pdf_bytes("malware.pdf", b"MZ\x90\x00fake-exe")

    with pytest.raises(DocumentValidationError, match="missing %PDF"):
        document_processor.validate_pdf_bytes("fake.pdf", b"not-a-pdf")

    with pytest.raises(DocumentValidationError, match="missing %%EOF"):
        document_processor.validate_pdf_bytes("truncated.pdf", b"%PDF-1.7\nbroken-body")


def test_load_split_metadata_pii_and_rbac_delete(
    tmp_path: Path,
    document_processor: DocumentProcessor,
    vector_store: VectorStoreService,
):
    pdf_bytes = make_pdf_bytes(
        ("Contact security@acme.org regarding architecture. " * 8).strip()
    )
    file_hash = compute_sha256_bytes(pdf_bytes)
    pdf_path = tmp_path / "arch.pdf"
    pdf_path.write_bytes(pdf_bytes)

    processed = document_processor.load_and_split_pdf(
        pdf_path,
        "arch.pdf",
        file_hash,
        owner_id="alice",
        access_level="confidential",
        redact_pii=True,
    )
    chunks = processed.chunks
    assert len(chunks) >= 2
    assert processed.pii_redacted_chunks >= 1
    assert all("security@acme.org" not in c.page_content for c in chunks)
    assert all("[REDACTED_EMAIL]" in c.page_content for c in chunks)
    assert all(c.metadata["doc_id"] == file_hash for c in chunks)
    assert all(c.metadata["page_number"] == 1 for c in chunks)
    assert all(c.metadata["char_end"] > c.metadata["char_start"] for c in chunks)

    vector_store.add_documents("team-alpha", chunks, file_hash)

    # Low-clearance other user cannot see confidential doc owned by alice
    low_user = AuthenticatedUser(user_id="bob", role="viewer", clearance="internal")
    assert vector_store.list_documents("team-alpha", user=low_user).total_documents == 0

    # Alice (owner) can see and delete it; bob cannot delete it
    alice = AuthenticatedUser(user_id="alice", role="editor", clearance="internal")
    assert vector_store.list_documents("team-alpha", user=alice).total_documents == 1

    with pytest.raises(AuthorizationError):
        vector_store.delete_document("team-alpha", file_hash, user=low_user)

    deleted = vector_store.delete_document("team-alpha", file_hash, user=alice)
    assert deleted == len(chunks)

    with pytest.raises(DocumentNotFoundError):
        vector_store.delete_document("team-alpha", file_hash, user=alice)
