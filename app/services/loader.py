"""Strict PDF magic-byte validation, extraction, PII redaction, and semantic chunking."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.exceptions import DocumentValidationError
from app.core.security import AccessLevel
from app.services.security_guard import SecurityGuard
from app.utils.text import remove_non_utf8

PDF_MAGIC_PREFIXES = (b"%PDF-1.", b"%PDF-2.")
FORBIDDEN_MAGIC_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "Windows PE executable"),
    (b"\x7fELF", "ELF binary executable"),
    (b"PK\x03\x04", "ZIP/Office archive"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF8", "GIF image"),
    (b"<!DOCTYPE", "HTML document"),
    (b"<html", "HTML document"),
    (b"<script", "Script payload"),
    (b"<?php", "PHP script"),
)


@dataclass
class ProcessedDocumentResult:
    """Chunks and security scan telemetry produced from a PDF file."""

    chunks: list[Document]
    pii_redacted_chunks: int = 0
    pii_counts: dict[str, int] = field(default_factory=dict)
    flagged_chunks: int = 0
    blocked_chunks: int = 0
    injection_findings: list[str] = field(default_factory=list)


class DocumentProcessor:
    """Validates PDF magic-byte signatures, runs security guards, and chunks text."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_upload_size_mb: int = 50,
        security_guard: Optional[SecurityGuard] = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_upload_bytes = max_upload_size_mb * 1024 * 1024
        self.security_guard = security_guard or SecurityGuard()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def validate_pdf_bytes(self, filename: str, content: bytes) -> None:
        """Inspect magic-byte MIME signatures, PDF structure, and upload size limits."""
        if not filename.lower().endswith(".pdf"):
            raise DocumentValidationError(f"File '{filename}' must have a .pdf extension.")
        if not content:
            raise DocumentValidationError(f"File '{filename}' is empty.")
        if len(content) > self.max_upload_bytes:
            max_mb = self.max_upload_bytes // (1024 * 1024)
            raise DocumentValidationError(
                f"File '{filename}' exceeds the maximum allowed size of {max_mb} MB."
            )

        leading = content.lstrip()
        lower_leading = leading[:32].lower()
        for sig, label in FORBIDDEN_MAGIC_SIGNATURES:
            if leading.startswith(sig) or lower_leading.startswith(sig.lower()):
                raise DocumentValidationError(
                    f"File '{filename}' rejected by magic-byte inspection (detected {label})."
                )

        if not leading[:10].startswith(PDF_MAGIC_PREFIXES):
            raise DocumentValidationError(
                f"File '{filename}' failed magic-byte inspection: missing %PDF-1.x/2.x header."
            )

        if b"%%EOF" not in content[-2048:]:
            raise DocumentValidationError(
                f"File '{filename}' failed PDF structural inspection: missing %%EOF trailer."
            )

    def load_and_split_pdf(
        self,
        file_path: Path,
        filename: str,
        file_hash: str,
        *,
        owner_id: str = "system",
        access_level: AccessLevel = "internal",
        redact_pii: bool = False,
    ) -> ProcessedDocumentResult:
        """Extract PDF pages, apply PII redaction & prompt-injection sanitization, and chunk."""
        ingested_at = datetime.now(timezone.utc).isoformat()
        result = ProcessedDocumentResult(chunks=[])
        cleaned_pages: list[Document] = []

        with pymupdf.open(str(file_path)) as pdf_doc:
            for page_idx, page in enumerate(pdf_doc):
                raw_text = remove_non_utf8(page.get_text("text")).strip()
                if not raw_text:
                    continue

                page_pii_redacted = False
                if redact_pii:
                    pii_res = self.security_guard.redact_pii(raw_text)
                    raw_text = pii_res.text
                    page_pii_redacted = pii_res.redacted
                    if pii_res.redacted:
                        result.pii_redacted_chunks += 1
                        for pii_type, count in pii_res.redaction_counts.items():
                            result.pii_counts[pii_type] = result.pii_counts.get(pii_type, 0) + count

                cleaned_pages.append(
                    Document(
                        page_content=raw_text,
                        metadata={
                            "doc_id": file_hash,
                            "document_id": file_hash,
                            "file_hash": file_hash,
                            "filename": filename,
                            "page": page_idx,
                            "page_number": page_idx + 1,
                            "owner_id": owner_id,
                            "access_level": access_level,
                            "pii_redacted": page_pii_redacted,
                            "ingested_at": ingested_at,
                        },
                    )
                )

        if not cleaned_pages:
            return result

        split_docs = self.splitter.split_documents(cleaned_pages)
        safe_chunks: list[Document] = []
        chunk_counter = 0

        for doc in split_docs:
            start_idx = int(doc.metadata.pop("start_index", 0) or 0)
            sec_res = self.security_guard.sanitize_chunk(doc.page_content)

            if sec_res.flagged:
                result.flagged_chunks += 1
                for finding in sec_res.findings:
                    if finding not in result.injection_findings:
                        result.injection_findings.append(finding)

            if sec_res.blocked or not sec_res.text:
                result.blocked_chunks += 1
                continue

            doc.page_content = sec_res.text
            doc.metadata["chunk_index"] = chunk_counter
            doc.metadata["char_start"] = start_idx
            doc.metadata["char_end"] = start_idx + len(sec_res.text)
            doc.metadata["security_flagged"] = sec_res.flagged
            safe_chunks.append(doc)
            chunk_counter += 1

        result.chunks = safe_chunks
        return result
