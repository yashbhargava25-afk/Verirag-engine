"""Asynchronous multi-PDF ingestion service with SHA-256 deduplication and security controls."""

import asyncio
import logging
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks

from app.core.audit import AuditLogger
from app.core.exceptions import DocumentNotFoundError
from app.core.security import AccessLevel
from app.models.schemas import FileIngestionStatus, IngestJobResponse
from app.services.loader import DocumentProcessor
from app.services.vectorstore import VectorStoreService
from app.utils.hashing import compute_sha256_bytes

logger = logging.getLogger(__name__)


@dataclass
class _StagedFile:
    filename: str
    file_hash: str
    staged_path: Path


class IngestionService:
    """Coordinates multi-PDF staging, SHA-256 deduplication, PII/injection guards, and indexing."""

    def __init__(
        self,
        processor: DocumentProcessor,
        vector_store: VectorStoreService,
        upload_dir: Path,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.processor = processor
        self.vector_store = vector_store
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.audit_logger = audit_logger
        self._jobs: dict[str, IngestJobResponse] = {}
        self._lock = asyncio.Lock()

    async def enqueue_files(
        self,
        workspace: str,
        files: list[tuple[str, bytes]],
        background_tasks: BackgroundTasks,
        *,
        owner_id: str = "system",
        access_level: AccessLevel = "internal",
        redact_pii: bool = False,
        client_ip: Optional[str] = None,
    ) -> IngestJobResponse:
        """Validate uploads, deduplicate via SHA-256, stage unique PDFs, and queue indexing."""
        job_id = uuid.uuid4().hex
        job_dir = self.upload_dir / job_id
        seen_hashes_in_batch: set[str] = set()
        file_statuses: list[FileIngestionStatus] = []
        staged_files: list[_StagedFile] = []

        for idx, (raw_name, content) in enumerate(files):
            filename = Path(raw_name or f"document_{idx}.pdf").name
            self.processor.validate_pdf_bytes(filename, content)
            file_hash = compute_sha256_bytes(content)

            already_indexed = await asyncio.to_thread(
                self.vector_store.has_document, workspace, file_hash
            )
            if already_indexed or file_hash in seen_hashes_in_batch:
                reason = (
                    "Duplicate of an already-indexed document in this workspace."
                    if already_indexed
                    else "Duplicate of another file in the same upload batch."
                )
                file_statuses.append(
                    FileIngestionStatus(
                        filename=filename,
                        document_id=file_hash,
                        file_hash=file_hash,
                        status="skipped_duplicate",
                        chunks_created=0,
                        message=reason,
                    )
                )
                continue

            seen_hashes_in_batch.add(file_hash)
            job_dir.mkdir(parents=True, exist_ok=True)
            staged_path = job_dir / f"{file_hash}.pdf"
            await asyncio.to_thread(staged_path.write_bytes, content)

            staged_files.append(
                _StagedFile(filename=filename, file_hash=file_hash, staged_path=staged_path)
            )
            file_statuses.append(
                FileIngestionStatus(
                    filename=filename,
                    document_id=file_hash,
                    file_hash=file_hash,
                    status="queued",
                    chunks_created=0,
                    message="Queued for background indexing.",
                )
            )

        now = datetime.now(timezone.utc)
        initial_status = "queued" if staged_files else "completed"
        job = IngestJobResponse(
            job_id=job_id,
            workspace=workspace,
            status=initial_status,
            files=file_statuses,
            created_at=now,
            completed_at=now if not staged_files else None,
        )

        async with self._lock:
            self._jobs[job_id] = job

        if self.audit_logger is not None:
            self.audit_logger.log_event(
                "upload_enqueued",
                user_id=owner_id,
                workspace=workspace,
                client_ip=client_ip,
                details={
                    "job_id": job_id,
                    "access_level": access_level,
                    "redact_pii": redact_pii,
                    "total_files": len(files),
                    "queued_files": len(staged_files),
                },
            )

        if staged_files:
            background_tasks.add_task(
                self.process_job,
                job_id,
                workspace,
                staged_files,
                job_dir,
                owner_id,
                access_level,
                redact_pii,
                client_ip,
            )

        return job

    async def process_job(
        self,
        job_id: str,
        workspace: str,
        staged_files: list[_StagedFile],
        job_dir: Path,
        owner_id: str = "system",
        access_level: AccessLevel = "internal",
        redact_pii: bool = False,
        client_ip: Optional[str] = None,
    ) -> None:
        """Parse, sanitize, redact PII, chunk, and index all staged PDFs in the background."""
        await self._update_job_status(job_id, "processing")
        failures = 0

        try:
            for item in staged_files:
                await self._update_file_status(job_id, item.file_hash, status="processing")
                try:
                    processed = await asyncio.to_thread(
                        self.processor.load_and_split_pdf,
                        item.staged_path,
                        item.filename,
                        item.file_hash,
                        owner_id=owner_id,
                        access_level=access_level,
                        redact_pii=redact_pii,
                    )

                    if processed.flagged_chunks > 0 and self.audit_logger is not None:
                        self.audit_logger.log_event(
                            "indirect_injection_detected",
                            status="flagged",
                            user_id=owner_id,
                            workspace=workspace,
                            client_ip=client_ip,
                            details={
                                "filename": item.filename,
                                "document_id": item.file_hash,
                                "flagged_chunks": processed.flagged_chunks,
                                "blocked_chunks": processed.blocked_chunks,
                                "findings": processed.injection_findings,
                            },
                        )

                    if processed.pii_redacted_chunks > 0 and self.audit_logger is not None:
                        self.audit_logger.log_event(
                            "pii_redacted",
                            user_id=owner_id,
                            workspace=workspace,
                            client_ip=client_ip,
                            details={
                                "filename": item.filename,
                                "document_id": item.file_hash,
                                "redacted_chunks": processed.pii_redacted_chunks,
                                "counts": processed.pii_counts,
                            },
                        )

                    if not processed.chunks:
                        failures += 1
                        await self._update_file_status(
                            job_id,
                            item.file_hash,
                            status="failed",
                            chunks_created=0,
                            message="No usable text chunks remained after extraction and security checks.",
                        )
                        continue

                    count = await asyncio.to_thread(
                        self.vector_store.add_documents, workspace, processed.chunks, item.file_hash
                    )
                    await self._update_file_status(
                        job_id,
                        item.file_hash,
                        status="completed",
                        chunks_created=count,
                        message="Indexed successfully.",
                        pii_redacted=processed.pii_redacted_chunks > 0,
                        security_flagged=processed.flagged_chunks > 0,
                    )
                except Exception as exc:
                    failures += 1
                    logger.exception("Failed to ingest '%s': %s", item.filename, exc)
                    await self._update_file_status(
                        job_id,
                        item.file_hash,
                        status="failed",
                        chunks_created=0,
                        message=str(exc),
                    )
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

        if failures == 0:
            final_status = "completed"
        elif failures == len(staged_files):
            final_status = "failed"
        else:
            final_status = "partial_failure"

        await self._update_job_status(
            job_id, final_status, completed_at=datetime.now(timezone.utc)
        )

    async def get_job(self, job_id: str) -> IngestJobResponse:
        """Return the current status of an ingestion job."""
        async with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise DocumentNotFoundError(f"Ingestion job '{job_id}' was not found.")
        return job

    async def _update_job_status(
        self, job_id: str, status: str, completed_at: datetime | None = None
    ) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = status  # type: ignore[assignment]
                if completed_at is not None:
                    job.completed_at = completed_at

    async def _update_file_status(
        self,
        job_id: str,
        file_hash: str,
        *,
        status: str,
        chunks_created: int | None = None,
        message: str | None = None,
        pii_redacted: bool | None = None,
        security_flagged: bool | None = None,
    ) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for entry in job.files:
                if entry.file_hash == file_hash and entry.status != "skipped_duplicate":
                    entry.status = status  # type: ignore[assignment]
                    if chunks_created is not None:
                        entry.chunks_created = chunks_created
                    if message is not None:
                        entry.message = message
                    if pii_redacted is not None:
                        entry.pii_redacted = pii_redacted
                    if security_flagged is not None:
                        entry.security_flagged = security_flagged
                    break
