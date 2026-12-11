"""Document upload, inspection, and deletion endpoints with RBAC & audit logging."""

import asyncio
from typing import Optional

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Query,
    Request,
    UploadFile,
    status,
)

from app.api.dependencies import (
    enforce_rate_limit,
    get_app_settings,
    get_audit_logger,
    get_client_ip,
    get_ingestion_service,
    get_vector_store,
)
from app.core.audit import AuditLogger
from app.core.config import Settings
from app.core.exceptions import AuthorizationError, DocumentValidationError
from app.core.security import AccessLevel, AuthenticatedUser
from app.models.schemas import (
    WORKSPACE_PATTERN,
    DeleteDocumentResponse,
    DocumentListResponse,
    IngestJobResponse,
    WorkspaceStatsResponse,
)
from app.services.ingestion import IngestionService
from app.services.vectorstore import VectorStoreService

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=IngestJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload PDFs with magic-byte validation, SHA-256 deduplication, and optional PII redaction",
)
async def upload_documents(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(..., description="One or more PDF files to index"),
    workspace: str = Form(
        default="default",
        pattern=WORKSPACE_PATTERN,
        description="Target workspace collection",
    ),
    access_level: AccessLevel = Form(
        default="internal",
        description="RBAC access level (public | internal | confidential | restricted)",
    ),
    redact_pii: Optional[bool] = Form(
        default=None,
        description="Override REDACT_PII_DEFAULT to mask sensitive PII before embedding",
    ),
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    settings: Settings = Depends(get_app_settings),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> IngestJobResponse:
    """Accept multi-PDF uploads for users with editor or admin roles."""
    client_ip = get_client_ip(request)
    if user.role not in ("editor", "admin"):
        audit_logger.log_event(
            "access_denied",
            status="denied",
            user_id=user.user_id,
            role=user.role,
            workspace=workspace,
            client_ip=client_ip,
            details={"action": "upload_documents"},
        )
        raise AuthorizationError("Only 'editor' or 'admin' roles may upload documents.")

    if not files:
        raise DocumentValidationError("At least one PDF file must be uploaded.")

    effective_redact_pii = settings.redact_pii_default if redact_pii is None else redact_pii
    file_payloads: list[tuple[str, bytes]] = []
    for upload in files:
        content = await upload.read()
        file_payloads.append((upload.filename or "document.pdf", content))
        await upload.close()

    return await ingestion_service.enqueue_files(
        workspace=workspace,
        files=file_payloads,
        background_tasks=background_tasks,
        owner_id=user.user_id,
        access_level=access_level,
        redact_pii=effective_redact_pii,
        client_ip=client_ip,
    )


@router.get(
    "/jobs/{job_id}",
    response_model=IngestJobResponse,
    summary="Check the status of a background ingestion job",
)
async def get_ingestion_job(
    job_id: str,
    _user: AuthenticatedUser = Depends(enforce_rate_limit),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
) -> IngestJobResponse:
    """Return per-file and overall status for an ingestion job."""
    return await ingestion_service.get_job(job_id)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List authorized indexed documents and chunk counts in a workspace",
)
async def list_documents(
    workspace: str = Query(default="default", pattern=WORKSPACE_PATTERN),
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> DocumentListResponse:
    """List documents visible to the caller based on owner_id and RBAC clearance."""
    return await asyncio.to_thread(vector_store.list_documents, workspace, user)


@router.get(
    "/stats",
    response_model=WorkspaceStatsResponse,
    summary="Inspect authorized chunk and document counts for a workspace collection",
)
async def workspace_stats(
    workspace: str = Query(default="default", pattern=WORKSPACE_PATTERN),
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> WorkspaceStatsResponse:
    """Return ChromaDB collection statistics filtered by caller RBAC."""
    return await asyncio.to_thread(vector_store.get_workspace_stats, workspace, user)


@router.delete(
    "/{document_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete a specific indexed document owned by the caller (or admin)",
)
async def delete_document(
    request: Request,
    document_id: str,
    workspace: str = Query(default="default", pattern=WORKSPACE_PATTERN),
    user: AuthenticatedUser = Depends(enforce_rate_limit),
    vector_store: VectorStoreService = Depends(get_vector_store),
    audit_logger: AuditLogger = Depends(get_audit_logger),
) -> DeleteDocumentResponse:
    """Remove every chunk belonging to `document_id` if owned by caller or admin."""
    client_ip = get_client_ip(request)
    try:
        deleted_chunks = await asyncio.to_thread(
            vector_store.delete_document, workspace, document_id, user
        )
    except AuthorizationError:
        audit_logger.log_event(
            "access_denied",
            status="denied",
            user_id=user.user_id,
            role=user.role,
            workspace=workspace,
            client_ip=client_ip,
            details={"action": "delete_document", "document_id": document_id},
        )
        raise

    audit_logger.log_event(
        "delete_document",
        user_id=user.user_id,
        role=user.role,
        workspace=workspace,
        client_ip=client_ip,
        details={"document_id": document_id, "deleted_chunks": deleted_chunks},
    )
    return DeleteDocumentResponse(
        workspace=workspace,
        document_id=document_id,
        deleted_chunks=deleted_chunks,
    )
