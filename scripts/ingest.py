"""Offline CLI script to index a directory of PDFs into a ChromaDB workspace."""

import argparse
import logging
from pathlib import Path

from app.core.config import get_settings
from app.core.llm import LLMFactory
from app.core.logging import setup_logging
from app.core.security import AccessLevel
from app.services.loader import DocumentProcessor
from app.services.security_guard import SecurityGuard
from app.services.vectorstore import VectorStoreService
from app.utils.hashing import compute_sha256_file

logger = logging.getLogger(__name__)


def ingest_directory(
    data_dir: Path,
    workspace: str,
    *,
    owner_id: str = "system",
    access_level: AccessLevel = "public",
    redact_pii: bool = False,
) -> None:
    """Ingest all PDFs in `data_dir` into `workspace` with SHA-256 deduplication."""
    settings = get_settings()
    setup_logging(settings.log_level)

    if not data_dir.exists():
        raise FileNotFoundError(f"Directory does not exist: {data_dir}")

    embeddings = LLMFactory.create_embeddings(settings)
    vector_store = VectorStoreService(
        embeddings=embeddings,
        persist_directory=settings.chroma_persist_directory,
        default_k=settings.retriever_k,
        search_type=settings.retriever_search_type,
    )
    processor = DocumentProcessor(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_upload_size_mb=settings.max_upload_size_mb,
        security_guard=SecurityGuard(injection_mode=settings.injection_guard_mode),
    )

    pdf_files = sorted(data_dir.glob("*.pdf"))
    logger.info("Found %d PDF files in %s", len(pdf_files), data_dir)

    for pdf_path in pdf_files:
        file_hash = compute_sha256_file(pdf_path)
        if vector_store.has_document(workspace, file_hash):
            logger.info("Skipping duplicate PDF '%s' (%s)", pdf_path.name, file_hash[:12])
            continue

        processed = processor.load_and_split_pdf(
            pdf_path,
            pdf_path.name,
            file_hash,
            owner_id=owner_id,
            access_level=access_level,
            redact_pii=redact_pii,
        )
        if not processed.chunks:
            logger.warning("No usable text in '%s'; skipping.", pdf_path.name)
            continue

        added = vector_store.add_documents(workspace, processed.chunks, file_hash)
        logger.info("Indexed %d chunks from '%s'", added, pdf_path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest local PDFs into ChromaDB.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/gen_ai"))
    parser.add_argument("--workspace", type=str, default="default")
    parser.add_argument("--owner-id", type=str, default="system")
    parser.add_argument(
        "--access-level",
        choices=["public", "internal", "confidential", "restricted"],
        default="public",
    )
    parser.add_argument("--redact-pii", action="store_true")
    args = parser.parse_args()
    ingest_directory(
        args.data_dir,
        args.workspace,
        owner_id=args.owner_id,
        access_level=args.access_level,
        redact_pii=args.redact_pii,
    )
