"""SHA-256 hashing utilities for document deduplication."""

import hashlib
from pathlib import Path

CHUNK_READ_SIZE = 65536


def compute_sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest for in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(file_path: Path) -> str:
    """Stream a file in fixed chunks and return its hexadecimal SHA-256 digest."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(CHUNK_READ_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
