"""Text normalization, answer extraction, and ChromaDB collection naming helpers."""

import re


def remove_non_utf8(text: str) -> str:
    """Strip invalid UTF-8 surrogate/byte sequences from extracted PDF text."""
    return text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")


def extract_answer(text: str, pattern: str = r"Answer:\s*(.*)") -> str:
    """Extract clean answer text if the model includes an 'Answer:' prefix."""
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def sanitize_collection_name(workspace: str) -> str:
    """Map a workspace identifier to a valid ChromaDB collection name (3-63 chars)."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", workspace.strip())
    cleaned = re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", cleaned)
    if not cleaned:
        cleaned = "default"
    name = f"ws_{cleaned}"
    return name[:63].rstrip("._-")
