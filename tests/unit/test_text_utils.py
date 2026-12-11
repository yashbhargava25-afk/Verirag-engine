"""Unit tests for text and SHA-256 hashing utilities."""

from pathlib import Path

from app.utils.hashing import compute_sha256_bytes, compute_sha256_file
from app.utils.text import extract_answer, remove_non_utf8, sanitize_collection_name


def test_remove_non_utf8_preserves_valid_text():
    assert remove_non_utf8("Hello RAG\ud800 World") == "Hello RAG World"


def test_extract_answer_strips_prefix_and_handles_multiline():
    raw = "Preamble\nAnswer: Line 1\nLine 2  "
    assert extract_answer(raw) == "Line 1\nLine 2"
    assert extract_answer("Direct response") == "Direct response"


def test_sanitize_collection_name_meets_chromadb_constraints():
    name = sanitize_collection_name("my workspace!@#")
    assert name.startswith("ws_")
    assert 3 <= len(name) <= 63
    assert sanitize_collection_name("!!!") == "ws_default"


def test_compute_sha256_matches_bytes_and_file(tmp_path: Path):
    payload = b"sample-pdf-bytes"
    file_path = tmp_path / "sample.bin"
    file_path.write_bytes(payload)
    assert compute_sha256_bytes(payload) == compute_sha256_file(file_path)
