"""Build deterministic multi-page technical and cybersecurity PDFs for RAG benchmarking."""

from pathlib import Path

import pymupdf

SAMPLE_DOCS: dict[str, list[str]] = {
    "01_tracerag_architecture.pdf": [
        (
            "TraceRAG System Architecture Overview (Page 1)\n\n"
            "TraceRAG is a modular Retrieval-Augmented Generation backend built on FastAPI, "
            "LangChain Expression Language (LCEL), and persistent ChromaDB storage located at ./chroma_db. "
            "Incoming PDF documents undergo SHA-256 content hashing before chunking so duplicate uploads "
            "are skipped automatically without re-embedding. Each workspace maps to an isolated ChromaDB "
            "collection prefixed with ws_ to prevent cross-tenant data leakage.\n\n"
            "Recursive semantic chunking uses RecursiveCharacterTextSplitter configured via .env "
            "variables CHUNK_SIZE (default 1000 characters) and CHUNK_OVERLAP (default 200 characters), "
            "preserving exact character offsets char_start and char_end along with 1-indexed page_number "
            "and chunk_index metadata for deterministic provenance verification."
        ),
        (
            "Hybrid Retrieval, Reranking, and Provenance Citations (Page 2)\n\n"
            "Basic dense-only vector search frequently misses exact acronyms, error codes, and CVE IDs. "
            "To solve this, TraceRAG combines ChromaDB dense similarity search with sparse BM25Okapi "
            "keyword retrieval inside LangChain EnsembleRetriever using configurable weights "
            "HYBRID_DENSE_WEIGHT=0.6 and HYBRID_SPARSE_WEIGHT=0.4 over a candidate pool of RETRIEVER_K=10.\n\n"
            "The top-K hybrid candidates are passed to a lightweight cross-encoder reranker (FlashRank "
            "model ms-marco-MiniLM-L-12-v2) which re-scores relevance and selects the top RERANK_TOP_N=4 "
            "passages. The LCEL generation chain numbers each passage [1] through [4] and instructs "
            "the LLM to emit inline bracketed citations mapped to exact quotes in the JSON response.\n\n"
            "Operational status codes: TR-101 indicates SHA-256 duplicate skipped; TR-204 indicates "
            "no authorized context chunks were retrieved; TR-429 indicates sliding-window rate limit exceeded."
        ),
        (
            "Multi-Provider LLM Factory and SSE Chat Streaming (Page 3)\n\n"
            "Model selection is abstracted behind LLMFactory in app/core/llm.py, allowing instant "
            "switching across Google Gemini (gemini-2.5-flash), OpenAI (gpt-4o-mini), and local Ollama "
            "(llama3.2) purely through LLM_PROVIDER and EMBEDDING_PROVIDER environment settings.\n\n"
            "Real-time conversational search is served by POST /api/v1/chat/stream using Server-Sent "
            "Events (SSE). When a session_id contains prior turns in SessionMemoryService (bounded by "
            "MAX_CHAT_HISTORY_TURNS=10), an LCEL condense chain reformulates follow-up questions into "
            "standalone queries before retrieval. The stream emits metadata, token chunks, a final "
            "citations event with exact page numbers and quotes, and a done event."
        ),
    ],
    "02_zero_trust_api_security.pdf": [
        (
            "Zero-Trust JWT Authentication and Document RBAC (Page 1)\n\n"
            "All document management and RAG query endpoints enforce HS256 JSON Web Token (JWT) "
            "bearer authentication (JWT_ALGORITHM=HS256, default expiration 60 minutes). Each token "
            "carries three security claims: sub (user_id), role (viewer, editor, or admin), and "
            "clearance (public, internal, confidential, or restricted).\n\n"
            "Every indexed PDF chunk stores owner_id and access_level metadata inside ChromaDB. "
            "During retrieval and document listing, non-admin callers are restricted via ChromaDB "
            "$or metadata filters so they can only access chunks where owner_id matches their user_id "
            "or access_level is at or below their clearance rank. Only the document owner or an admin "
            "may execute DELETE /api/v1/documents/{document_id}; unauthorized attempts return HTTP 403."
        ),
        (
            "Compliance Mapping and Vulnerability Remediation (Page 2)\n\n"
            "TraceRAG security controls map directly to NIST SP 800-53 Rev 5 baselines: AC-3 "
            "(Access Enforcement via metadata RBAC filters), AU-2 (Event Logging to logs/audit.jsonl), "
            "and SC-28 (Protection of Information at Rest via PII redaction before persistence).\n\n"
            "Historical vulnerability audit notes: Legacy FAISS pickle deserialization introduced "
            "CWE-502 (Deserialization of Untrusted Data) when allow_dangerous_deserialization=True was "
            "enabled; migrating to persistent ChromaDB eliminated pickle RCE exposure. CVE-2025-8812 "
            "documented wildcard CORS with allow_credentials=True, remediated by explicit ALLOWED_ORIGINS. "
            "CWE-798 (Hardcoded Credentials) is prevented by Pydantic SecretStr validation."
        ),
        (
            "Audit Telemetry Schema and Rate Limiting (Page 3)\n\n"
            "Every security-relevant operation writes an append-only JSON Line record to logs/audit.jsonl "
            "including timestamp, event_type, status, user_id, role, workspace, client_ip, and details. "
            "Tracked event types include upload_enqueued, pii_redacted, indirect_injection_detected, "
            "prompt_injection_blocked, query, stream_query, delete_document, auth_failed, access_denied, "
            "and rate_limit_exceeded.\n\n"
            "API endpoints are protected by an async sliding-window RateLimiter defaulting to "
            "RATE_LIMIT_REQUESTS=60 within RATE_LIMIT_WINDOW_SECONDS=60. Exceeding the threshold "
            "returns HTTP 429 Too Many Requests with a Retry-After header."
        ),
    ],
    "03_llm_guardrails_and_pii.pdf": [
        (
            "Indirect Prompt Injection Defense Layer (Page 1)\n\n"
            "Attackers embed hidden instructions inside PDF resumes, invoices, or whitepapers to "
            "hijack downstream LLM behavior—a threat known as indirect prompt injection (OWASP LLM01). "
            "TraceRAG's SecurityGuard inspects both incoming user queries and extracted PDF chunks "
            "before indexing or generation.\n\n"
            "Detection rules cover instruction overrides (ignore previous instructions), system prompt "
            "extraction attempts, hidden role delimiters (<system>, [SYSTEM], ### INSTRUCTION), "
            "jailbreak persona switches, and invisible Unicode smuggling characters in the zero-width "
            "block (U+200B-U+200F) and Unicode Tag block (U+E0000-U+E007F). Malicious user queries "
            "raise PromptInjectionError (HTTP 400). Extracted chunks follow INJECTION_GUARD_MODE: "
            "sanitize replaces offending lines with [FLAGGED_INJECTION_REMOVED], flag tags metadata, "
            "and block drops the chunk completely."
        ),
        (
            "Automated PII Detection and Redaction Pipeline (Page 2)\n\n"
            "When redact_pii=True is passed on upload (or REDACT_PII_DEFAULT=true is set in .env), "
            "SecurityGuard masks sensitive Personally Identifiable Information and secrets prior to "
            "vector embedding so raw PII never enters ChromaDB.\n\n"
            "Supported redaction placeholders: email addresses become [REDACTED_EMAIL]; phone numbers "
            "become [REDACTED_PHONE]; API keys and Bearer JWTs (sk-, AIza, ghp_, AKIA, eyJ...) become "
            "[REDACTED_API_KEY]; US SSNs become [REDACTED_SSN]; Indian PAN numbers become [REDACTED_PAN]; "
            "Indian Aadhaar 12-digit identifiers become [REDACTED_AADHAAR]; and payment card numbers "
            "validated with the Luhn checksum algorithm become [REDACTED_CREDIT_CARD]."
        ),
        (
            "Strict Upload Validation and Magic-Byte Inspection (Page 3)\n\n"
            "Relying on file extensions alone allows attackers to upload disguised executables or HTML "
            "payloads. DocumentProcessor.validate_pdf_bytes performs magic-byte MIME signature checks "
            "before staging files. Uploads starting with Windows PE (MZ), ELF binaries (\\x7fELF), "
            "ZIP/Office archives (PK\\x03\\x04), PNG/JPEG/GIF images, or HTML/PHP scripts are rejected "
            "immediately with HTTP 400.\n\n"
            "Valid uploads must begin with a %PDF-1. or %PDF-2. header within the leading bytes, "
            "contain a %%EOF structural trailer in the trailing 2048 bytes, and stay within "
            "MAX_UPLOAD_SIZE_MB (default 50 MB)."
        ),
    ],
}


def build_sample_docs(output_dir: Path) -> list[Path]:
    """Generate all sample technical and security PDFs in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for filename, pages in SAMPLE_DOCS.items():
        target = output_dir / filename
        doc = pymupdf.open()
        for page_text in pages:
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 760), page_text, fontsize=11)
        doc.save(str(target))
        doc.close()
        created.append(target)
    return created


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sample_docs"
    paths = build_sample_docs(out)
    print(f"Generated {len(paths)} sample PDFs in {out}")
