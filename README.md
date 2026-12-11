# TraceRAG — Hardened RAG Document Intelligence Platform

A production-structured Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **LangChain Expression Language (LCEL)**, **Persistent ChromaDB**, **Hybrid BM25 + Cross-Encoder Reranking**, and **Cybersecurity / RBAC Controls**, bundled with a dark-mode web UI and Docker deployment.

## Overview & Problem Solved

Standard RAG prototypes suffer from four failure modes in production:
1. **Missed Exact Identifiers**: Dense embeddings alone struggle with error codes (`TR-429`), CVE/CWE IDs (`CWE-502`), and acronyms. **TraceRAG** fuses ChromaDB dense search with `BM25Okapi` sparse keyword search (`EnsembleRetriever`) and re-scores candidates with **FlashRank** (`ms-marco-MiniLM-L-12-v2`).
2. **Hallucinations Without Provenance**: Responses must be verifiable. Every chunk preserves `doc_id`, `page_number`, `chunk_index`, `char_start`, and `char_end`, forcing inline `[1]`, `[2]` citations mapped to exact quotes in a right-hand Source Inspector Drawer.
3. **Ingestion Bloat & Slow Startup**: Re-embedding identical PDFs wastes compute. **TraceRAG** deduplicates uploads via **SHA-256** content hashing and processes multi-PDF batches asynchronously in background jobs.
4. **Prompt Injection, PII Leakage & Missing Access Control**: Enterprise corpora require zero-trust controls. **TraceRAG** enforces **HS256 JWT + metadata-level RBAC**, **magic-byte MIME validation**, **pre-embedding PII redaction**, **indirect prompt-injection sanitization**, **sliding-window rate limiting**, and **JSONL audit logging** (`logs/audit.jsonl`).

## System Architecture

```mermaid
flowchart TD
    UI["Dark-Mode Web UI (Alpine.js + Tailwind)"] --> API["FastAPI Gateway + RateLimiter + JWT Auth"]
    API -->|"POST /api/v1/documents/upload"| VAL["Magic-Byte MIME & Size Validator"]
    VAL -->|"SHA-256 Dedup"| GUARD_IN["SecurityGuard (PII Redaction & Indirect Injection Scan)"]
    GUARD_IN -->|"CHUNK_SIZE / CHUNK_OVERLAP"| CHROMA["Persistent ChromaDB (./chroma_db, ws_ collections)"]

    API -->|"POST /api/v1/qa & /api/v1/chat/stream"| GUARD_Q["SecurityGuard (Query Injection Defense)"]
    GUARD_Q --> MEM["SessionMemoryService + LCEL Condense Chain"]
    MEM --> HYBRID["Hybrid EnsembleRetriever (ChromaDB RBAC + BM25Okapi)"]
    CHROMA <-->|"owner_id / access_level $or filter"| HYBRID
    HYBRID -->|"Top-K=10"| RERANK["FlashRank Cross-Encoder Reranker (Top-4)"]
    RERANK --> LCEL["LCEL Grounded Citation Chain (LLMFactory: Gemini / OpenAI / Ollama)"]
    LCEL -->|"SSE Tokens + [1][2] Citations"| UI

    API -.-> AUDIT["AuditLogger (logs/audit.jsonl)"]
    GUARD_IN -.-> AUDIT
    GUARD_Q -.-> AUDIT
```

## Retrieval & Generation Benchmark

Evaluated on 18 technical and cybersecurity Q&A pairs in [`eval/golden_dataset.json`](eval/golden_dataset.json) across 3 multi-page PDFs (`--judge local`, `--reranker lexical`, `chunk_size=450`, `chunk_overlap=80`; full breakdown in [`eval/BENCHMARK_RESULTS.md`](eval/BENCHMARK_RESULTS.md)):

| Pipeline | Context Precision | Context Recall | Faithfulness | Answer Relevance | Latency p50 (ms) | Latency p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Vector Search** | 0.519 | 0.569 | 1.000 | 0.499 | 2.41 | 7.61 |
| **Hybrid Search + Reranking** | **0.931** | **0.944** | **1.000** | **0.707** | 8.42 | 9.75 |

- **Context Precision Gain**: `+0.412` (**+79.4%** relative improvement over baseline semantic search)
- **Context Recall Gain**: `+0.375` (**+65.9%** relative improvement)
- **Answer Relevance Gain**: `+0.209` (**+41.9%** relative improvement)

Run the benchmark locally or with a live LLM-as-a-judge configured in `.env`:

```bash
python -m eval.run_benchmark
python -m eval.run_benchmark --judge llm --reranker flashrank
```

## Quickstart

### Option 1: Docker Compose (Recommended)

```bash
cp .env.example .env
# Add GEMINI_API_KEY (or OPENAI_API_KEY, or set LLM_PROVIDER=ollama)
docker compose up --build
```

Open **`http://localhost:8000`** for the TraceRAG Web UI, or **`http://localhost:8000/docs`** for Swagger UI.
To run with a local Ollama container included:

```bash
docker compose --profile ollama up --build
```

### Option 2: Local Python Environment

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## API Reference

| Method & Path | Description | Auth / Role |
| :--- | :--- | :--- |
| `GET /` | Dark-mode TraceRAG Web UI | Public |
| `GET /health`, `GET /ready` | Liveness & ChromaDB readiness probes | Public |
| `POST /api/v1/auth/token` | Issue HS256 JWT (`user_id`, `role`, `clearance`) | Dev / API Key in Prod |
| `POST /api/v1/documents/upload` | Multi-PDF upload (`files`, `workspace`, `access_level`, `redact_pii`) | `editor` / `admin` |
| `GET /api/v1/documents/jobs/{job_id}` | Poll background ingestion job status | Authenticated |
| `GET /api/v1/documents` | List authorized documents (`page_count`, `chunk_count`, security status) | Authenticated (RBAC) |
| `GET /api/v1/documents/stats` | Workspace document & chunk statistics | Authenticated (RBAC) |
| `DELETE /api/v1/documents/{document_id}` | Delete a document & its chunks | Owner or `admin` |
| `POST /api/v1/qa` | Grounded RAG query with inline `[1]` citations & latency metrics | Authenticated (RBAC) |
| `POST /api/v1/chat/stream` | SSE token streaming + session memory + standalone reformulation | Authenticated (RBAC) |
| `GET` / `DELETE /api/v1/chat/sessions/{session_id}` | Inspect or clear chat session history | Authenticated |

## Testing & CI

```bash
ruff check app eval scripts tests
pytest -v
```

GitHub Actions automatically runs `ruff` linting and the full `pytest` unit/integration/security suite on every push and pull request (`.github/workflows/ci.yml`).
