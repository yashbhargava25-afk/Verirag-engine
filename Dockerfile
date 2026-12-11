# ==============================================================================
# Stage 1: Builder — install dependencies into an isolated virtual environment
# ==============================================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# ==============================================================================
# Stage 2: Runtime — minimal non-root image
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    CHROMA_PERSIST_DIRECTORY="/app/chroma_db" \
    AUDIT_LOG_PATH="/app/logs/audit.jsonl" \
    UPLOAD_DIR="/app/data/uploads"

WORKDIR /app

RUN groupadd --system tracerag && useradd --system --gid tracerag --create-home tracerag

COPY --from=builder /opt/venv /opt/venv
COPY app ./app
COPY frontend ./frontend
COPY eval ./eval
COPY scripts ./scripts

RUN mkdir -p /app/chroma_db /app/logs /app/data/uploads \
    && chown -R tracerag:tracerag /app

USER tracerag

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
