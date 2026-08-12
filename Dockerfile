FROM python:3.11-slim AS builder

WORKDIR /build
COPY pyproject.toml .
COPY src/ src/

RUN pip install --no-cache-dir hatchling && \
    pip install --no-cache-dir --target /deps ".[dev]" && \
    pip install --no-cache-dir --target /deps .

FROM python:3.11-slim

ENV PYTHONPATH=/app/src:/deps \
    RAG_INDEX_DIR=/data/index \
    LOG_LEVEL=info

WORKDIR /app
COPY --from=builder /deps /deps
COPY src/ src/
COPY corpus/ corpus/

RUN mkdir -p /data/index

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "rag_lens.api:app", "--host", "0.0.0.0", "--port", "8000"]
