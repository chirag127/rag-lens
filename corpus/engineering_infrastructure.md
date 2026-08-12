# Docker and Containerization

Docker is a platform for packaging applications and their dependencies into portable containers. A container is a lightweight, isolated process that shares the host OS kernel but has its own filesystem, network namespace, and resource limits.

## Core Concepts

**Image**: a read-only template built from a Dockerfile. Images are layered — each instruction creates a new layer. Layers are cached and reused across builds, making incremental builds fast.

**Container**: a running instance of an image. Containers are ephemeral by default; state is lost when a container stops unless written to a volume or bind mount.

**Dockerfile**: a script of instructions for building an image. Key instructions:
- `FROM`: base image
- `RUN`: execute a shell command during build
- `COPY`: add files from build context to image
- `ENV`: set environment variables
- `EXPOSE`: document a port (does not publish it)
- `CMD` / `ENTRYPOINT`: default command when container starts

**Multi-stage builds** use multiple `FROM` instructions to separate build and runtime environments. A heavy build image (with compilers, dev dependencies) produces an artifact; a minimal runtime image copies only that artifact. This shrinks production images dramatically.

## Docker Compose

Docker Compose defines multi-container applications in a YAML file (`docker-compose.yml`). Services, networks, and volumes are declared declaratively. `docker compose up` builds and starts all services; `docker compose down` stops and removes containers.

Example `docker-compose.yml`:
```yaml
services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
    environment:
      - LOG_LEVEL=info
```

## FastAPI and Python Web Services

FastAPI is a modern Python web framework for building APIs. It uses Python type hints to generate automatic OpenAPI documentation and request validation. Key features:

- **Pydantic models**: define request/response schemas with automatic validation
- **Async support**: built on Starlette and uvicorn, supports async/await handlers
- **Dependency injection**: clean pattern for sharing DB connections, auth, settings
- **Auto docs**: `/docs` (Swagger UI) and `/redoc` served automatically

A FastAPI service is run with uvicorn:
```bash
uvicorn myapp.main:app --host 0.0.0.0 --port 8000
```

For production, `gunicorn` with uvicorn workers adds process management and graceful restarts.

## OpenTelemetry

OpenTelemetry (OTel) is a vendor-neutral observability framework providing APIs, SDKs, and tools for distributed tracing, metrics, and logs. The Python SDK (`opentelemetry-sdk`) instruments code with spans:

```python
from opentelemetry import trace
tracer = trace.get_tracer(__name__)

with tracer.start_as_current_span("search") as span:
    span.set_attribute("query", query)
    results = perform_search(query)
    span.set_attribute("result_count", len(results))
```

Spans are exported to a collector via OTLP (OpenTelemetry Protocol) over gRPC or HTTP. For development, the console exporter prints spans to stdout. Traces flow from the root span (incoming HTTP request) through child spans (embed, search, rerank) giving end-to-end visibility into where latency lives.

A complete trace for a RAG query shows:
- Root span: HTTP POST /search (total latency)
  - Child: embed (query embedding time)
  - Child: vector_search (ANN search time)
  - Child: fts_search (BM25 search time)
  - Child: rrf_fusion (merging time)
  - Child: rerank (cross-encoder time)

This decomposition makes it easy to identify whether latency is dominated by embedding, ANN search, or reranking, and to set SLO targets for each component.
