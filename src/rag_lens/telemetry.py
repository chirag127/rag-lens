"""OpenTelemetry tracing setup.

Console exporter by default. Set OTEL_EXPORTER_OTLP_ENDPOINT to export via OTLP.
Set OTEL_SERVICE_NAME to override the service name (default: rag-lens).
"""

from __future__ import annotations

import os
from contextlib import contextmanager

_SERVICE = os.environ.get("OTEL_SERVICE_NAME", "rag-lens")
_tracer = None
_setup_done = False


def _setup() -> None:
    global _tracer, _setup_done
    if _setup_done:
        return
    _setup_done = True
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        otlp_endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint, insecure=True)
        else:
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter
            exporter = ConsoleSpanExporter()

        provider = TracerProvider()
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer(_SERVICE)
    except Exception:
        _tracer = None


def get_tracer():
    _setup()
    return _tracer


@contextmanager
def span(name: str, **attrs):
    """Context manager that wraps a code block in an OTel span (no-op if OTel unavailable)."""
    t = get_tracer()
    if t is None:
        yield None
        return
    with t.start_as_current_span(name) as s:
        for k, v in attrs.items():
            try:
                s.set_attribute(k, v)
            except Exception:
                pass
        yield s
