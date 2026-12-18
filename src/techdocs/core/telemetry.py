"""OpenTelemetry helpers: spans are no-ops until ``setup_tracing`` installs an exporter."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

from techdocs.core.config import Settings

_tracer = trace.get_tracer("techdocs")
_installed = False


def _attr(value: Any) -> str | bool | int | float:
    return value if isinstance(value, str | bool | int | float) else str(value)


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[trace.Span]:
    with _tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            if v is not None:
                s.set_attribute(f"techdocs.{k}", _attr(v))
        yield s


def set_attrs(s: trace.Span, **attrs: Any) -> None:
    for k, v in attrs.items():
        if v is not None:
            s.set_attribute(f"techdocs.{k}", _attr(v))


def setup_tracing(settings: Settings) -> bool:
    """Install the OTLP/HTTP exporter once; returns False when disabled or SDK missing."""
    global _installed
    if _installed or not settings.otel_enabled:
        return _installed
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:  # pragma: no cover - sdk is a runtime dependency
        return False
    provider = TracerProvider(
        resource=Resource.create({"service.name": settings.otel_service_name})
    )
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint))
    )
    trace.set_tracer_provider(provider)
    _installed = True
    return True
