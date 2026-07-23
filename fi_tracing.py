"""Opt-in Future AGI tracing for Last Mile live runs.

Exports Anthropic (Opus dialectic loop) and OpenAI (GPT judge) calls as
traces to the self-hosted Future AGI stack (project "dialectic-last-mile").

Off by default. Enable by setting in `Last Mile/.env`:
    FI_TRACING=on
    FI_API_KEY / FI_SECRET_KEY / FI_BASE_URL  (same values as 30-Future AGI/.env)

DEMO_MODE is never affected: setup_tracing() is only invoked from the live
path (`agent_loop._live_chat`), and even there it is a silent no-op unless
FI_TRACING is enabled and all FI_* keys are present.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from typing import Any, Iterator, Optional

PROJECT_NAME = "dialectic-last-mile"

_provider: Optional[Any] = None
_attempted: bool = False


def tracing_enabled() -> bool:
    """Report whether the user has switched tracing on via FI_TRACING.

    Returns:
        True when FI_TRACING is set to a truthy value (1/true/on/yes).
    """
    return os.environ.get("FI_TRACING", "").strip().lower() in {"1", "true", "on", "yes"}


def setup_tracing(project_name: str = PROJECT_NAME) -> bool:
    """Register Future AGI auto-instrumentation for Anthropic and OpenAI.

    Idempotent: safe to call on every live turn; instrumentation is applied
    once per process. Never raises — a broken tracing setup must not take
    down the studio, so failures degrade to a stderr warning.

    Args:
        project_name: Future AGI project the traces land in.

    Returns:
        True if tracing is active after the call, False otherwise.
    """
    global _provider, _attempted
    if _provider is not None:
        return True
    if _attempted or not tracing_enabled():
        return False
    _attempted = True

    missing = [k for k in ("FI_API_KEY", "FI_SECRET_KEY", "FI_BASE_URL")
               if not os.environ.get(k)]
    if missing:
        print(f"[fi_tracing] FI_TRACING is on but {', '.join(missing)} not set "
              "— tracing disabled for this run.", file=sys.stderr)
        return False

    try:
        from fi_instrumentation import register
        from fi_instrumentation.fi_types import ProjectType
        from traceai_anthropic import AnthropicInstrumentor
        from traceai_openai import OpenAIInstrumentor

        provider = register(project_name=project_name,
                            project_type=ProjectType.OBSERVE)
        AnthropicInstrumentor().instrument(tracer_provider=provider)
        OpenAIInstrumentor().instrument(tracer_provider=provider)
        _provider = provider
        return True
    except Exception as exc:  # tracing must never break a live run
        print(f"[fi_tracing] setup failed ({exc}) — continuing untraced.",
              file=sys.stderr)
        return False


def get_tracer(name: str = "last-mile") -> Optional[Any]:
    """Return a tracer for manual spans, or None when tracing is inactive.

    Args:
        name: Instrumentation scope name for the tracer.
    """
    return _provider.get_tracer(name) if _provider is not None else None


@contextmanager
def phase_span(name: str, kind: str = "CHAIN",
               **attributes: Any) -> Iterator[Optional[Any]]:
    """Open a named span for one dialectic phase (no-op when tracing is off).

    Nested calls build the trace tree: a `dialectic.turn` span opened here
    becomes the parent of the auto-instrumented Anthropic/OpenAI spans made
    inside the `with` block.

    Attributes are set twice: raw (for the span-detail attribute view) and
    bundled into the FI `metadata` JSON convention — the backend only indexes
    convention names (`metadata`, `input.value`, …), not arbitrary keys.

    Args:
        name: Span name, e.g. "dialectic.turn" or "tool.web_search".
        kind: FI span kind — CHAIN, TOOL, LLM, AGENT, EVALUATOR, …
        **attributes: Primitive-valued span attributes (str/int/float/bool).

    Yields:
        The live span, or None when tracing is inactive.
    """
    tracer = get_tracer()
    if tracer is None:
        yield None
        return
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("gen_ai.span.kind", kind)
        if attributes:
            span.set_attribute("metadata", json.dumps(attributes, default=str))
        for key, value in attributes.items():
            span.set_attribute(key, value)
        yield span


def add_event(name: str, **attributes: Any) -> None:
    """Attach a point-in-time event to the current span (no-op when off).

    Args:
        name: Event name, e.g. "emit.emit_dialectic".
        **attributes: Primitive-valued event attributes.
    """
    if _provider is None:
        return
    from opentelemetry import trace
    span = trace.get_current_span()
    if span.is_recording():
        span.add_event(name, attributes)


def flush_tracing(timeout_millis: int = 10_000) -> None:
    """Force-export any buffered spans (call at the end of batch jobs).

    Args:
        timeout_millis: Maximum time to wait for the export to finish.
    """
    if _provider is not None:
        _provider.force_flush(timeout_millis)
