"""OpenTelemetry-aligned Append-Only JSONL execution tracing and post-mortem attribution.

Separates execution spans into explicit layers (`model`, `harness`, `tool`, `multi_agent`, `session`)
with `ContextVar`-propagated parent-child span linkage so concurrent tool calls and nested subagents
form one unified trace tree for post-mortem root-cause analysis (model reasoning vs Harness vs env).
"""

from __future__ import annotations

import argparse
import contextvars
import json
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SpanKind = Literal[
    "session",
    "turn",
    "llm_call",
    "context_compaction",
    "context_prefetch",
    "tool_output_guard",
    "retry_attempt",
    "hook_decision",
    "tool_exec",
    "subagent",
    "budget",
    "recovery",
    "extension",
]

SpanLayer = Literal["session", "model", "harness", "tool", "multi_agent"]
SpanStatus = Literal["ok", "error", "blocked", "budget_exceeded", "cancelled"]
BlameCategory = Literal["none", "model", "harness", "tool_or_env", "multi_agent", "mixed"]

_CURRENT_SPAN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "stratum_current_span_id",
    default=None,
)


def _new_trace_id() -> str:
    return uuid.uuid4().hex


def _new_span_id() -> str:
    return uuid.uuid4().hex[:16]


def _now_epoch_ms() -> int:
    return int(time.time() * 1000)


def _sanitize_value(value: Any, *, max_str: int = 400, depth: int = 0) -> Any:
    """Keep trace attributes JSON-serializable and bounded in size."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= max_str else f"{value[:max_str]}... [+{len(value) - max_str} chars]"
    if isinstance(value, Path):
        return str(value)
    if depth >= 3:
        return _sanitize_value(str(value), max_str=max_str, depth=depth + 1)
    if isinstance(value, dict):
        return {
            str(k): _sanitize_value(v, max_str=max_str, depth=depth + 1)
            for k, v in list(value.items())[:24]
        }
    if isinstance(value, (list, tuple, set)):
        return [_sanitize_value(v, max_str=max_str, depth=depth + 1) for v in list(value)[:24]]
    return _sanitize_value(str(value), max_str=max_str, depth=depth + 1)


@dataclass(frozen=True, slots=True)
class TraceSpan:
    """Single immutable execution span persisted as one JSONL line."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    kind: SpanKind
    layer: SpanLayer
    name: str
    start_ms: int
    duration_ms: float
    status: SpanStatus = "ok"
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "kind": self.kind,
            "layer": self.layer,
            "name": self.name,
            "start_ms": self.start_ms,
            "duration_ms": round(self.duration_ms, 2),
            "status": self.status,
            "attributes": _sanitize_value(self.attributes),
        }
        if self.error is not None:
            payload["error"] = _sanitize_value(self.error, max_str=600)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TraceSpan:
        raw_attrs = data.get("attributes")
        attrs = dict(raw_attrs) if isinstance(raw_attrs, dict) else {}
        return cls(
            trace_id=str(data.get("trace_id", "")),
            span_id=str(data.get("span_id", "")),
            parent_span_id=str(data["parent_span_id"]) if data.get("parent_span_id") is not None else None,
            kind=data["kind"],
            layer=data["layer"],
            name=str(data.get("name", "")),
            start_ms=int(data.get("start_ms", 0)),
            duration_ms=float(data.get("duration_ms", 0.0)),
            status=data.get("status", "ok"),
            error=str(data["error"]) if data.get("error") is not None else None,
            attributes=attrs,
        )


class ActiveSpan:
    """Mutable handle for an in-flight span; emits an immutable TraceSpan upon `.finish()`."""

    def __init__(
        self,
        recorder: TraceRecorder,
        *,
        span_id: str,
        parent_span_id: str | None,
        kind: SpanKind,
        layer: SpanLayer,
        name: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self._recorder = recorder
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.kind: SpanKind = kind
        self.layer: SpanLayer = layer
        self.name = name
        self.start_ms = _now_epoch_ms()
        self._t0 = time.perf_counter()
        self.attributes: dict[str, Any] = dict(attributes or {})
        self.status: SpanStatus = "ok"
        self.error: str | None = None
        self._finished = False

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def update_attributes(self, attrs: dict[str, Any]) -> None:
        self.attributes.update(attrs)

    def mark_error(self, message: str, *, status: SpanStatus = "error") -> None:
        self.status = status
        self.error = message

    def finish(
        self,
        *,
        status: SpanStatus | None = None,
        error: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpan | None:
        if self._finished:
            return None
        self._finished = True
        if attributes:
            self.attributes.update(attributes)
        if status is not None:
            self.status = status
        if error is not None:
            self.error = error
        elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        span = TraceSpan(
            trace_id=self._recorder.trace_id,
            span_id=self.span_id,
            parent_span_id=self.parent_span_id,
            kind=self.kind,
            layer=self.layer,
            name=self.name,
            start_ms=self.start_ms,
            duration_ms=elapsed_ms,
            status=self.status,
            error=self.error,
            attributes=dict(self.attributes),
        )
        self._recorder.append(span)
        return span


class TraceRecorder:
    """Append-only span collector with optional line-flushed JSONL persistence and ContextVar scoping."""

    def __init__(
        self,
        *,
        path: Path | None = None,
        trace_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id or _new_trace_id()
        self.path = path
        self._spans: list[TraceSpan] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def spans(self) -> tuple[TraceSpan, ...]:
        return tuple(self._spans)

    @property
    def current_span_id(self) -> str | None:
        return _CURRENT_SPAN_ID.get()

    def append(self, span: TraceSpan) -> TraceSpan:
        self._spans.append(span)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(span.to_dict(), ensure_ascii=False) + "\n")
        return span

    def start_span(
        self,
        kind: SpanKind,
        layer: SpanLayer,
        name: str,
        *,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> ActiveSpan:
        resolved_parent = parent_span_id if parent_span_id is not None else _CURRENT_SPAN_ID.get()
        return ActiveSpan(
            self,
            span_id=_new_span_id(),
            parent_span_id=resolved_parent,
            kind=kind,
            layer=layer,
            name=name,
            attributes=attributes,
        )

    @contextmanager
    def span(
        self,
        kind: SpanKind,
        layer: SpanLayer,
        name: str,
        *,
        parent_span_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[ActiveSpan]:
        """Context manager that sets this span as the active ContextVar parent and finishes on exit."""
        active = self.start_span(
            kind,
            layer,
            name,
            parent_span_id=parent_span_id,
            attributes=attributes,
        )
        token = _CURRENT_SPAN_ID.set(active.span_id)
        try:
            yield active
        except BaseException as exc:
            active.mark_error(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            _CURRENT_SPAN_ID.reset(token)
            active.finish()

    def record_event(
        self,
        kind: SpanKind,
        layer: SpanLayer,
        name: str,
        *,
        status: SpanStatus = "ok",
        duration_ms: float = 0.0,
        parent_span_id: str | None = None,
        error: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> TraceSpan:
        resolved_parent = parent_span_id if parent_span_id is not None else _CURRENT_SPAN_ID.get()
        span = TraceSpan(
            trace_id=self.trace_id,
            span_id=_new_span_id(),
            parent_span_id=resolved_parent,
            kind=kind,
            layer=layer,
            name=name,
            start_ms=_now_epoch_ms(),
            duration_ms=duration_ms,
            status=status,
            error=error,
            attributes=dict(attributes or {}),
        )
        return self.append(span)

    def summary(self) -> TraceSummary:
        return analyze_trace(self._spans)

    @staticmethod
    def load_jsonl(path: Path) -> list[TraceSpan]:
        spans: list[TraceSpan] = []
        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                spans.append(TraceSpan.from_dict(json.loads(line)))
        return spans


@dataclass(frozen=True, slots=True)
class TraceSummary:
    """Post-mortem attribution metrics separating Model vs Harness vs Tool/Env behavior."""

    trace_id: str
    span_count: int
    total_duration_ms: float
    model_time_ms: float
    tool_time_ms: float
    harness_time_ms: float
    subagent_time_ms: float
    llm_calls: int
    llm_errors: int
    avg_ttft_ms: float | None
    retry_attempts: int
    fallback_switches: int
    hook_blocks: int
    hook_mutations: int
    tool_calls: int
    tool_errors: int
    subagent_runs: int
    subagent_fallbacks: int
    budget_stops: tuple[str, ...]
    suspected_blame: BlameCategory
    blame_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_count": self.span_count,
            "total_duration_ms": round(self.total_duration_ms, 2),
            "model_time_ms": round(self.model_time_ms, 2),
            "tool_time_ms": round(self.tool_time_ms, 2),
            "harness_time_ms": round(self.harness_time_ms, 2),
            "subagent_time_ms": round(self.subagent_time_ms, 2),
            "llm_calls": self.llm_calls,
            "llm_errors": self.llm_errors,
            "avg_ttft_ms": round(self.avg_ttft_ms, 2) if self.avg_ttft_ms is not None else None,
            "retry_attempts": self.retry_attempts,
            "fallback_switches": self.fallback_switches,
            "hook_blocks": self.hook_blocks,
            "hook_mutations": self.hook_mutations,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "subagent_runs": self.subagent_runs,
            "subagent_fallbacks": self.subagent_fallbacks,
            "budget_stops": list(self.budget_stops),
            "suspected_blame": self.suspected_blame,
            "blame_reasons": list(self.blame_reasons),
        }


def analyze_trace(spans: Sequence[TraceSpan]) -> TraceSummary:
    """Compute latency breakdown and heuristic root-cause blame from recorded trace spans."""
    if not spans:
        return TraceSummary(
            trace_id="",
            span_count=0,
            total_duration_ms=0.0,
            model_time_ms=0.0,
            tool_time_ms=0.0,
            harness_time_ms=0.0,
            subagent_time_ms=0.0,
            llm_calls=0,
            llm_errors=0,
            avg_ttft_ms=None,
            retry_attempts=0,
            fallback_switches=0,
            hook_blocks=0,
            hook_mutations=0,
            tool_calls=0,
            tool_errors=0,
            subagent_runs=0,
            subagent_fallbacks=0,
            budget_stops=(),
            suspected_blame="none",
            blame_reasons=(),
        )

    trace_id = spans[0].trace_id
    session_spans = [s for s in spans if s.kind == "session" and s.parent_span_id is None]
    if session_spans:
        total_duration_ms = sum(s.duration_ms for s in session_spans)
    else:
        min_start = min(s.start_ms for s in spans)
        max_end = max(s.start_ms + s.duration_ms for s in spans)
        total_duration_ms = max(0.0, max_end - min_start)

    llm_spans = [s for s in spans if s.kind == "llm_call"]
    retry_spans = [s for s in spans if s.kind == "retry_attempt"]
    hook_spans = [s for s in spans if s.kind == "hook_decision"]
    tool_spans = [s for s in spans if s.kind == "tool_exec"]
    sub_spans = [s for s in spans if s.kind == "subagent"]
    budget_spans = [s for s in spans if s.kind == "budget"]

    model_time_ms = sum(s.duration_ms for s in llm_spans)
    # Exclude delegation wrapper durations from raw tool_time_ms so subagent time isn't double-counted
    tool_time_ms = sum(
        s.duration_ms
        for s in tool_spans
        if s.name not in ("delegate_task", "delegate_parallel")
    )
    harness_time_ms = sum(s.duration_ms for s in hook_spans)
    subagent_time_ms = sum(s.duration_ms for s in sub_spans)

    ttfts = [
        float(s.attributes["ttft_ms"])
        for s in llm_spans
        if isinstance(s.attributes.get("ttft_ms"), (int, float))
    ]
    avg_ttft_ms = (sum(ttfts) / len(ttfts)) if ttfts else None

    llm_errors = sum(1 for s in llm_spans if s.status == "error")
    fallback_switches = sum(1 for s in retry_spans if s.attributes.get("switched_fallback") is True)
    blocked_hooks = [
        span for span in hook_spans
        if span.status == "blocked" or span.attributes.get("decision") in ("deny", "require_approval")
    ]
    hook_blocks = len(blocked_hooks)
    hook_mutations = sum(1 for s in hook_spans if s.attributes.get("outcome") == "mutated")
    tool_errors = sum(
        1
        for s in tool_spans
        if s.status == "error" and not s.attributes.get("blocked")
    )
    subagent_fallbacks = sum(1 for s in sub_spans if s.attributes.get("partial_fallback_used") is True)
    budget_stops = tuple(str(s.attributes.get("reason") or s.name) for s in budget_spans)

    # Heuristic blame attribution separating Model vs Harness vs Tool/Env vs Multi-Agent
    signals: set[BlameCategory] = set()
    reasons: list[str] = []

    if llm_errors > 0:
        err_sample = next((s.error for s in llm_spans if s.status == "error" and s.error), "LLM call failed")
        if any(
            k in err_sample.lower()
            for k in ("timeout", "429", "502", "503", "504", "connection", "readerror", "remoteprotocolerror")
        ):
            signals.add("tool_or_env")
            reasons.append(f"Upstream LLM transport/API failure ({llm_errors}x): {err_sample[:120]}")
        else:
            signals.add("model")
            reasons.append(f"LLM returned error stop_reason ({llm_errors}x): {err_sample[:120]}")

    for failure in hook_spans:
        if failure.status == "error":
            signals.add("harness")
            reasons.append(f"Hook '{failure.name}' failed during {failure.attributes.get('phase', 'unknown')}")

    if hook_blocks > 0:
        blocked_names = sorted({span.name for span in blocked_hooks})
        signals.add("harness")
        reasons.append(f"Harness hook blocked {hook_blocks} tool call(s) ({', '.join(blocked_names)})")

    sub_ids = {s.span_id for s in sub_spans}
    by_id = {s.span_id: s for s in spans}

    def _inside_subagent(span: TraceSpan) -> bool:
        cur = span.parent_span_id
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            if cur in sub_ids:
                return True
            seen.add(cur)
            parent = by_id.get(cur)
            cur = parent.parent_span_id if parent is not None else None
        return False

    parent_budget_stops = tuple(
        str(s.attributes.get("reason") or s.name) for s in budget_spans if not _inside_subagent(s)
    )
    parent_model_time_ms = sum(s.duration_ms for s in llm_spans if not _inside_subagent(s))

    if "stuck_loop" in budget_stops:
        signals.add("model")
        reasons.append("Model repeated identical failing tool call until stuck_loop circuit breaker fired")
    elif parent_budget_stops:
        ratio = min(1.0, parent_model_time_ms / max(total_duration_ms, 1.0)) if total_duration_ms > 0 else 0.0
        if ratio >= 0.65:
            signals.add("model")
            reasons.append(
                f"Parent budget stopped ({', '.join(parent_budget_stops)}); parent model inference consumed "
                f"{ratio * 100:.0f}% of wall time"
            )
        else:
            signals.add("harness")
            reasons.append(f"Harness budget guard stopped run ({', '.join(parent_budget_stops)})")

    if subagent_fallbacks > 0 or any(s.status in ("error", "budget_exceeded") for s in sub_spans):
        signals.add("multi_agent")
        reasons.append(
            f"Subagent degradation: {subagent_fallbacks} partial fallback(s) across {len(sub_spans)} subagent run(s)"
        )

    if tool_errors >= 3:
        signals.add("tool_or_env")
        reasons.append(f"Repeated non-blocked tool failures ({tool_errors}/{len(tool_spans)} tool calls)")

    if not signals:
        suspected_blame: BlameCategory = "none"
    elif len(signals) == 1:
        suspected_blame = next(iter(signals))
    else:
        suspected_blame = "mixed"

    return TraceSummary(
        trace_id=trace_id,
        span_count=len(spans),
        total_duration_ms=total_duration_ms,
        model_time_ms=model_time_ms,
        tool_time_ms=tool_time_ms,
        harness_time_ms=harness_time_ms,
        subagent_time_ms=subagent_time_ms,
        llm_calls=len(llm_spans),
        llm_errors=llm_errors,
        avg_ttft_ms=avg_ttft_ms,
        retry_attempts=len(retry_spans),
        fallback_switches=fallback_switches,
        hook_blocks=hook_blocks,
        hook_mutations=hook_mutations,
        tool_calls=len(tool_spans),
        tool_errors=tool_errors,
        subagent_runs=len(sub_spans),
        subagent_fallbacks=subagent_fallbacks,
        budget_stops=budget_stops,
        suspected_blame=suspected_blame,
        blame_reasons=tuple(reasons),
    )


def format_trace_timeline(spans: Sequence[TraceSpan], *, max_lines: int = 120) -> str:
    """Render an indented parent->child execution tree with explicit [layer] attribution tags."""
    summary = analyze_trace(spans)
    lines: list[str] = [
        f"Trace {summary.trace_id} | spans={summary.span_count} | total={summary.total_duration_ms:.0f}ms",
        (
            f"Time split: model={summary.model_time_ms:.0f}ms | tool={summary.tool_time_ms:.0f}ms | "
            f"harness={summary.harness_time_ms:.0f}ms | subagent={summary.subagent_time_ms:.0f}ms"
        ),
        (
            f"Counts: llm={summary.llm_calls} (err={summary.llm_errors}, retry={summary.retry_attempts}, "
            f"fallback={summary.fallback_switches}) | hooks(block={summary.hook_blocks}, "
            f"mutate={summary.hook_mutations}) | tools={summary.tool_calls} (err={summary.tool_errors}) | "
            f"subagents={summary.subagent_runs} (fallback={summary.subagent_fallbacks})"
        ),
        f"Suspected blame: {summary.suspected_blame}"
        + (f" — {'; '.join(summary.blame_reasons)}" if summary.blame_reasons else ""),
        "",
    ]

    by_parent: dict[str | None, list[TraceSpan]] = {}
    known_ids = {s.span_id for s in spans}
    for sp in spans:
        parent_key = sp.parent_span_id if sp.parent_span_id in known_ids else None
        by_parent.setdefault(parent_key, []).append(sp)

    for children in by_parent.values():
        children.sort(key=lambda s: s.start_ms)

    emitted = 0

    def _walk(parent_id: str | None, depth: int) -> None:
        nonlocal emitted
        for sp in by_parent.get(parent_id, ()):
            if emitted >= max_lines:
                return
            indent = "  " * depth
            extras: list[str] = []
            if sp.kind == "llm_call":
                if "model" in sp.attributes:
                    extras.append(f"model={sp.attributes['model']}")
                if "ttft_ms" in sp.attributes and sp.attributes["ttft_ms"] is not None:
                    extras.append(f"ttft={sp.attributes['ttft_ms']}ms")
                if "cache_hit_rate" in sp.attributes:
                    extras.append(f"hit={float(sp.attributes['cache_hit_rate']) * 100:.1f}%")
                if "stop_reason" in sp.attributes:
                    extras.append(f"stop={sp.attributes['stop_reason']}")
            elif sp.kind == "hook_decision":
                if "outcome" in sp.attributes:
                    extras.append(f"outcome={sp.attributes['outcome']}")
                if "decision" in sp.attributes:
                    extras.append(f"decision={sp.attributes['decision']}")
            elif sp.kind == "tool_exec":
                if sp.attributes.get("blocked"):
                    extras.append(f"blocked={sp.attributes.get('decision', 'deny')}")
                if "exit_code" in sp.attributes:
                    extras.append(f"rc={sp.attributes['exit_code']}")
            elif sp.kind == "subagent":
                if "status" in sp.attributes:
                    extras.append(f"status={sp.attributes['status']}")
                if "turns" in sp.attributes:
                    extras.append(f"turns={sp.attributes['turns']}")
                if sp.attributes.get("partial_fallback_used"):
                    extras.append("partial_fallback=True")
            elif sp.kind == "retry_attempt":
                extras.append(f"attempt={sp.attributes.get('attempt')}")
                if sp.attributes.get("switched_fallback"):
                    extras.append(f"->fallback={sp.attributes.get('next_model')}")
            if sp.error:
                extras.append(f"err={sp.error[:80]}")

            extra_str = f" ({', '.join(extras)})" if extras else ""
            lines.append(
                f"{indent}- [{sp.layer}] {sp.kind}:{sp.name} [{sp.status}] {sp.duration_ms:.1f}ms{extra_str}"
            )
            emitted += 1
            _walk(sp.span_id, depth + 1)

    _walk(None, 0)
    if emitted >= max_lines and len(spans) > max_lines:
        lines.append(f"... ({len(spans) - max_lines} more spans truncated)")
    return "\n".join(lines)


def _cli_main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a Stratum trace.jsonl file for root-cause attribution.")
    parser.add_argument("trace_file", type=Path, help="Path to a .trace.jsonl file")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit TraceSummary JSON instead of timeline")
    parser.add_argument("--max-lines", type=int, default=120, help="Max span lines to display in timeline mode")
    args = parser.parse_args()

    spans = TraceRecorder.load_jsonl(args.trace_file)
    if args.as_json:
        print(json.dumps(analyze_trace(spans).to_dict(), indent=2, ensure_ascii=False))
    else:
        print(format_trace_timeline(spans, max_lines=args.max_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
