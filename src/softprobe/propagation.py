"""Scoped Softprobe private ContextVar propagation, W3C/sp= codec integration, and OTel coexistence."""

from __future__ import annotations

import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, unquote

from opentelemetry import baggage as otel_baggage
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.baggage.propagation import W3CBaggagePropagator
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.propagators.textmap import (
    CarrierT,
    Getter,
    Setter,
    TextMapPropagator,
    default_getter,
    default_setter,
)
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from softprobe.sp_tracestate import (
    SP_REPLAY_SIG_HEADER,
    SpTraceState,
    decode_sp_trace_state,
    encode_sp_trace_state,
    extract_sp_vendor_entry,
    is_sp_trace_state_empty,
    is_valid_w3c_span_id,
    is_valid_w3c_trace_id,
    merge_sp_trace_state,
    upsert_sp_trace_state_header,
)

BAGGAGE_SESSION_KEY = "sp.session.id"
_EXPLICIT_SESSION_ATTR_KEYS = (
    "sp.session.id",
    "session.id",
    "gen_ai.conversation.id",
)
_SESSION_ID_ASCII_RE = re.compile(r"^[!-~]{1,128}$")
_TRACEPARENT_V00_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
# W3C Trace Context §3.2.2.1: future versions 01..fe allow trailing fields; ff is invalid.
_TRACEPARENT_FUTURE_RE = re.compile(
    r"^(?!00|ff)([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(?:-.+)?$"
)

_BAGGAGE_MAX_MEMBERS = 180
_BAGGAGE_MAX_MEMBER_BYTES = 4096
_BAGGAGE_MAX_TOTAL_BYTES = 8192

# OTel Context keys populated by `wrap_propagator.extract` & `extract_trace_headers`
# so customer-owned OTel Contexts carry replay state & `X-SP-Replay-Sig` end-to-end
# across non-W3C customer propagators (B3, Datadog) without requiring `extract_trace_headers`.
_SP_STATE_CONTEXT_KEY = otel_context.create_key("softprobe.propagation.sp_state")
_SP_TRACESTATE_CONTEXT_KEY = otel_context.create_key("softprobe.propagation.tracestate")
_SP_REPLAY_SIG_CONTEXT_KEY = otel_context.create_key("softprobe.propagation.replay_sig")
_SP_DETACHED_CONTEXT_KEY = otel_context.create_key("softprobe.propagation.detached")

HeaderCarrier = Mapping[str, Any] | Sequence[tuple[str, str]]


@dataclass(frozen=True)
class SoftprobeContextState:
    """Immutable state stored in Softprobe's private ContextVar."""

    span_stack: tuple[otel_trace.Span, ...] = ()
    inbound_span_context: SpanContext | None = None
    inbound_sp_state: SpTraceState | None = None
    inbound_tracestate: str | None = None
    inbound_replay_sig: str | None = None
    has_inbound_boundary: bool = False
    detached: bool = False
    attributes: Mapping[str, Any] = field(default_factory=dict)
    baggage_entries: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OutgoingSoftprobeHeaders:
    traceparent: str | None = None
    tracestate: str | None = None
    baggage: str | None = None
    replay_sig: str | None = None


_EMPTY_STATE = SoftprobeContextState()

# Private ContextVar owned exclusively by Softprobe.
# Never mutates customer global `opentelemetry.context` (zero host side effects).
_sp_state_var: ContextVar[SoftprobeContextState] = ContextVar(
    "softprobe_context_state", default=_EMPTY_STATE
)

_raw_w3c_propagator = CompositePropagator(
    [TraceContextTextMapPropagator(), W3CBaggagePropagator()]
)


def get_softprobe_context_state() -> SoftprobeContextState:
    return _sp_state_var.get()


def is_detached_context(context: otel_context.Context | None) -> bool:
    return bool(
        context is not None
        and otel_context.get_value(_SP_DETACHED_CONTEXT_KEY, context=context)
    )


def mark_detached_context(context: otel_context.Context) -> otel_context.Context:
    return otel_context.set_value(_SP_DETACHED_CONTEXT_KEY, True, context=context)


def push_softprobe_span(
    span: otel_trace.Span,
    *,
    detached: bool = False,
) -> Token[SoftprobeContextState]:
    """Push a Softprobe span onto Softprobe's private ContextVar span stack."""
    current = _sp_state_var.get()
    if detached:
        nxt = SoftprobeContextState(
            span_stack=(span,),
            has_inbound_boundary=current.has_inbound_boundary,
            detached=True,
            attributes=dict(current.attributes),
            baggage_entries=dict(current.baggage_entries),
        )
    else:
        nxt = SoftprobeContextState(
            span_stack=(*current.span_stack, span),
            inbound_span_context=current.inbound_span_context,
            inbound_sp_state=current.inbound_sp_state,
            inbound_tracestate=current.inbound_tracestate,
            inbound_replay_sig=current.inbound_replay_sig,
            has_inbound_boundary=current.has_inbound_boundary,
            detached=current.detached,
            attributes=current.attributes,
            baggage_entries=current.baggage_entries,
        )
    return _sp_state_var.set(nxt)


def reset_softprobe_state(token: Token[SoftprobeContextState]) -> None:
    _sp_state_var.reset(token)


@contextmanager
def with_softprobe_span(
    span: otel_trace.Span,
    *,
    detached: bool = False,
) -> Generator[otel_trace.Span, None, None]:
    token = push_softprobe_span(span, detached=detached)
    try:
        yield span
    finally:
        reset_softprobe_state(token)


class _CaseInsensitiveCarrierGetter(Getter[HeaderCarrier]):
    def get(self, carrier: HeaderCarrier, key: str) -> list[str] | None:
        values = _read_header_values(carrier, key)
        return values if values else None

    def keys(self, carrier: HeaderCarrier) -> list[str]:
        if isinstance(carrier, Mapping):
            return [k for k in carrier if isinstance(k, str)]
        return [k for k, _ in carrier if isinstance(k, str)]


_HEADER_GETTER = _CaseInsensitiveCarrierGetter()


def _read_header_values(headers: HeaderCarrier | None, target: str) -> list[str]:
    if not headers:
        return []
    lower = target.lower()
    values: list[str] = []
    if isinstance(headers, Mapping):
        for entry_key, raw in headers.items():
            if not isinstance(entry_key, str) or entry_key.lower() != lower:
                continue
            if isinstance(raw, str):
                trimmed = raw.strip()
                if trimmed:
                    values.append(trimmed)
            elif isinstance(raw, (list, tuple)):
                for item in raw:
                    if isinstance(item, str):
                        trimmed = item.strip()
                        if trimmed:
                            values.append(trimmed)
    else:
        for entry_key, raw in headers:
            if not isinstance(entry_key, str) or entry_key.lower() != lower:
                continue
            if isinstance(raw, str):
                trimmed = raw.strip()
                if trimmed:
                    values.append(trimmed)
    return values


def _read_header_joined(headers: HeaderCarrier | None, target: str) -> str | None:
    values = _read_header_values(headers, target)
    return ",".join(values) if values else None


def _read_single_header(headers: HeaderCarrier | None, target: str) -> str | None:
    values = _read_header_values(headers, target)
    return values[0] if values else None


def _read_carrier_key(
    carrier: CarrierT,
    getter: Getter[CarrierT],
    key: str,
) -> str | None:
    raw = getter.get(carrier, key)
    if not raw:
        raw = getter.get(carrier, key.lower())
    if not raw:
        return None
    parts = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return ",".join(parts) if parts else None


def normalize_valid_session_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    if not _SESSION_ID_ASCII_RE.match(trimmed):
        return None
    return trimmed


def parse_w3c_traceparent(raw: str | None) -> SpanContext | None:
    if not isinstance(raw, str):
        return None
    trimmed = raw.strip()
    v00 = _TRACEPARENT_V00_RE.match(trimmed)
    if v00:
        trace_id_hex = v00.group(1)
        span_id_hex = v00.group(2)
        flags_hex = v00.group(3)
    else:
        future = _TRACEPARENT_FUTURE_RE.match(trimmed)
        if not future:
            return None
        trace_id_hex = future.group(2)
        span_id_hex = future.group(3)
        flags_hex = future.group(4)

    if not is_valid_w3c_trace_id(trace_id_hex) or not is_valid_w3c_span_id(span_id_hex):
        return None
    flags = int(flags_hex, 16)
    return SpanContext(
        trace_id=int(trace_id_hex, 16),
        span_id=int(span_id_hex, 16),
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED if (flags & 0x01) else TraceFlags.DEFAULT),
    )


def is_valid_traceparent_header(raw: str | None) -> bool:
    return parse_w3c_traceparent(raw) is not None


def _parse_baggage_entries(raw: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw:
        return out
    for part in raw.split(","):
        trimmed = part.strip()
        if not trimmed:
            continue
        semi_idx = trimmed.find(";")
        pair = trimmed[:semi_idx].strip() if semi_idx >= 0 else trimmed
        eq_idx = pair.find("=")
        if eq_idx <= 0:
            continue
        raw_key = pair[:eq_idx].strip()
        raw_val = pair[eq_idx + 1 :].strip()
        if not raw_key or not raw_val:
            continue
        key = unquote(raw_key).strip()
        if not key:
            continue
        out[key] = unquote(raw_val)
    return out


def set_session_baggage(
    session_id: str | None,
    context: otel_context.Context | None = None,
) -> otel_context.Context:
    base = context if context is not None else otel_context.get_current()
    valid = normalize_valid_session_id(session_id)
    if valid is None:
        return base
    return otel_baggage.set_baggage(BAGGAGE_SESSION_KEY, valid, context=base)


def get_baggage_session_id(
    context: otel_context.Context | None = None,
) -> str | None:
    if context is not None:
        raw_ctx = otel_baggage.get_baggage(BAGGAGE_SESSION_KEY, context=context)
        head_ctx = raw_ctx.split(";", 1)[0] if isinstance(raw_ctx, str) else raw_ctx
        valid_ctx = normalize_valid_session_id(head_ctx)
        if valid_ctx is not None:
            return valid_ctx

    state = _sp_state_var.get()
    from_state_baggage = normalize_valid_session_id(
        state.baggage_entries.get(BAGGAGE_SESSION_KEY)
    )
    if from_state_baggage is not None:
        return from_state_baggage
    from_state_attr = normalize_valid_session_id(state.attributes.get("session_id"))
    if from_state_attr is not None:
        return from_state_attr

    if state.has_inbound_boundary:
        # Active `extract_trace_headers` boundary owns inbound baggage cleanly;
        # do not fall back to outer global OTel baggage from `wrap_propagator`.
        return None

    raw_global = otel_baggage.get_baggage(
        BAGGAGE_SESSION_KEY, context=otel_context.get_current()
    )
    head_global = raw_global.split(";", 1)[0] if isinstance(raw_global, str) else raw_global
    return normalize_valid_session_id(head_global)


@contextmanager
def extract_trace_headers(
    headers: HeaderCarrier | None,
) -> Generator[otel_context.Context, None, None]:
    """Extract inbound W3C traceparent, tracestate(sp=), baggage, and X-SP-Replay-Sig
    into Softprobe's private ContextVar without mutating customer global OTel context.

    Treated as a complete new inbound request boundary: replaces inbound fields and
    attributes cleanly (never inheriting stale outer replay state, baggage, or attributes),
    including when `headers` is empty or None.
    """
    if not headers:
        empty_boundary = SoftprobeContextState(
            span_stack=(),
            has_inbound_boundary=True,
            detached=False,
            attributes={},
            baggage_entries={},
        )
        token = _sp_state_var.set(empty_boundary)
        try:
            yield otel_context.Context()
        finally:
            _sp_state_var.reset(token)
        return

    empty_ctx = otel_context.Context()
    extracted_ctx = _raw_w3c_propagator.extract(
        carrier=headers,
        context=empty_ctx,
        getter=_HEADER_GETTER,
    )

    tp_values = _read_header_values(headers, "traceparent")
    # W3C Trace Context §3.2.3.1: MUST NOT use traceparent if more than one header is present.
    raw_traceparent = tp_values[0] if len(tp_values) == 1 else None
    parsed_tp = parse_w3c_traceparent(raw_traceparent)
    w3c_sc = parsed_tp
    if w3c_sc is None and len(tp_values) == 0:
        otel_sc = otel_trace.get_current_span(extracted_ctx).get_span_context()
        if otel_sc.is_valid:
            w3c_sc = otel_sc

    raw_tracestate = _read_header_joined(headers, "tracestate")
    sp_vendor_val = extract_sp_vendor_entry(raw_tracestate)
    parsed_sp_state = decode_sp_trace_state(sp_vendor_val) if sp_vendor_val else None
    if is_sp_trace_state_empty(parsed_sp_state):
        parsed_sp_state = None

    raw_baggage = _read_header_joined(headers, "baggage")
    # Parse directly via `_parse_baggage_entries` so percent-encoded keys (e.g. `%E7%A7%9F`)
    # are decoded exactly once (Python OTel's W3CBaggagePropagator leaves keys un-unquoted,
    # which would otherwise create duplicate raw+decoded keys and double-encode `%25E7...`).
    parsed_baggage = _parse_baggage_entries(raw_baggage)

    replay_sig = _read_single_header(headers, SP_REPLAY_SIG_HEADER)

    # Build the yielded OTel Context cleanly from an empty Context so rejected/duplicate
    # `traceparent` headers never leak through `_raw_w3c_propagator` into `yielded_ctx`,
    # and percent-encoded baggage keys (e.g. `%E7%A7%9F`) stay single-decoded consistently.
    yielded_ctx = otel_context.Context()
    if w3c_sc is not None:
        otel_sc = otel_trace.get_current_span(extracted_ctx).get_span_context()
        if otel_sc.is_valid and otel_sc.trace_id == w3c_sc.trace_id and otel_sc.trace_state:
            w3c_sc = SpanContext(
                trace_id=w3c_sc.trace_id,
                span_id=w3c_sc.span_id,
                is_remote=True,
                trace_flags=w3c_sc.trace_flags,
                trace_state=otel_sc.trace_state,
            )
        yielded_ctx = otel_trace.set_span_in_context(
            NonRecordingSpan(w3c_sc), context=yielded_ctx
        )
    for bk, bv in parsed_baggage.items():
        yielded_ctx = otel_baggage.set_baggage(bk, bv, context=yielded_ctx)
    if raw_tracestate:
        yielded_ctx = otel_context.set_value(
            _SP_TRACESTATE_CONTEXT_KEY, raw_tracestate, context=yielded_ctx
        )
    if parsed_sp_state is not None:
        yielded_ctx = otel_context.set_value(
            _SP_STATE_CONTEXT_KEY, parsed_sp_state, context=yielded_ctx
        )
    if replay_sig:
        yielded_ctx = otel_context.set_value(
            _SP_REPLAY_SIG_CONTEXT_KEY, replay_sig, context=yielded_ctx
        )

    next_state = SoftprobeContextState(
        span_stack=(),
        inbound_span_context=w3c_sc,
        inbound_sp_state=parsed_sp_state,
        inbound_tracestate=raw_tracestate,
        inbound_replay_sig=replay_sig,
        has_inbound_boundary=True,
        detached=False,
        attributes={},
        baggage_entries=parsed_baggage,
    )
    token = _sp_state_var.set(next_state)
    try:
        yield yielded_ctx
    finally:
        _sp_state_var.reset(token)


def resolve_softprobe_span_parent_context(
    *,
    explicit_parent_span: otel_trace.Span | None = None,
    explicit_parent_span_context: SpanContext | None = None,
    root: bool = False,
    detached: bool = False,
    explicit_context: otel_context.Context | None = None,
) -> otel_context.Context:
    """Resolve effective OTel parent Context per 4-level contract priority:
      1. Softprobe private ContextVar span stack top
      2. Inbound extracted W3C context in Softprobe ContextVar (Browser -> Python edge)
      3. Read-only dynamic peek of customer active OTel span (never mutates global context)
      4. Fresh root Context

    Baggage (`sp.session.id`) is attached independently of traceId priority.
    """
    state = _sp_state_var.get()
    session_id = get_baggage_session_id(explicit_context)

    def finalize(ctx: otel_context.Context, *, mark_detached: bool = False) -> otel_context.Context:
        out = set_session_baggage(session_id, context=ctx) if session_id else ctx
        if mark_detached:
            out = otel_context.set_value(_SP_DETACHED_CONTEXT_KEY, True, context=out)
        return out

    base_ctx = otel_context.Context() if (root or detached) else otel_context.get_current()
    if state.has_inbound_boundary and not (root or detached):
        # An active `extract_trace_headers` boundary owns inbound SP state and baggage;
        # strip stale outer `wrap_propagator` SP keys & session baggage from global OTel context.
        base_ctx = otel_context.set_value(_SP_STATE_CONTEXT_KEY, None, context=base_ctx)
        base_ctx = otel_context.set_value(_SP_TRACESTATE_CONTEXT_KEY, None, context=base_ctx)
        base_ctx = otel_context.set_value(_SP_REPLAY_SIG_CONTEXT_KEY, None, context=base_ctx)
        base_ctx = otel_baggage.remove_baggage(BAGGAGE_SESSION_KEY, context=base_ctx)

    if explicit_parent_span is not None:
        return finalize(
            otel_trace.set_span_in_context(explicit_parent_span, context=base_ctx),
            mark_detached=detached,
        )

    if explicit_parent_span_context is not None and explicit_parent_span_context.is_valid:
        return finalize(
            otel_trace.set_span_in_context(
                NonRecordingSpan(explicit_parent_span_context),
                context=base_ctx,
            ),
            mark_detached=detached,
        )

    if root:
        return finalize(otel_context.Context(), mark_detached=True)

    if explicit_context is not None:
        explicit_sc = otel_trace.get_current_span(explicit_context).get_span_context()
        if explicit_sc.is_valid:
            return finalize(explicit_context, mark_detached=detached)
        # Per OTel Python spec, passing an explicit Context with no active span (e.g.
        # `Context()`) requests a detached root span — do NOT fall through to Levels 1-3.
        return finalize(explicit_context, mark_detached=True)

    # Level 1: Softprobe private ContextVar span stack top
    if state.span_stack:
        top_span = state.span_stack[-1]
        lvl1_base = otel_context.Context() if state.detached else base_ctx
        return finalize(
            otel_trace.set_span_in_context(top_span, context=lvl1_base),
            mark_detached=state.detached,
        )

    # Level 2: Inbound extracted W3C context in Softprobe ContextVar
    if state.inbound_span_context is not None and not state.detached:
        return finalize(
            otel_trace.set_span_in_context(
                NonRecordingSpan(state.inbound_span_context),
                context=base_ctx,
            )
        )

    # Level 3: Read-only peek of customer active global OTel span
    customer_sc = otel_trace.get_current_span().get_span_context()
    if customer_sc.is_valid:
        return finalize(
            otel_trace.set_span_in_context(
                NonRecordingSpan(customer_sc),
                context=base_ctx,
            )
        )

    # Level 4: Fresh root
    return finalize(base_ctx)


def resolve_active_outbound_span_context(
    context: otel_context.Context | None = None,
) -> SpanContext | None:
    if context is not None:
        if len(context) == 0:
            # Explicit empty `Context()` requests detached/no-span outbound injection.
            return None
        from_ctx = otel_trace.get_current_span(context).get_span_context()
        if from_ctx.is_valid:
            return from_ctx
        if is_detached_context(context):
            return None

    state = _sp_state_var.get()
    if state.span_stack:
        top_sc = state.span_stack[-1].get_span_context()
        if top_sc.is_valid:
            return top_sc

    if (
        not state.detached
        and state.inbound_span_context is not None
        and state.inbound_span_context.is_valid
    ):
        return state.inbound_span_context

    if not state.has_inbound_boundary and not state.detached:
        global_sc = otel_trace.get_current_span().get_span_context()
        if global_sc.is_valid:
            return global_sc
    return None


def build_outgoing_softprobe_headers(
    *,
    context: otel_context.Context | None = None,
    existing_tracestate: str | Sequence[str] | None = None,
    forward_all_baggage: bool = False,
) -> OutgoingSoftprobeHeaders:
    """Compute outbound propagation headers from explicit OTel Context + Softprobe ContextVar.

    When `forward_all_baggage=True` (used by `inject_trace_headers`), forwards all
    non-session baggage entries (from explicit `context` if given, otherwise Softprobe
    ContextVar + `otel_context.get_current()`), percent-encoded and bounded by W3C
    limits (180 members / 4096B per member / 8192B total, `sp.session.id` first).
    Defaults to `False` so `wrap_propagator` only emits `sp.session.id` and never
    leaks customer in-process OTel baggage through trace-only propagators.
    """
    if context is not None and len(context) == 0:
        # Explicit empty `Context()` detaches outbound propagation cleanly.
        return OutgoingSoftprobeHeaders()

    state = _sp_state_var.get()
    is_ctx_detached = is_detached_context(context)
    span_ctx = resolve_active_outbound_span_context(context)
    inherit_inbound = (not state.detached) and (not is_ctx_detached)

    # When no explicit `context` is passed and no `extract_trace_headers` boundary owns
    # inbound state, check `otel_context.get_current()` (unless detached) so frameworks
    # using `wrap_propagator` without `extract_trace_headers` still forward replay state.
    eff_ctx: otel_context.Context | None = (
        (None if is_ctx_detached else context)
        if context is not None
        else (
            otel_context.get_current()
            if (inherit_inbound and not state.has_inbound_boundary)
            else None
        )
    )

    ctx_sp_state_raw = (
        otel_context.get_value(_SP_STATE_CONTEXT_KEY, context=eff_ctx)
        if eff_ctx is not None
        else None
    )
    ctx_sp_state = ctx_sp_state_raw if isinstance(ctx_sp_state_raw, SpTraceState) else None

    ctx_tracestate_raw = (
        otel_context.get_value(_SP_TRACESTATE_CONTEXT_KEY, context=eff_ctx)
        if eff_ctx is not None
        else None
    )
    ctx_tracestate = ctx_tracestate_raw if isinstance(ctx_tracestate_raw, str) else None

    ctx_replay_sig_raw = (
        otel_context.get_value(_SP_REPLAY_SIG_CONTEXT_KEY, context=eff_ctx)
        if eff_ctx is not None
        else None
    )
    ctx_replay_sig = ctx_replay_sig_raw if isinstance(ctx_replay_sig_raw, str) else None

    traceparent: str | None = None
    tracestate: str | None = None

    span_ts_header = span_ctx.trace_state.to_header() if (span_ctx and span_ctx.trace_state) else None
    existing_ts_raw: str | Sequence[str] | None = (
        existing_tracestate
        if existing_tracestate is not None
        else (
            ctx_tracestate
            if ctx_tracestate is not None
            else (
                state.inbound_tracestate
                if inherit_inbound and state.inbound_tracestate is not None
                else span_ts_header
            )
        )
    )

    existing_sp_from_header = extract_sp_vendor_entry(existing_ts_raw)
    existing_sp_state = (
        decode_sp_trace_state(existing_sp_from_header)
        if existing_sp_from_header
        else (ctx_sp_state or (state.inbound_sp_state if inherit_inbound else None))
    )

    if span_ctx is not None:
        tid_hex = format(span_ctx.trace_id, "032x")
        sid_hex = format(span_ctx.span_id, "016x")
        valid_trace = is_valid_w3c_trace_id(tid_hex)
        valid_span = is_valid_w3c_span_id(sid_hex)
        if valid_trace and valid_span:
            flags = format(int(span_ctx.trace_flags) & 0xFF, "02x")
            traceparent = f"00-{tid_hex}-{sid_hex}-{flags}"

        merged_sp = merge_sp_trace_state(
            existing_sp_state,
            tid=tid_hex,
            sid=sid_hex if valid_span else None,
        )
        encoded_sp = encode_sp_trace_state(merged_sp)
        if encoded_sp:
            tracestate = upsert_sp_trace_state_header(existing_ts_raw, encoded_sp)
    elif existing_sp_state is not None and not is_sp_trace_state_empty(existing_sp_state):
        encoded_sp = encode_sp_trace_state(existing_sp_state)
        if encoded_sp:
            tracestate = upsert_sp_trace_state_header(existing_ts_raw, encoded_sp)

    session_id = get_baggage_session_id(context)
    if session_id is None:
        active_span: otel_trace.Span | None = None
        if context is not None:
            active_span = otel_trace.get_current_span(context)
        elif state.span_stack:
            active_span = state.span_stack[-1]
        elif not state.has_inbound_boundary:
            active_span = otel_trace.get_current_span()
        span_attrs = getattr(active_span, "attributes", None)
        session_id = _read_explicit_session_attribute(span_attrs)

    baggage_map: dict[str, str] = {}

    def add_baggage_entry(raw_key: str, raw_val: str) -> None:
        key = raw_key.strip()
        val = raw_val.strip()
        if not key or not val:
            return
        if key == BAGGAGE_SESSION_KEY:
            valid = normalize_valid_session_id(val)
            if valid:
                baggage_map[key] = valid
            return
        baggage_map[key] = val

    if forward_all_baggage:
        if context is not None:
            for k, v in otel_baggage.get_all(context=context).items():
                if isinstance(v, str) and v:
                    add_baggage_entry(k, v)
        else:
            for k, v in state.baggage_entries.items():
                add_baggage_entry(k, v)
            if not state.has_inbound_boundary:
                for k, v in otel_baggage.get_all(context=otel_context.get_current()).items():
                    if isinstance(v, str) and v:
                        add_baggage_entry(k, v)

    ordered: list[tuple[str, str]] = []
    effective_session = session_id or baggage_map.get(BAGGAGE_SESSION_KEY)
    if effective_session:
        ordered.append((BAGGAGE_SESSION_KEY, effective_session))
    for k, v in baggage_map.items():
        if k == BAGGAGE_SESSION_KEY:
            continue
        ordered.append((k, v))

    encoded_members: list[str] = []
    total_bytes = 0
    for k, v in ordered:
        if len(encoded_members) >= _BAGGAGE_MAX_MEMBERS:
            break
        try:
            member = f"{quote(k, safe='')}={quote(v, safe='')}"
            member_bytes = len(member.encode("utf-8"))
        except (TypeError, ValueError, UnicodeError):
            continue
        if member_bytes > _BAGGAGE_MAX_MEMBER_BYTES:
            continue
        next_total = total_bytes + (1 if encoded_members else 0) + member_bytes
        if next_total > _BAGGAGE_MAX_TOTAL_BYTES:
            break
        encoded_members.append(member)
        total_bytes = next_total

    baggage = ",".join(encoded_members) if encoded_members else None
    replay_sig = ctx_replay_sig or (state.inbound_replay_sig if inherit_inbound else None)

    return OutgoingSoftprobeHeaders(
        traceparent=traceparent,
        tracestate=tracestate,
        baggage=baggage,
        replay_sig=replay_sig,
    )


def _extract_baggage_member_key(member: str) -> str | None:
    eq_idx = member.find("=")
    if eq_idx <= 0:
        return None
    key = member[:eq_idx].strip()
    return key or None


def _merge_baggage_header_values(
    existing: str | None,
    injected: str | None,
) -> str | None:
    existing_trimmed = (existing or "").strip()
    injected_trimmed = (injected or "").strip()
    if not existing_trimmed:
        return injected_trimmed or None
    if not injected_trimmed:
        return existing_trimmed

    members: list[str] = []
    seen_keys: set[str] = set()
    total_bytes = 0

    def try_append(item: str) -> bool:
        nonlocal total_bytes
        if len(members) >= _BAGGAGE_MAX_MEMBERS:
            return False
        item_bytes = len(item.encode("utf-8"))
        if item_bytes > _BAGGAGE_MAX_MEMBER_BYTES:
            return False
        next_total = total_bytes + (1 if members else 0) + item_bytes
        if next_total > _BAGGAGE_MAX_TOTAL_BYTES:
            return False
        members.append(item)
        total_bytes = next_total
        return True

    # Keep caller's explicit `existing` entries taking precedence over `injected` for
    # colliding keys, while prioritizing `sp.session.id` first when `existing` omits it
    # so W3C 180-member / 8192-byte truncation never drops the active Softprobe session.
    existing_items = [r.strip() for r in existing_trimmed.split(",") if r.strip()]
    injected_items = [r.strip() for r in injected_trimmed.split(",") if r.strip()]

    existing_has_session = any(
        _extract_baggage_member_key(item) == BAGGAGE_SESSION_KEY
        for item in existing_items
    )
    if not existing_has_session:
        for item in injected_items:
            if _extract_baggage_member_key(item) == BAGGAGE_SESSION_KEY:
                if try_append(item):
                    seen_keys.add(BAGGAGE_SESSION_KEY)
                break

    for item in existing_items:
        key = _extract_baggage_member_key(item)
        if key and key in seen_keys:
            continue
        if try_append(item) and key:
            seen_keys.add(key)
    for item in injected_items:
        key = _extract_baggage_member_key(item)
        if key and key in seen_keys:
            continue
        if try_append(item) and key:
            seen_keys.add(key)
    return ",".join(members) if members else None


def _extract_non_empty_strings(val: Any) -> list[str]:
    if isinstance(val, str):
        trimmed = val.strip()
        return [trimmed] if trimmed else []
    if isinstance(val, (list, tuple)):
        return [item.strip() for item in val if isinstance(item, str) and item.strip()]
    return []


def _take_case_insensitive_header(headers: dict[str, str], target: str) -> str | None:
    lower = target.lower()
    values: list[str] = []
    for key in list(headers.keys()):
        if key.lower() == lower:
            values.extend(_extract_non_empty_strings(headers.pop(key)))
    return ",".join(values) if values else None


def _take_first_case_insensitive_header(headers: dict[str, str], target: str) -> str | None:
    lower = target.lower()
    first: str | None = None
    for key in list(headers.keys()):
        if key.lower() != lower:
            continue
        extracted = _extract_non_empty_strings(headers.pop(key))
        if first is None and extracted:
            first = extracted[0]
    return first


def _preserve_valid_traceparent_header(headers: dict[str, str]) -> str | None:
    valid_existing: str | None = None
    kept_key: str | None = None
    for key in list(headers.keys()):
        if key.lower() != "traceparent":
            continue
        extracted = _extract_non_empty_strings(headers[key])
        if not extracted:
            del headers[key]
            continue
        candidate = extracted[0]
        if is_valid_traceparent_header(candidate):
            if valid_existing is None:
                valid_existing = candidate
                kept_key = key
            else:
                del headers[key]
    if kept_key is not None and valid_existing is not None:
        headers[kept_key] = valid_existing
        for key in list(headers.keys()):
            if key.lower() == "traceparent" and key != kept_key:
                del headers[key]
    return valid_existing


def _delete_case_insensitive_header(headers: dict[str, str], target: str) -> None:
    lower = target.lower()
    for key in list(headers.keys()):
        if key.lower() == lower:
            del headers[key]


def inject_trace_headers(
    headers: Mapping[str, str] | None = None,
    *,
    context: otel_context.Context | None = None,
) -> dict[str, str]:
    """Inject outbound W3C traceparent (non-overwrite), tracestate(sp=), baggage, and X-SP-Replay-Sig."""
    out: dict[str, str] = dict(headers or {})
    valid_existing_tp = _preserve_valid_traceparent_header(out)
    prior_tracestate = _take_case_insensitive_header(out, "tracestate")
    prior_baggage = _take_case_insensitive_header(out, "baggage")
    existing_replay_sig = _take_first_case_insensitive_header(out, SP_REPLAY_SIG_HEADER)

    built = build_outgoing_softprobe_headers(
        context=context,
        existing_tracestate=prior_tracestate,
        forward_all_baggage=True,
    )

    if valid_existing_tp is None and built.traceparent:
        _delete_case_insensitive_header(out, "traceparent")
        out["traceparent"] = built.traceparent

    if built.tracestate:
        out["tracestate"] = built.tracestate
    elif prior_tracestate:
        out["tracestate"] = prior_tracestate

    merged_baggage = _merge_baggage_header_values(prior_baggage, built.baggage)
    if merged_baggage:
        out["baggage"] = merged_baggage

    final_replay_sig = existing_replay_sig or built.replay_sig
    if final_replay_sig:
        out[SP_REPLAY_SIG_HEADER] = final_replay_sig

    return out


class _WrappedSoftprobePropagator(TextMapPropagator):
    def __init__(self, customer_propagator: TextMapPropagator) -> None:
        self._customer = customer_propagator
        self._replay_sig_lower = SP_REPLAY_SIG_HEADER.lower()

    def extract(
        self,
        carrier: CarrierT,
        context: otel_context.Context | None = None,
        getter: Getter[CarrierT] = default_getter,
    ) -> otel_context.Context:
        next_ctx = self._customer.extract(carrier=carrier, context=context, getter=getter)
        try:
            raw_ts = _read_carrier_key(carrier, getter, "tracestate")
            if raw_ts:
                next_ctx = otel_context.set_value(
                    _SP_TRACESTATE_CONTEXT_KEY, raw_ts, context=next_ctx
                )
                sp_vendor = extract_sp_vendor_entry(raw_ts)
                if sp_vendor:
                    decoded = decode_sp_trace_state(sp_vendor)
                    if not is_sp_trace_state_empty(decoded):
                        next_ctx = otel_context.set_value(
                            _SP_STATE_CONTEXT_KEY, decoded, context=next_ctx
                        )

            replay_sig = _read_carrier_key(carrier, getter, SP_REPLAY_SIG_HEADER)
            if replay_sig:
                next_ctx = otel_context.set_value(
                    _SP_REPLAY_SIG_CONTEXT_KEY, replay_sig, context=next_ctx
                )

            if otel_baggage.get_baggage(BAGGAGE_SESSION_KEY, context=next_ctx) is None:
                raw_baggage = _read_carrier_key(carrier, getter, "baggage")
                parsed = _parse_baggage_entries(raw_baggage)
                sid = normalize_valid_session_id(parsed.get(BAGGAGE_SESSION_KEY))
                if sid:
                    next_ctx = set_session_baggage(sid, context=next_ctx)
        except Exception:  # noqa: BLE001, S110
            # Never break host inbound extraction on malformed headers.
            pass
        return next_ctx

    def inject(
        self,
        carrier: CarrierT,
        context: otel_context.Context | None = None,
        setter: Setter[CarrierT] = default_setter,
    ) -> None:
        replay_sig_lower = self._replay_sig_lower
        buffered: dict[str, str | None] = {
            "tracestate": None,
            "baggage": None,
            "replay_sig": None,
        }

        class _InterceptingSetter(Setter[CarrierT]):
            def set(self, c: CarrierT, key: str, value: str) -> None:
                lower = key.lower()
                trimmed = value.strip()
                if lower == "tracestate":
                    if trimmed:
                        prev = buffered["tracestate"]
                        buffered["tracestate"] = f"{prev},{trimmed}" if prev else trimmed
                    return
                if lower == "baggage":
                    if trimmed:
                        prev = buffered["baggage"]
                        buffered["baggage"] = f"{prev},{trimmed}" if prev else trimmed
                    return
                if lower == replay_sig_lower:
                    if trimmed:
                        buffered["replay_sig"] = trimmed
                    return
                setter.set(c, key, value)

        self._customer.inject(
            carrier=carrier, context=context, setter=_InterceptingSetter()
        )

        try:
            built = build_outgoing_softprobe_headers(
                context=context,
                existing_tracestate=buffered["tracestate"],
                forward_all_baggage=False,
            )
        except Exception:  # noqa: BLE001
            built = OutgoingSoftprobeHeaders()

        final_ts = built.tracestate or buffered["tracestate"]
        if final_ts:
            setter.set(carrier, "tracestate", final_ts)

        merged_baggage = _merge_baggage_header_values(buffered["baggage"], built.baggage)
        if merged_baggage:
            setter.set(carrier, "baggage", merged_baggage)

        final_sig = buffered["replay_sig"] or built.replay_sig
        if final_sig:
            setter.set(carrier, SP_REPLAY_SIG_HEADER, final_sig)

    @property
    def fields(self) -> set[str]:
        return set(self._customer.fields) | {
            "tracestate",
            "baggage",
            SP_REPLAY_SIG_HEADER,
        }


def wrap_propagator(customer_propagator: TextMapPropagator) -> TextMapPropagator:
    """Wrap a customer's OTel TextMapPropagator (W3C, B3, Datadog, etc.) to propagate
    Softprobe `tracestate(sp=)`, `baggage(sp.session.id)`, and `X-SP-Replay-Sig`
    without overwriting customer headers or duplicating append-only setter writes.
    """
    return _WrappedSoftprobePropagator(customer_propagator)


def create_softprobe_propagator() -> TextMapPropagator:
    return wrap_propagator(_raw_w3c_propagator)


def get_propagated_attributes() -> dict[str, Any]:
    return dict(_sp_state_var.get().attributes)


@contextmanager
def propagate_attributes(
    *,
    session_id: str | None = None,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    version: str | None = None,
    release: str | None = None,
    trace_name: str | None = None,
) -> Generator[None, None, None]:
    """Temporarily override Softprobe defaults and session baggage inside Softprobe's
    private ContextVar without mutating customer global OTel context.
    """
    current = _sp_state_var.get()
    merged = dict(current.attributes)
    if session_id is not None:
        merged["session_id"] = session_id
    if user_id is not None:
        merged["user_id"] = user_id
    if tags is not None:
        merged["tags"] = list(tags)
    if metadata is not None:
        base_meta = dict(merged.get("metadata") or {})
        base_meta.update(dict(metadata))
        merged["metadata"] = base_meta
    if version is not None:
        merged["version"] = version
    if release is not None:
        merged["release"] = release
    if trace_name is not None:
        merged["trace_name"] = trace_name

    next_baggage = dict(current.baggage_entries)
    valid_sid = normalize_valid_session_id(merged.get("session_id"))
    if valid_sid is not None:
        next_baggage[BAGGAGE_SESSION_KEY] = valid_sid

    nxt = SoftprobeContextState(
        span_stack=current.span_stack,
        inbound_span_context=current.inbound_span_context,
        inbound_sp_state=current.inbound_sp_state,
        inbound_tracestate=current.inbound_tracestate,
        inbound_replay_sig=current.inbound_replay_sig,
        has_inbound_boundary=current.has_inbound_boundary,
        detached=current.detached,
        attributes=merged,
        baggage_entries=next_baggage,
    )
    token = _sp_state_var.set(nxt)
    try:
        yield
    finally:
        _sp_state_var.reset(token)


def _read_explicit_session_attribute(attrs: Mapping[str, Any] | None) -> str | None:
    if not attrs:
        return None
    for key in _EXPLICIT_SESSION_ATTR_KEYS:
        valid = normalize_valid_session_id(attrs.get(key))
        if valid is not None:
            return valid
    return None


def _has_explicit_session_attribute(attrs: Mapping[str, Any] | None) -> bool:
    if not attrs:
        return False
    for key in _EXPLICIT_SESSION_ATTR_KEYS:
        val = attrs.get(key)
        if isinstance(val, str) and val.strip():
            return True
    return False


class BaggageSessionSpanProcessor(SpanProcessor):
    """Stamps Softprobe session IDs and read-only `sp.*` correlation attributes onto spans
    without mutating OTel trace identity. Safe to attach to a customer's `TracerProvider`.
    """

    def on_start(
        self,
        span: Span,
        parent_context: otel_context.Context | None = None,
    ) -> None:
        state = _sp_state_var.get()
        existing_attrs = getattr(span, "attributes", None)

        eff_parent_ctx = (
            parent_context if parent_context is not None else otel_context.get_current()
        )
        parent_sc = otel_trace.get_current_span(eff_parent_ctx).get_span_context()
        is_entry_span = (not parent_sc.is_valid) or parent_sc.is_remote

        is_explicit_empty_ctx = parent_context is not None and len(parent_context) == 0
        is_detached_ctx = is_explicit_empty_ctx or bool(
            otel_context.get_value(_SP_DETACHED_CONTEXT_KEY, context=eff_parent_ctx)
        )

        if not _has_explicit_session_attribute(existing_attrs):
            if is_explicit_empty_ctx:
                session_id = None
            elif is_detached_ctx and parent_context is not None:
                # For detached contexts (e.g. `root=True` finalized with orthogonal session,
                # or explicit `Context()` with none), read session ONLY from `parent_context`.
                raw_det = otel_baggage.get_baggage(BAGGAGE_SESSION_KEY, context=parent_context)
                head_det = raw_det.split(";", 1)[0] if isinstance(raw_det, str) else raw_det
                session_id = normalize_valid_session_id(head_det)
            else:
                session_id = get_baggage_session_id(parent_context)
            if session_id is not None:
                span.set_attribute("sp.session.id", session_id)
                span.set_attribute("gen_ai.conversation.id", session_id)

        # When `parent_context is None` inside an `extract_trace_headers` boundary, do NOT
        # read stale outer `wrap_propagator` SP keys from ambient global OTel context.
        ctx_sp_raw = (
            None
            if (parent_context is None and state.has_inbound_boundary)
            else otel_context.get_value(_SP_STATE_CONTEXT_KEY, context=eff_parent_ctx)
        )
        span_sc = span.get_span_context()
        if isinstance(ctx_sp_raw, SpTraceState):
            if is_detached_ctx or (state.detached and parent_context is None):
                return
            if (
                parent_sc.is_valid
                and span_sc.is_valid
                and span_sc.trace_id != parent_sc.trace_id
            ):
                return
            sp_state = ctx_sp_raw
        else:
            if state.detached or is_detached_ctx or state.inbound_sp_state is None:
                return
            if (
                state.inbound_span_context is not None
                and span_sc.is_valid
                and span_sc.trace_id != state.inbound_span_context.trace_id
            ):
                return
            sp_state = state.inbound_sp_state

        attrs_map = existing_attrs if isinstance(existing_attrs, Mapping) else {}
        if sp_state.tid and "sp.record.trace_id" not in attrs_map:
            span.set_attribute("sp.record.trace_id", sp_state.tid)
        if sp_state.rid and "sp.replay.id" not in attrs_map:
            span.set_attribute("sp.replay.id", sp_state.rid)
        if sp_state.mode and "sp.mode" not in attrs_map:
            span.set_attribute("sp.mode", sp_state.mode)
        if (
            is_valid_w3c_span_id(sp_state.sid)
            and is_entry_span
            and "sp.upstream.sid" not in attrs_map
        ):
            span.set_attribute("sp.upstream.sid", sp_state.sid)

    def on_end(self, span: ReadableSpan) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def create_softprobe_span_processor() -> SpanProcessor:
    """Create a SpanProcessor safe to attach directly to a customer-owned OTel TracerProvider."""
    return BaggageSessionSpanProcessor()
