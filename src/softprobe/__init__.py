"""Softprobe Python instrumentation SDK."""

from typing import Any

from softprobe.client import SoftprobeClient
from softprobe.observation import Generation, Observation
from softprobe.propagation import (
    BAGGAGE_SESSION_KEY,
    BaggageSessionSpanProcessor,
    OutgoingSoftprobeHeaders,
    SoftprobeContextState,
    build_outgoing_softprobe_headers,
    create_softprobe_propagator,
    create_softprobe_span_processor,
    extract_trace_headers,
    get_baggage_session_id,
    get_softprobe_context_state,
    inject_trace_headers,
    is_valid_traceparent_header,
    parse_w3c_traceparent,
    wrap_propagator,
)
from softprobe.redaction import default_redact_keys, redact_value
from softprobe.scores import build_score_request
from softprobe.sp_tracestate import (
    LARGE_ENTRY_THRESHOLD,
    MAX_TRACESTATE_ENTRIES,
    SP_REPLAY_SIG_HEADER,
    SP_VENDOR_KEY,
    TRACESTATE_SIZE_TARGET,
    SpTraceState,
    decode_sp_trace_state,
    encode_sp_trace_state,
    extract_sp_vendor_entry,
    is_sp_replay_mode,
    is_sp_trace_state_empty,
    is_valid_w3c_span_id,
    is_valid_w3c_trace_id,
    merge_sp_trace_state,
    upsert_sp_trace_state_header,
)
from softprobe.tools import (
    accumulate_tool_call_deltas,
    finalize_tool_call_deltas,
    normalize_tool_calls,
    normalize_tool_definitions,
    record_tool_calls,
    record_tool_definitions,
    tool_result_event_payload,
)
from softprobe.types import OBSERVATION_TYPES

__all__ = [
    "BAGGAGE_SESSION_KEY",
    "LARGE_ENTRY_THRESHOLD",
    "MAX_TRACESTATE_ENTRIES",
    "OBSERVATION_TYPES",
    "SP_REPLAY_SIG_HEADER",
    "SP_VENDOR_KEY",
    "TRACESTATE_SIZE_TARGET",
    "BaggageSessionSpanProcessor",
    "CallbackHandler",
    "Generation",
    "Observation",
    "OutgoingSoftprobeHeaders",
    "SoftprobeClient",
    "SoftprobeContextState",
    "SpTraceState",
    "accumulate_tool_call_deltas",
    "build_outgoing_softprobe_headers",
    "build_score_request",
    "create_softprobe_propagator",
    "create_softprobe_span_processor",
    "decode_sp_trace_state",
    "default_redact_keys",
    "encode_sp_trace_state",
    "extract_sp_vendor_entry",
    "extract_trace_headers",
    "finalize_tool_call_deltas",
    "get_baggage_session_id",
    "get_softprobe_context_state",
    "inject_trace_headers",
    "is_sp_replay_mode",
    "is_sp_trace_state_empty",
    "is_valid_traceparent_header",
    "is_valid_w3c_span_id",
    "is_valid_w3c_trace_id",
    "merge_sp_trace_state",
    "normalize_tool_calls",
    "normalize_tool_definitions",
    "observe_openai",
    "parse_w3c_traceparent",
    "propagate_attributes",
    "record_tool_calls",
    "record_tool_definitions",
    "redact_value",
    "tool_result_event_payload",
    "upsert_sp_trace_state_header",
    "wrap_propagator",
]


def __getattr__(name: str) -> Any:
    if name == "observe_openai":
        from softprobe.openai import observe_openai

        return observe_openai
    if name == "propagate_attributes":
        from softprobe.propagation import propagate_attributes

        return propagate_attributes
    if name == "CallbackHandler":
        from softprobe.langchain import CallbackHandler

        return CallbackHandler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
