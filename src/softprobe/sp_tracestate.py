"""Codec for the SoftProbe vendor entry (`sp=...`) within a W3C `tracestate` header.

Wire format aligned with `sp-agent-java` (`SpTraceStateCodec.java`, incl. `feat/fulllink`)
and `softprobe-js` (`packages/tracing/src/sp-tracestate.ts`):
  sp=mode:full-replay;tid:<32hex>;rid:<id>;cs:1;sid:<16hex>;sg:<segId>;fl:1;dp:2
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeGuard

SP_VENDOR_KEY = "sp"
SP_REPLAY_SIG_HEADER = "X-SP-Replay-Sig"

MAX_TRACESTATE_ENTRIES = 32
TRACESTATE_SIZE_TARGET = 512
LARGE_ENTRY_THRESHOLD = 128

_W3C_TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_W3C_SPAN_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_ALL_ZEROS_RE = re.compile(r"^0+$")

_KNOWN_SP_KEYS = frozenset({"mode", "tid", "rid", "cs", "sid", "sg", "fl", "dp"})


def is_valid_w3c_trace_id(value: str | None) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and bool(_W3C_TRACE_ID_RE.match(value))
        and not bool(_ALL_ZEROS_RE.match(value))
    )


def is_valid_w3c_span_id(value: str | None) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and bool(_W3C_SPAN_ID_RE.match(value))
        and not bool(_ALL_ZEROS_RE.match(value))
    )


@dataclass
class SpTraceState:
    mode: str | None = None
    tid: str | None = None
    rid: str | None = None
    cs: str | None = None
    sid: str | None = None
    sg: str | None = None
    fl: str | None = None
    dp: str | None = None
    unknown_entries: list[tuple[str, str | None]] = field(default_factory=list)


def is_sp_trace_state_empty(state: SpTraceState | None) -> bool:
    if state is None:
        return True
    return not any(
        (
            state.mode,
            state.tid,
            state.rid,
            state.cs,
            state.sid,
            state.sg,
            state.fl,
            state.dp,
            state.unknown_entries,
        )
    )


def is_sp_replay_mode(state: SpTraceState | None) -> bool:
    return state is not None and state.mode in ("replay", "full-replay")


def _normalize_tracestate_header(
    raw: str | Sequence[str] | None,
) -> str | None:
    if isinstance(raw, str):
        trimmed = raw.strip()
        return trimmed or None
    if isinstance(raw, Sequence):
        parts = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
        return ",".join(parts) if parts else None
    return None


def extract_sp_vendor_entry(
    tracestate: str | Sequence[str] | None,
) -> str | None:
    """Extract the value portion after `sp=` from a W3C tracestate header."""
    joined = _normalize_tracestate_header(tracestate)
    if not joined:
        return None
    prefix = f"{SP_VENDOR_KEY}="
    for raw_part in joined.split(","):
        entry = raw_part.strip()
        if entry.startswith(prefix):
            value = entry[len(prefix) :].strip()
            return value or None
    return None


def decode_sp_trace_state(vendor_value: str | None) -> SpTraceState:
    """Decode the vendor value after `sp=` into an SpTraceState.

    Unknown sub-keys are preserved in first-seen order (duplicate unknown keys keep
    their last value); valueless flag entries and unknown empty-value entries are
    preserved verbatim. Empty values on known keys are ignored.
    """
    state = SpTraceState()
    if not vendor_value:
        return state

    unknown_index: dict[str, int] = {}

    def record_unknown(key: str, val: str | None) -> None:
        map_key = f"__raw__:{key}" if val is None else key
        existing_idx = unknown_index.get(map_key)
        if existing_idx is not None:
            state.unknown_entries[existing_idx] = (key, val)
        else:
            unknown_index[map_key] = len(state.unknown_entries)
            state.unknown_entries.append((key, val))

    for raw_entry in vendor_value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        colon_idx = entry.find(":")
        if colon_idx <= 0:
            # Preserve valueless flags (e.g. `xflag`) and leading-colon segments verbatim.
            record_unknown(entry, None)
            continue
        key = entry[:colon_idx].strip()
        value = entry[colon_idx + 1 :].strip()
        if not key:
            record_unknown(entry, None)
            continue
        if not value:
            if key not in _KNOWN_SP_KEYS:
                record_unknown(key, "")
            continue

        if key == "mode":
            state.mode = value
        elif key == "tid":
            state.tid = value
        elif key == "rid":
            state.rid = value
        elif key == "cs":
            state.cs = value
        elif key == "sid":
            state.sid = value
        elif key == "sg":
            state.sg = value
        elif key == "fl":
            state.fl = value
        elif key == "dp":
            state.dp = value
        else:
            record_unknown(key, value)

    return state


def encode_sp_trace_state(state: SpTraceState | None) -> str:
    """Encode an SpTraceState into the vendor value (without `sp=`)."""
    if state is None or is_sp_trace_state_empty(state):
        return ""

    parts: list[str] = []
    for k, v in (
        ("mode", state.mode),
        ("tid", state.tid),
        ("rid", state.rid),
        ("cs", state.cs),
        ("sid", state.sid),
        ("sg", state.sg),
        ("fl", state.fl),
        ("dp", state.dp),
    ):
        if v:
            parts.append(f"{k}:{v}")

    for k, v in state.unknown_entries:
        if not k:
            continue
        if v is None:
            parts.append(k)
        else:
            parts.append(f"{k}:{v}")

    return ";".join(parts)


def merge_sp_trace_state(
    existing: SpTraceState | None,
    *,
    tid: str | None = None,
    sid: str | None = None,
    overwrite_tid: bool = False,
) -> SpTraceState:
    """Merge `tid` and/or `sid` updates onto an existing SpTraceState.

    Preserves `mode`, `rid`, `cs`, `sg`, `fl`, `dp`, and all unknown sub-keys.
    Preserves existing `tid` (e.g., replay recorded traceId) unless `overwrite_tid=True`.
    """
    if existing is not None:
        nxt = SpTraceState(
            mode=existing.mode,
            tid=existing.tid,
            rid=existing.rid,
            cs=existing.cs,
            sid=existing.sid,
            sg=existing.sg,
            fl=existing.fl,
            dp=existing.dp,
            unknown_entries=list(existing.unknown_entries),
        )
    else:
        nxt = SpTraceState()

    if tid and (overwrite_tid or not nxt.tid):
        nxt.tid = tid
    if sid:
        nxt.sid = sid
    return nxt


def _split_foreign_entries(
    existing_tracestate: str | Sequence[str] | None,
) -> list[str]:
    joined = _normalize_tracestate_header(existing_tracestate)
    if not joined:
        return []
    prefix = f"{SP_VENDOR_KEY}="
    foreign: list[str] = []
    for raw_part in joined.split(","):
        entry = raw_part.strip()
        if not entry or entry.startswith(prefix):
            continue
        foreign.append(entry)
    return foreign


def _joined_length(sp_entry: str, foreign: Sequence[str]) -> int:
    total = len(sp_entry)
    for entry in foreign:
        # +1 for the comma separator
        total += 1 + len(entry)
    return total


def _remove_last_longer_than(entries: list[str], threshold: int) -> bool:
    for i in range(len(entries) - 1, -1, -1):
        if len(entries[i]) > threshold:
            del entries[i]
            return True
    return False


def upsert_sp_trace_state_header(
    existing_tracestate: str | Sequence[str] | None,
    sp_value: str,
) -> str:
    """Insert or replace the `sp=...` vendor entry in a W3C `tracestate` header.

    Places `sp=...` FIRST per W3C §3.5, enforces max 32 entries (§3.3.1.2) and
    512-char target (§3.3.1.5, dropping >128-char foreign entries first, then tail
    foreign entries). NEVER drops `sp=`.
    """
    trimmed_value = sp_value.strip()
    foreign = _split_foreign_entries(existing_tracestate)
    if not trimmed_value:
        return ",".join(foreign)

    sp_entry = f"{SP_VENDOR_KEY}={trimmed_value}"

    while len(foreign) + 1 > MAX_TRACESTATE_ENTRIES:
        foreign.pop()
    while (
        _joined_length(sp_entry, foreign) > TRACESTATE_SIZE_TARGET
        and _remove_last_longer_than(foreign, LARGE_ENTRY_THRESHOLD)
    ):
        pass
    while _joined_length(sp_entry, foreign) > TRACESTATE_SIZE_TARGET and foreign:
        foreign.pop()

    if foreign:
        return f"{sp_entry},{','.join(foreign)}"
    return sp_entry
