from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_REDACT_KEYS = ("password", "api_key", "authorization", "secret", "token")
MAX_JSON_STRING_DEPTH = 5
CIRCULAR_PLACEHOLDER = "[Circular]"


def default_redact_keys() -> list[str]:
    return list(DEFAULT_REDACT_KEYS)


def redact_value(
    value: Any,
    redact_keys: Sequence[str],
    placeholder: str = "[REDACTED]",
) -> Any:
    key_set = {key.lower() for key in redact_keys}
    try:
        jsonable = _to_jsonable(
            value,
            fail_closed=bool(key_set),
            placeholder=placeholder,
        )
        if not key_set:
            return jsonable
        redacted, _ = _walk(jsonable, key_set, placeholder, json_depth=0)
        return redacted
    except RecursionError:
        return placeholder


def _fallback_dumped_object(
    value: Any,
    seen: set[int],
    *,
    fail_closed: bool,
    placeholder: str,
) -> Any:
    fields: dict[str, Any] = {}
    if hasattr(value, "__dict__"):
        raw_dict = vars(value)
        if isinstance(raw_dict, Mapping):
            for key, item in raw_dict.items():
                key_str = str(key)
                if key_str.startswith("__pydantic_"):
                    continue
                fields[key_str] = _to_jsonable(
                    item,
                    seen,
                    fail_closed=fail_closed,
                    placeholder=placeholder,
                )
    extra = getattr(value, "__pydantic_extra__", None)
    if isinstance(extra, Mapping):
        for key, item in extra.items():
            fields[str(key)] = _to_jsonable(
                item,
                seen,
                fail_closed=fail_closed,
                placeholder=placeholder,
            )
    if fields:
        return fields
    if fail_closed:
        return placeholder
    return str(value)


def _to_jsonable(
    value: Any,
    seen: set[int] | None = None,
    *,
    fail_closed: bool = False,
    placeholder: str = "[REDACTED]",
) -> Any:
    """Coerce LangChain/LangGraph objects (messages, State, ToolMessage) for JSON."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")

    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return CIRCULAR_PLACEHOLDER
    seen.add(obj_id)
    try:
        if isinstance(value, Mapping):
            return {
                str(key): _to_jsonable(
                    nested,
                    seen,
                    fail_closed=fail_closed,
                    placeholder=placeholder,
                )
                for key, nested in value.items()
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            return [
                _to_jsonable(
                    item,
                    seen,
                    fail_closed=fail_closed,
                    placeholder=placeholder,
                )
                for item in value
            ]
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: _to_jsonable(
                    getattr(value, field.name),
                    seen,
                    fail_closed=fail_closed,
                    placeholder=placeholder,
                )
                for field in dataclasses.fields(value)
                if hasattr(value, field.name)
            }
        # LangChain BaseMessage and similar
        if not isinstance(value, type):
            msg_type = getattr(value, "type", None)
            if msg_type is not None and hasattr(value, "content"):
                payload: dict[str, Any] = {
                    "role": str(msg_type),
                    "content": _to_jsonable(
                        getattr(value, "content", None),
                        seen,
                        fail_closed=fail_closed,
                        placeholder=placeholder,
                    ),
                }
                for key in ("name", "tool_call_id", "id"):
                    attr = getattr(value, key, None)
                    if attr is not None:
                        payload[key] = str(attr)
                tool_calls = getattr(value, "tool_calls", None)
                if tool_calls:
                    payload["tool_calls"] = _to_jsonable(
                        tool_calls,
                        seen,
                        fail_closed=fail_closed,
                        placeholder=placeholder,
                    )
                return payload
        if (
            not isinstance(value, type)
            and hasattr(value, "model_dump")
            and callable(value.model_dump)
        ):
            try:
                dumped = value.model_dump(mode="json")
            except RecursionError:
                raise
            except Exception:  # noqa: BLE001
                try:
                    dumped = value.model_dump()
                except RecursionError:
                    raise
                except Exception:  # noqa: BLE001
                    return _fallback_dumped_object(
                        value,
                        seen,
                        fail_closed=fail_closed,
                        placeholder=placeholder,
                    )
            return _to_jsonable(
                dumped,
                seen,
                fail_closed=fail_closed,
                placeholder=placeholder,
            )
        if not isinstance(value, type) and hasattr(value, "dict") and callable(value.dict):
            try:
                dumped = value.dict()
            except RecursionError:
                raise
            except Exception:  # noqa: BLE001
                return _fallback_dumped_object(
                    value,
                    seen,
                    fail_closed=fail_closed,
                    placeholder=placeholder,
                )
            return _to_jsonable(
                dumped,
                seen,
                fail_closed=fail_closed,
                placeholder=placeholder,
            )
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [
                _to_jsonable(
                    item,
                    seen,
                    fail_closed=fail_closed,
                    placeholder=placeholder,
                )
                for item in value
            ]
        return str(value)
    finally:
        seen.discard(obj_id)


def _redact_json_string(
    value: str,
    key_set: set[str],
    placeholder: str,
    json_depth: int,
) -> tuple[str, bool]:
    if not key_set:
        return value, False
    stripped = value.lstrip(" \t\r\n\f\v\ufeff").rstrip()
    if len(stripped) < 2:
        return value, False

    first = stripped[0]
    last = stripped[-1]
    is_object = first == "{" and last == "}"
    is_array = first == "[" and last == "]"
    is_quoted = first == '"' and last == '"'
    if not (is_object or is_array or is_quoted):
        return value, False

    # Lossless fast path 1: array with no object braces, quotes, or escapes
    # cannot contain object keys or nested JSON strings.
    if is_array and "{" not in stripped and '"' not in stripped and "\\" not in stripped:
        return value, False

    # Lossless fast path 2: without backslash escapes (\uXXXX or nested \"),
    # any sensitive key (even shadowed by duplicate keys) must appear literally
    # case-insensitively in the raw text.
    if "\\" not in stripped:
        lowered = stripped.lower()
        if not any(key in lowered for key in key_set):
            return value, False

    if json_depth >= MAX_JSON_STRING_DEPTH:
        return placeholder, True

    has_duplicate_keys = False

    def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal has_duplicate_keys
        result: dict[str, Any] = {}
        for key, val in pairs:
            if key in result:
                has_duplicate_keys = True
            result[key] = val
        return result

    try:
        parsed = json.loads(stripped, object_pairs_hook=_pairs_hook)
    except json.JSONDecodeError:
        return value, False
    except RecursionError:
        return placeholder, True
    except ValueError:
        # Handle Python 3.11+ int_max_str_digits (>4300-digit integer in JSON)
        # without failing open on secrets in the same payload.
        has_duplicate_keys = False
        try:
            parsed = json.loads(
                stripped,
                object_pairs_hook=_pairs_hook,
                parse_int=str,
            )
        except json.JSONDecodeError:
            return value, False
        except (RecursionError, ValueError):
            return placeholder, True

    if isinstance(parsed, str):
        redacted_str, changed = _redact_json_string(
            parsed,
            key_set,
            placeholder,
            json_depth + 1,
        )
        if not changed:
            return value, False
        try:
            return json.dumps(redacted_str, ensure_ascii=False), True
        except RecursionError:
            return placeholder, True

    if not isinstance(parsed, (dict, list)):
        return value, False

    try:
        redacted, changed = _walk(
            parsed,
            key_set,
            placeholder,
            json_depth=json_depth + 1,
        )
        if not changed and not has_duplicate_keys:
            return value, False
        return json.dumps(redacted, separators=(",", ":"), ensure_ascii=False), True
    except RecursionError:
        return placeholder, True


def _walk(
    value: Any,
    key_set: set[str],
    placeholder: str,
    *,
    json_depth: int = 0,
) -> tuple[Any, bool]:
    if isinstance(value, str):
        return _redact_json_string(value, key_set, placeholder, json_depth)
    if isinstance(value, list):
        out_list: list[Any] = []
        any_changed = False
        for item in value:
            redacted_item, changed = _walk(
                item, key_set, placeholder, json_depth=json_depth
            )
            out_list.append(redacted_item)
            if changed:
                any_changed = True
        return out_list, any_changed
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        any_changed = False
        for key, nested in value.items():
            if str(key).lower() in key_set:
                out_dict[key] = placeholder
                any_changed = True
            else:
                redacted_nested, changed = _walk(
                    nested, key_set, placeholder, json_depth=json_depth
                )
                out_dict[key] = redacted_nested
                if changed:
                    any_changed = True
        return out_dict, any_changed
    return value, False


def serialize_captured(
    value: Any | None,
    redact_keys: Sequence[str],
    placeholder: str = "[REDACTED]",
) -> str | None:
    if value is None:
        return None
    redacted = redact_value(value, redact_keys, placeholder=placeholder)
    try:
        return json.dumps(redacted, separators=(",", ":"))
    except RecursionError:
        return json.dumps(placeholder)
