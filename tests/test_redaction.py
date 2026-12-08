from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from softprobe.attributes import apply_metadata
from softprobe.client import SoftprobeClient
from softprobe.normalize import normalize_readable_spans
from softprobe.redaction import (
    CIRCULAR_PLACEHOLDER,
    MAX_JSON_STRING_DEPTH,
    default_redact_keys,
    redact_value,
    serialize_captured,
)
from softprobe.types import Attributes, ScoreRequest, ScoreTransport


class _MemoryScoreTransport(ScoreTransport):
    def create_score(self, request: ScoreRequest) -> None:
        return None


def test_redact_json_object_string() -> None:
    raw = '{"api_key": "sk-py-lc-secret", "order_id": "ord-1"}'
    redacted = redact_value(raw, default_redact_keys())
    assert isinstance(redacted, str)
    assert "sk-py-lc-secret" not in redacted
    assert json.loads(redacted) == {"api_key": "[REDACTED]", "order_id": "ord-1"}


def test_redact_json_string_with_whitespace_and_case_insensitive_keys() -> None:
    raw = '  \n{"API_KEY": "sk-upper", "Authorization": "Bearer abc", "count": 3}\t '
    redacted = redact_value(raw, default_redact_keys())
    assert isinstance(redacted, str)
    assert "sk-upper" not in redacted
    assert "Bearer abc" not in redacted
    assert json.loads(redacted) == {
        "API_KEY": "[REDACTED]",
        "Authorization": "[REDACTED]",
        "count": 3,
    }


def test_redact_json_array_of_dicts_string() -> None:
    raw = '[{"token": "tok-1", "id": 1}, {"nested": {"password": "pw-2"}, "id": 2}]'
    redacted = redact_value(raw, default_redact_keys())
    assert isinstance(redacted, str)
    assert "tok-1" not in redacted
    assert "pw-2" not in redacted
    assert json.loads(redacted) == [
        {"token": "[REDACTED]", "id": 1},
        {"nested": {"password": "[REDACTED]"}, "id": 2},
    ]


def test_redact_nested_json_strings() -> None:
    inner = json.dumps({"secret": "inner-secret", "order_id": "ord-9"})
    outer = json.dumps({"payload": inner, "api_key": "outer-secret"})
    redacted = redact_value(outer, default_redact_keys())
    assert isinstance(redacted, str)
    assert "inner-secret" not in redacted
    assert "outer-secret" not in redacted
    outer_parsed = json.loads(redacted)
    assert outer_parsed["api_key"] == "[REDACTED]"
    assert json.loads(outer_parsed["payload"]) == {
        "secret": "[REDACTED]",
        "order_id": "ord-9",
    }


def test_redact_json_string_inside_dict_and_list() -> None:
    payload = {
        "tool_calls": [
            {
                "id": "call_1",
                "name": "refund_check",
                "arguments": '{"api_key": "sk-arg-secret", "order_id": "ord-7"}',
            }
        ],
        "safe": "hello",
    }
    redacted = redact_value(payload, default_redact_keys())
    assert "sk-arg-secret" not in json.dumps(redacted)
    args = redacted["tool_calls"][0]["arguments"]
    assert isinstance(args, str)
    assert json.loads(args) == {"api_key": "[REDACTED]", "order_id": "ord-7"}
    assert redacted["safe"] == "hello"


def test_redact_preserves_malformed_json_plain_and_non_sensitive_strings() -> None:
    keys = default_redact_keys()
    pretty_non_sensitive = '{\n  "order_id": "ord-1",\n  "items": [\n    1,\n    2,\n    3\n  ]\n}'
    unchanged_cases = [
        '{"api_key": "sk-1", broken',
        '{"api_key": }',
        "[1, 2, ",
        "{not valid json}",
        "[INFO] api_key check completed",
        "plain prose mentioning api_key=sk-1",
        '"quoted prose mentioning api_key=sk-1"',
        "2+2",
        "",
        "   ",
        "{}",
        "[]",
        "[1, 2, 3, true]",
        '{"order_id": "ord-1", "count": 2}',
        '[{"id": 1}, {"id": 2}]',
        pretty_non_sensitive,
        json.dumps('{"order_id": "ord-1"}'),
    ]
    for sample in unchanged_cases:
        assert redact_value(sample, keys) == sample


def test_redact_duplicate_keys_in_json_string_does_not_leak_earlier_value() -> None:
    raw = '{"api_key": "leaked-first", "api_key": "[REDACTED]"}'
    redacted = redact_value(raw, default_redact_keys())
    assert isinstance(redacted, str)
    assert "leaked-first" not in redacted
    assert json.loads(redacted) == {"api_key": "[REDACTED]"}


def test_redact_duplicate_non_sensitive_keys_shadowing_secrets() -> None:
    keys = default_redact_keys()

    shadowed_dict = '{"payload": {"password": "LEAKED-PASSWORD"}, "payload": "safe"}'
    redacted_dict = redact_value(shadowed_dict, keys)
    assert isinstance(redacted_dict, str)
    assert "LEAKED-PASSWORD" not in redacted_dict
    assert json.loads(redacted_dict) == {"payload": "safe"}

    shadowed_json_str = '{"a": "{\\"api_key\\": \\"sk-shadow-secret\\"}", "a": "ok"}'
    redacted_str = redact_value(shadowed_json_str, keys)
    assert isinstance(redacted_str, str)
    assert "sk-shadow-secret" not in redacted_str
    assert json.loads(redacted_str) == {"a": "ok"}

    shadowed_nested = '{"outer": {"x": {"token": "tok-nested-shadow"}, "x": 1}}'
    redacted_nested = redact_value(shadowed_nested, keys)
    assert isinstance(redacted_nested, str)
    assert "tok-nested-shadow" not in redacted_nested
    assert json.loads(redacted_nested) == {"outer": {"x": 1}}


def test_redact_double_and_triple_encoded_json_strings() -> None:
    keys = default_redact_keys()

    double_encoded = json.dumps(json.dumps({"api_key": "sk-double-secret", "order_id": "ord-1"}))
    redacted = redact_value(double_encoded, keys)
    assert isinstance(redacted, str)
    assert "sk-double-secret" not in redacted
    assert json.loads(json.loads(redacted)) == {"api_key": "[REDACTED]", "order_id": "ord-1"}

    double_array = json.dumps(json.dumps([{"token": "tok-double-arr", "id": 7}]))
    redacted_arr = redact_value(double_array, keys)
    assert isinstance(redacted_arr, str)
    assert "tok-double-arr" not in redacted_arr
    assert json.loads(json.loads(redacted_arr)) == [{"token": "[REDACTED]", "id": 7}]

    triple_encoded = json.dumps(json.dumps(json.dumps({"secret": "s-triple", "ok": True})))
    redacted_triple = redact_value(triple_encoded, keys)
    assert isinstance(redacted_triple, str)
    assert "s-triple" not in redacted_triple
    assert json.loads(json.loads(json.loads(redacted_triple))) == {
        "secret": "[REDACTED]",
        "ok": True,
    }


def test_redact_utf8_bom_and_unicode_escaped_keys() -> None:
    keys = default_redact_keys()

    bom_secret = '\ufeff{"api_key": "sk-bom-secret", "order_id": "ord-1"}'
    redacted_bom = redact_value(bom_secret, keys)
    assert isinstance(redacted_bom, str)
    assert "sk-bom-secret" not in redacted_bom
    assert json.loads(redacted_bom) == {"api_key": "[REDACTED]", "order_id": "ord-1"}

    ws_bom_secret = '  \ufeff{"token": "tok-ws-bom"}'
    redacted_ws_bom = redact_value(ws_bom_secret, keys)
    assert "tok-ws-bom" not in redacted_ws_bom
    assert json.loads(redacted_ws_bom) == {"token": "[REDACTED]"}

    interleaved_bom = '\ufeff  \ufeff{"api_key":"sk-interleaved-bom"}'
    redacted_interleaved = redact_value(interleaved_bom, keys)
    assert "sk-interleaved-bom" not in redacted_interleaved
    assert json.loads(redacted_interleaved) == {"api_key": "[REDACTED]"}

    tab_interleaved_bom = ' \t\ufeff\n \ufeff{"token":"tok-tab-bom"}  '
    redacted_tab_bom = redact_value(tab_interleaved_bom, keys)
    assert "tok-tab-bom" not in redacted_tab_bom
    assert json.loads(redacted_tab_bom) == {"token": "[REDACTED]"}

    bom_double = "\ufeff" + json.dumps(json.dumps({"password": "pw-bom-double"}))
    redacted_bom_double = redact_value(bom_double, keys)
    assert "pw-bom-double" not in redacted_bom_double
    assert json.loads(json.loads(redacted_bom_double)) == {"password": "[REDACTED]"}

    bom_non_sensitive = '\ufeff{"order_id": "ord-1"}'
    assert redact_value(bom_non_sensitive, keys) == bom_non_sensitive

    unicode_key = '{"\\u0061pi_key": "sk-unicode-secret", "order_id": "ord-1"}'
    redacted_uni = redact_value(unicode_key, keys)
    assert isinstance(redacted_uni, str)
    assert "sk-unicode-secret" not in redacted_uni
    assert json.loads(redacted_uni) == {"api_key": "[REDACTED]", "order_id": "ord-1"}

    unicode_shadowed = '{"payload": {"\\u0070assword": "pw-uni-shadow"}, "payload": "safe"}'
    redacted_uni_shadow = redact_value(unicode_shadowed, keys)
    assert "pw-uni-shadow" not in redacted_uni_shadow
    assert json.loads(redacted_uni_shadow) == {"payload": "safe"}


def test_redact_large_integer_over_4300_digits_in_json_string() -> None:
    keys = default_redact_keys()
    huge_digits = "9" * 5000

    with_secret = f'{{"big": {huge_digits}, "api_key": "sk-huge-int-secret"}}'
    redacted = redact_value(with_secret, keys)
    assert isinstance(redacted, str)
    assert "sk-huge-int-secret" not in redacted
    parsed = json.loads(redacted, parse_int=str)
    assert parsed == {"big": huge_digits, "api_key": "[REDACTED]"}

    without_secret = f'{{"big": {huge_digits}, "note": "mentions api_key word only"}}'
    assert redact_value(without_secret, keys) == without_secret


def test_redact_circular_references_and_shared_dag() -> None:
    keys = default_redact_keys()

    cyclic_dict: dict[str, Any] = {"api_key": "sk-cyc-dict", "name": "node"}
    cyclic_dict["self"] = cyclic_dict
    redacted_dict = redact_value(cyclic_dict, keys)
    assert redacted_dict == {
        "api_key": "[REDACTED]",
        "name": "node",
        "self": CIRCULAR_PLACEHOLDER,
    }
    serialized = serialize_captured(cyclic_dict, keys)
    assert serialized is not None
    assert "sk-cyc-dict" not in serialized
    assert CIRCULAR_PLACEHOLDER in serialized

    cyclic_list: list[Any] = [{"token": "tok-cyc-list"}]
    cyclic_list.append(cyclic_list)
    redacted_list = redact_value(cyclic_list, keys)
    assert redacted_list == [{"token": "[REDACTED]"}, CIRCULAR_PLACEHOLDER]

    # Shared non-cyclic references (DAG) must NOT be falsely marked as circular.
    shared = {"password": "pw-shared", "id": 1}
    dag = {"first": shared, "second": shared}
    assert redact_value(dag, keys) == {
        "first": {"password": "[REDACTED]", "id": 1},
        "second": {"password": "[REDACTED]", "id": 1},
    }


def test_redact_deep_recursion_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = default_redact_keys()

    # Deeply nested JSON string triggers RecursionError during json.loads -> fail closed.
    deep_json = '{"a":' * 1500 + '{"api_key":"sk-deep-json-secret"}' + "}" * 1500
    result = redact_value(deep_json, keys)
    assert result == "[REDACTED]"
    assert "sk-deep-json-secret" not in str(result)

    # Simulate RecursionError during json.dumps inside _redact_json_string -> fail closed.
    def _boom_dumps(*args: Any, **kwargs: Any) -> str:
        raise RecursionError("simulated dumps recursion")

    with monkeypatch.context() as ctx:
        ctx.setattr(json, "dumps", _boom_dumps)
        res_dumps = redact_value('{"api_key": "sk-dumps-rec"}', keys)
        assert res_dumps == "[REDACTED]"

    # Deeply nested Python dict -> redact_value / serialize_captured fail closed.
    deep_dict: dict[str, Any] = {"secret": "deep-py-secret"}
    for _ in range(1500):
        deep_dict = {"wrap": deep_dict}
    assert redact_value(deep_dict, keys) == "[REDACTED]"
    serialized = serialize_captured(deep_dict, keys)
    assert serialized == '"[REDACTED]"'


def test_redact_deep_recursion_in_model_dump_and_dict_objects_fails_closed() -> None:
    from pydantic import BaseModel

    keys = default_redact_keys()

    def _make_deep_payload(secret: str, depth: int = 1200) -> dict[str, Any]:
        payload: dict[str, Any] = {"api_key": secret}
        for _ in range(depth):
            payload = {"wrap": payload}
        return payload

    # Real Pydantic BaseModel wrapping deeply nested dict with secret.
    class DeepModel(BaseModel):
        data: Any

    pydantic_obj = DeepModel.model_construct(data=_make_deep_payload("sk-pydantic-deep-leak"))
    pydantic_redacted = redact_value(pydantic_obj, keys)
    assert pydantic_redacted == "[REDACTED]"
    assert "sk-pydantic-deep-leak" not in str(pydantic_redacted)
    assert serialize_captured(pydantic_obj, keys) == '"[REDACTED]"'

    # Custom .model_dump() object whose str() would leak if RecursionError fell back to str(value).
    class ModelDumpWrapper:
        def __init__(self, data: dict[str, Any], *, raise_in_dump: bool = False) -> None:
            self._data = data
            self._raise_in_dump = raise_in_dump

        def model_dump(self, mode: str | None = None) -> dict[str, Any]:
            if self._raise_in_dump:
                raise RecursionError("dump recursion")
            if mode == "json":
                raise TypeError("mode not supported")
            return self._data

        def __str__(self) -> str:
            return "ModelDumpWrapper(api_key='sk-pydantic-deep-leak')"

    for wrapper in (
        ModelDumpWrapper(_make_deep_payload("sk-pydantic-deep-leak"), raise_in_dump=False),
        ModelDumpWrapper({}, raise_in_dump=True),
    ):
        redacted = redact_value(wrapper, keys)
        assert redacted == "[REDACTED]"
        assert "sk-pydantic-deep-leak" not in str(redacted)

    # Custom .dict() object wrapping deeply nested dict or raising RecursionError in .dict().
    class DictWrapper:
        def __init__(self, data: dict[str, Any], *, raise_in_dict: bool = False) -> None:
            self._data = data
            self._raise_in_dict = raise_in_dict

        def dict(self) -> dict[str, Any]:
            if self._raise_in_dict:
                raise RecursionError("dict recursion")
            return self._data

        def __str__(self) -> str:
            return "DictWrapper(api_key='sk-dict-deep-leak')"

    for dict_wrapper in (
        DictWrapper(_make_deep_payload("sk-dict-deep-leak"), raise_in_dict=False),
        DictWrapper({}, raise_in_dict=True),
    ):
        redacted_dict_obj = redact_value(dict_wrapper, keys)
        assert redacted_dict_obj == "[REDACTED]"
        assert "sk-dict-deep-leak" not in str(redacted_dict_obj)

    # Non-callable model_dump attribute falls through safely without raising.
    class NonCallableModelDump:
        model_dump = "not-a-method"

        def __str__(self) -> str:
            return "safe-plain-object"

    assert redact_value(NonCallableModelDump(), keys) == "safe-plain-object"

    # BaseMessage-shaped class object must not enter the instance BaseMessage branch.
    class MessageLikeClass:
        type = "human"
        content = "class-level-content"

    assert isinstance(redact_value(MessageLikeClass, keys), str)


def test_redact_pydantic_v2_circular_and_value_error_model_dump_does_not_leak() -> None:
    from pydantic import BaseModel, ConfigDict

    keys = default_redact_keys()

    # Typed circular BaseModel: Pydantic v2 raises ValueError in model_dump(), must NOT fall back to str().
    class TypedNode(BaseModel):
        model_config = ConfigDict(extra="allow")
        api_key: str
        child: TypedNode | None = None

    TypedNode.model_rebuild(_types_namespace={"TypedNode": TypedNode})
    circular_node = TypedNode.model_validate(
        {
            "api_key": "sk-typed-circular-secret",
            "extra_token": "extra-ok",
            "token": "tok-extra-secret",
        }
    )
    circular_node.child = circular_node

    redacted_circ = redact_value(circular_node, keys)
    dumped_circ = json.dumps(redacted_circ)
    assert "sk-typed-circular-secret" not in dumped_circ
    assert "tok-extra-secret" not in dumped_circ
    assert redacted_circ["api_key"] == "[REDACTED]"
    assert redacted_circ["token"] == "[REDACTED]"
    assert redacted_circ["child"] == CIRCULAR_PLACEHOLDER
    assert redacted_circ["extra_token"] == "extra-ok"

    # Depth-300 typed BaseModel: pydantic-core raises ValueError, must NOT leak secrets.
    deep_node = TypedNode(api_key="sk-depth-300-leaf-secret")
    for idx in range(300):
        deep_node = TypedNode(api_key=f"sk-depth-300-level-{idx}", child=deep_node)
    redacted_deep = redact_value(deep_node, keys)
    dumped_deep = json.dumps(redacted_deep)
    assert "sk-depth-300-leaf-secret" not in dumped_deep
    assert "sk-depth-300-level-" not in dumped_deep
    assert "[REDACTED]" in dumped_deep

    # Custom object with __dict__ whose model_dump() / dict() raises ValueError -> extracts & redacts fields.
    class FailingModelDumpWithDict:
        def __init__(self) -> None:
            self.api_key = "sk-failing-dump-dict-secret"
            self.order_id = "ord-77"

        def model_dump(self, mode: str | None = None) -> dict[str, Any]:
            raise ValueError("dump failed")

        def __str__(self) -> str:
            return f"FailingModelDumpWithDict(api_key={self.api_key!r})"

    redacted_failing_dump = redact_value(FailingModelDumpWithDict(), keys)
    assert "sk-failing-dump-dict-secret" not in json.dumps(redacted_failing_dump)
    assert redacted_failing_dump == {"api_key": "[REDACTED]", "order_id": "ord-77"}

    class FailingDictMethodWithDict:
        def __init__(self) -> None:
            self.password = "pw-failing-dict-method"
            self.safe = "yes"

        def dict(self) -> dict[str, Any]:
            raise ValueError("dict failed")

        def __str__(self) -> str:
            return f"FailingDictMethodWithDict(password={self.password!r})"

    redacted_failing_dict = redact_value(FailingDictMethodWithDict(), keys)
    assert "pw-failing-dict-method" not in json.dumps(redacted_failing_dict)
    assert redacted_failing_dict == {"password": "[REDACTED]", "safe": "yes"}

    # __slots__-only objects whose model_dump() / dict() raises ValueError -> fail closed to placeholder.
    class SlottedFailingModelDump:
        __slots__ = ("api_key",)

        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def model_dump(self, mode: str | None = None) -> dict[str, Any]:
            raise ValueError("slotted dump failed")

        def __str__(self) -> str:
            return f"SlottedFailingModelDump(api_key={self.api_key!r})"

    slotted_dump_res = redact_value(SlottedFailingModelDump("sk-slotted-dump-secret"), keys)
    assert slotted_dump_res == "[REDACTED]"
    assert "sk-slotted-dump-secret" not in str(slotted_dump_res)

    class SlottedFailingDict:
        __slots__ = ("secret",)

        def __init__(self, secret: str) -> None:
            self.secret = secret

        def dict(self) -> dict[str, Any]:
            raise ValueError("slotted dict failed")

        def __str__(self) -> str:
            return f"SlottedFailingDict(secret={self.secret!r})"

    slotted_dict_res = redact_value(SlottedFailingDict("s-slotted-dict-secret"), keys)
    assert slotted_dict_res == "[REDACTED]"
    assert "s-slotted-dict-secret" not in str(slotted_dict_res)


def test_redact_dataclass_bytearray_and_frozenset() -> None:
    keys = default_redact_keys()

    @dataclasses.dataclass
    class ToolPayload:
        type: str
        content: str
        api_key: str
        next_node: ToolPayload | None = None

    node = ToolPayload(
        type="event",
        content='{"token": "tok-dc-json", "ok": true}',
        api_key="sk-dc-secret",
    )
    node.next_node = node

    redacted_dc = redact_value(node, keys)
    assert "sk-dc-secret" not in json.dumps(redacted_dc)
    assert "tok-dc-json" not in json.dumps(redacted_dc)
    assert redacted_dc["api_key"] == "[REDACTED]"
    assert json.loads(redacted_dc["content"]) == {"token": "[REDACTED]", "ok": True}
    assert redacted_dc["next_node"] == CIRCULAR_PLACEHOLDER
    # Passing dataclass type itself must not crash.
    assert isinstance(redact_value(ToolPayload, keys), str)

    ba = bytearray(b'{"secret": "ba-secret", "ok": true}')
    redacted_ba = redact_value(ba, keys)
    assert isinstance(redacted_ba, str)
    assert "ba-secret" not in redacted_ba
    assert json.loads(redacted_ba) == {"secret": "[REDACTED]", "ok": True}

    fs = frozenset(['{"token": "fs-secret", "ok": true}'])
    redacted_fs = redact_value(fs, keys)
    assert isinstance(redacted_fs, list)
    assert len(redacted_fs) == 1
    assert "fs-secret" not in redacted_fs[0]
    assert json.loads(redacted_fs[0]) == {"token": "[REDACTED]", "ok": True}


def test_redact_json_string_depth_limit_is_safe() -> None:
    keys = default_redact_keys()

    # At exact MAX_JSON_STRING_DEPTH layers of JSON-in-JSON strings, secret is redacted cleanly.
    at_limit = json.dumps({"api_key": "at-limit-secret", "keep": True})
    for _ in range(MAX_JSON_STRING_DEPTH - 1):
        at_limit = json.dumps({"wrap": at_limit})
    redacted_at_limit = redact_value(at_limit, keys)
    assert "at-limit-secret" not in redacted_at_limit
    assert "[REDACTED]" in redacted_at_limit
    assert "keep" in redacted_at_limit

    # Beyond MAX_JSON_STRING_DEPTH layers, potentially sensitive JSON strings fail closed
    # instead of leaking raw unredacted secrets.
    over_limit = json.dumps({"api_key": "over-limit-secret"})
    for _ in range(MAX_JSON_STRING_DEPTH):
        over_limit = json.dumps({"wrap": over_limit})
    result = redact_value(over_limit, keys)
    assert "over-limit-secret" not in result
    assert "[REDACTED]" in result

    # Clearly non-sensitive JSON / plain text beyond MAX_JSON_STRING_DEPTH is preserved verbatim.
    over_limit_safe = json.dumps({"order_id": "ord-safe"})
    for _ in range(MAX_JSON_STRING_DEPTH):
        over_limit_safe = json.dumps({"wrap": over_limit_safe})
    assert redact_value(over_limit_safe, keys) == over_limit_safe


def test_redact_empty_keys_and_custom_placeholder() -> None:
    raw = '{"api_key": "sk-secret", "order_id": "ord-1"}'
    assert redact_value(raw, []) == raw
    custom = redact_value(raw, ["api_key"], placeholder="***")
    assert isinstance(custom, str)
    assert json.loads(custom) == {"api_key": "***", "order_id": "ord-1"}


def test_redact_bytes_json_payload() -> None:
    raw = b'{"token": "tok-bytes", "ok": true}'
    redacted = redact_value(raw, default_redact_keys())
    assert isinstance(redacted, str)
    assert "tok-bytes" not in redacted
    assert json.loads(redacted) == {"token": "[REDACTED]", "ok": True}


def test_apply_metadata_redacts_sensitive_keys_json_strings_and_nested_dicts() -> None:
    attrs: Attributes = {}
    apply_metadata(
        attrs,
        {
            "api_key": "sk-meta-direct",
            "Password": "pw-meta-direct",
            "token": 123456,
            "payload": '{"secret": "s-meta-json", "order_id": "ord-5"}',
            "configurable": {"thread_id": "t-1", "authorization": "Bearer meta-jwt"},
            "feature": "refund",
            "retries": 2,
            "enabled": True,
            "ignored": None,
        },
        redact_keys=default_redact_keys(),
    )
    assert attrs["sp.metadata.api_key"] == "[REDACTED]"
    assert attrs["sp.metadata.Password"] == "[REDACTED]"
    assert attrs["sp.metadata.token"] == "[REDACTED]"
    assert isinstance(attrs["sp.metadata.payload"], str)
    assert "s-meta-json" not in attrs["sp.metadata.payload"]
    assert json.loads(attrs["sp.metadata.payload"]) == {
        "secret": "[REDACTED]",
        "order_id": "ord-5",
    }
    assert isinstance(attrs["sp.metadata.configurable"], str)
    assert "Bearer meta-jwt" not in attrs["sp.metadata.configurable"]
    assert json.loads(attrs["sp.metadata.configurable"]) == {
        "thread_id": "t-1",
        "authorization": "[REDACTED]",
    }
    assert attrs["sp.metadata.feature"] == "refund"
    assert attrs["sp.metadata.retries"] == 2
    assert attrs["sp.metadata.enabled"] is True
    assert "sp.metadata.ignored" not in attrs

    # Backward-compatible default (no redact_keys passed directly).
    plain_attrs: Attributes = {}
    apply_metadata(plain_attrs, {"k": "v"})
    assert plain_attrs["sp.metadata.k"] == "v"


def test_softprobe_client_redacts_json_strings_across_spans_and_events() -> None:
    exporter = InMemorySpanExporter()
    client = SoftprobeClient(
        ingestion_key="test-key",
        base_url="http://127.0.0.1:8091",
        otlp_endpoint="http://127.0.0.1:8091/v1/traces",
        span_exporter=exporter,
        score_transport=_MemoryScoreTransport(),
        use_simple_processor=True,
    )
    tool = client.start_tool(
        name="refund_tool",
        tool_name="refund_tool",
        input='{"api_key": "sk-client-secret", "order_id": "ord-42"}',
        metadata={
            "api_key": "sk-meta-span-secret",
            "ctx": '{"token": "tok-meta-json-secret", "env": "prod"}',
        },
    )
    tool.add_content_event(
        "gen_ai.tool.message",
        {
            "role": "tool",
            "name": "refund_tool",
            "content": '{"token": "tok-evt-secret", "ok": true}',
        },
    )
    tool.end(output='{"secret": "out-secret", "status": "ok"}')
    client.force_flush()

    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    dumped = json.dumps(spans)
    for leaked in (
        "sk-client-secret",
        "sk-meta-span-secret",
        "tok-meta-json-secret",
        "tok-evt-secret",
        "out-secret",
    ):
        assert leaked not in dumped

    attrs = spans[0]["attributes"]
    assert attrs["sp.metadata.api_key"] == "[REDACTED]"
    assert json.loads(attrs["sp.metadata.ctx"]) == {"token": "[REDACTED]", "env": "prod"}
    assert json.loads(json.loads(attrs["sp.input"])) == {
        "api_key": "[REDACTED]",
        "order_id": "ord-42",
    }
    assert json.loads(json.loads(attrs["sp.output"])) == {
        "secret": "[REDACTED]",
        "status": "ok",
    }
    serialized = serialize_captured('{"password": "pw-1", "x": 1}', default_redact_keys())
    assert serialized is not None
    assert "pw-1" not in serialized
    assert json.loads(json.loads(serialized)) == {"password": "[REDACTED]", "x": 1}
    client.shutdown()
