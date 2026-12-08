from __future__ import annotations

import json
from types import SimpleNamespace
from uuid import uuid4

from langchain_core.callbacks.manager import CallbackManager
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, Generation, LLMResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from softprobe import inject_trace_headers
from softprobe.client import SoftprobeClient
from softprobe.identity import resolve_run_identity
from softprobe.langchain import CallbackHandler, _extract_usage
from softprobe.langchain_instrument import (
    auto_instrument_from_env,
    instrument,
    is_instrumented,
    uninstrument,
)
from softprobe.normalize import normalize_readable_spans
from softprobe.types import ScoreRequest, ScoreTransport


class MemoryScoreTransport(ScoreTransport):
    def create_score(self, request: ScoreRequest) -> None:
        return None


def make_client() -> tuple[SoftprobeClient, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    client = SoftprobeClient(
        ingestion_key="test-key",
        base_url="http://127.0.0.1:8091",
        otlp_endpoint="http://127.0.0.1:8091/v1/traces",
        span_exporter=exporter,
        score_transport=MemoryScoreTransport(),
        use_simple_processor=True,
    )
    return client, exporter


def test_langchain_chain_tool_generation_parenting() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(
        softprobe_client=client,
        session_id="sess-lc",
        user_id="user-lc",
        tags=["langchain"],
        metadata={"feature": "math"},
    )

    chain_id = uuid4()
    tool_id = uuid4()
    llm_id = uuid4()

    handler.on_chain_start(
        {"name": "agent", "id": ["agent"]},
        {"input": "2+2"},
        run_id=chain_id,
        name="agent",
    )
    handler.on_tool_start(
        {"name": "calculator"},
        "2+2",
        run_id=tool_id,
        parent_run_id=chain_id,
        name="calculator",
        metadata={"tool_call_id": "call_calc_1"},
    )
    handler.on_tool_end("4", run_id=tool_id)
    handler.on_chat_model_start(
        {"id": ["ChatOpenAI"], "kwargs": {"model": "gpt-4o-mini"}},
        [[HumanMessage(content="summarize")]],
        run_id=llm_id,
        parent_run_id=chain_id,
        name="ChatOpenAI",
        invocation_params={
            "temperature": 0,
            "model": "gpt-4o-mini",
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "calculator", "parameters": {"type": "object"}},
                }
            ],
        },
        metadata={"ls_model_name": "gpt-4o-mini"},
    )
    handler.on_llm_new_token("ok", run_id=llm_id)
    handler.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="4"))]],
            llm_output={"token_usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}},
        ),
        run_id=llm_id,
    )
    handler.on_chain_end({"output": "4"}, run_id=chain_id)

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    by_name = {span["name"]: span for span in spans}
    assert by_name["calculator"]["parent_name"] == "agent"
    assert by_name["ChatOpenAI"]["parent_name"] == "agent"
    assert by_name["ChatOpenAI"]["observation_type"] == "generation"
    assert by_name["calculator"]["observation_type"] == "tool"
    assert by_name["calculator"]["attributes"]["gen_ai.tool.name"] == "calculator"
    assert by_name["calculator"]["attributes"]["gen_ai.tool.call.id"] == "call_calc_1"
    assert by_name["ChatOpenAI"]["attributes"]["sp.tool.available_names"] == ["calculator"]
    assert by_name["agent"]["attributes"].get("sp.session.id") == "sess-lc"
    assert by_name["agent"]["attributes"].get("sp.metadata.feature") == "math"
    event_names = {e["name"] for e in by_name["calculator"]["events"]}
    assert "gen_ai.tool.message" in event_names
    assert handler.last_trace_id
    client.shutdown()


def test_tool_span_is_active_context_for_outbound_headers() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client, session_id="sess-tool-prop")

    chain_id = uuid4()
    tool_id = uuid4()

    handler.on_chain_start(
        {"name": "agent", "id": ["agent"]},
        {"input": "search"},
        run_id=chain_id,
        name="agent",
    )
    handler.on_tool_start(
        {"name": "search_flights"},
        '{"from":"SFO"}',
        run_id=tool_id,
        parent_run_id=chain_id,
        name="search_flights",
    )

    # Simulate the tool body: inject outbound HTTP headers while the tool span is
    # the active OTel context. They must carry the tool's trace, not a fresh one.
    headers = inject_trace_headers({"x-custom": "1"})

    handler.on_tool_end("{}", run_id=tool_id)
    handler.on_chain_end({"output": "{}"}, run_id=chain_id)

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    tool_span = next(s for s in spans if s["name"] == "search_flights")
    assert tool_span["observation_type"] == "tool"

    # traceparent carries the tool span's trace_id (same trace as the root chain),
    # and baggage carries the session id so the backend joins the same session.
    assert handler.last_trace_id
    assert handler.last_trace_id in headers.get("traceparent", "")
    assert "sp.session.id=sess-tool-prop" in headers.get("baggage", "")
    assert headers["x-custom"] == "1"
    client.shutdown()


def test_tool_inherits_parent_session_for_outbound_headers() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)  # no session_id fallback

    chain_id = uuid4()
    tool_id = uuid4()
    handler.on_chain_start(
        {"name": "agent", "id": ["agent"]},
        {"input": "search"},
        run_id=chain_id,
        name="agent",
        metadata={"configurable": {"thread_id": "chat-42"}},
    )
    handler.on_tool_start(
        {"name": "search_flights"},
        '{"from":"SFO"}',
        run_id=tool_id,
        parent_run_id=chain_id,
        name="search_flights",  # no metadata -> no explicit session of its own
    )
    headers = inject_trace_headers({"x-custom": "1"})
    handler.on_tool_end("{}", run_id=tool_id)
    handler.on_chain_end({"output": "{}"}, run_id=chain_id)

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    tool_span = next(s for s in spans if s["name"] == "search_flights")
    # tool span inherits the parent chain's session so outbound headers carry it
    assert tool_span["attributes"].get("sp.session.id") == "chat-42"
    assert "sp.session.id=chat-42" in headers.get("baggage", "")
    assert handler.last_trace_id in headers.get("traceparent", "")
    client.shutdown()


def test_tool_without_provider_id_omits_call_id() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)
    tool_id = uuid4()
    handler.on_tool_start({"name": "calculator"}, "2+2", run_id=tool_id, name="calculator")
    handler.on_tool_end("4", run_id=tool_id)
    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    attrs = spans[0]["attributes"]
    assert attrs["gen_ai.tool.name"] == "calculator"
    assert "gen_ai.tool.call.id" not in attrs
    client.shutdown()


def test_langchain_retriever() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)
    run_id = uuid4()
    handler.on_retriever_start({"name": "docs"}, "refund rules", run_id=run_id, name="docs")
    handler.on_retriever_end(
        [Document(page_content="BASIC-INTL-7", metadata={"source": "fare"})],
        run_id=run_id,
    )
    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    assert spans[0]["observation_type"] == "retriever"
    client.shutdown()


def test_langchain_uses_thread_id_from_metadata() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)
    chain_id = uuid4()
    handler.on_chain_start(
        {"name": "agent", "id": ["agent"]},
        {"input": "hi"},
        run_id=chain_id,
        name="agent",
        metadata={"thread_id": "chat-42", "user_id": "u-9"},
    )
    handler.on_chain_end({"output": "ok"}, run_id=chain_id)
    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    attrs = spans[0]["attributes"]
    assert attrs.get("sp.session.id") == "chat-42"
    assert attrs.get("sp.user.id") == "u-9"
    client.shutdown()


def test_resolve_run_identity_prefers_app_ids() -> None:
    session_id, user_id = resolve_run_identity(
        metadata={"configurable": {"thread_id": "t1", "user_id": "u1"}},
        fallback_session_id="fallback",
        env={"SOFTPROBE_SESSION_ID": "env-sess"},
    )
    assert session_id == "t1"
    assert user_id == "u1"


def test_instrument_injects_into_callback_manager() -> None:
    uninstrument()
    client, _exporter = make_client()
    handler = instrument(softprobe_client=client)
    assert is_instrumented()
    manager = CallbackManager.configure()
    assert any(h.name == "SoftprobeCallbackHandler" for h in manager.handlers)
    assert handler in manager.handlers or any(
        getattr(h, "name", None) == "SoftprobeCallbackHandler" for h in manager.handlers
    )
    uninstrument()
    assert not is_instrumented()
    client.shutdown()


def test_auto_instrument_from_env(monkeypatch) -> None:
    uninstrument()
    monkeypatch.setenv("INGESTION_KEY", "pk-auto")
    monkeypatch.setenv("SOFTPROBE_BASE_URL", "http://127.0.0.1:8091")
    monkeypatch.delenv("SOFTPROBE_LANGCHAIN", raising=False)

    # Avoid real OTLP: inject a no-export client via instrument kwargs after auto check.
    # auto_instrument_from_env creates CallbackHandler.from_env — use simple processor via
    # monkeypatch SoftprobeClient.from_env.
    from softprobe import client as client_mod

    exporter = InMemorySpanExporter()

    def _from_env(**overrides):
        return SoftprobeClient(
            ingestion_key="pk-auto",
            base_url="http://127.0.0.1:8091",
            otlp_endpoint="http://127.0.0.1:8091/v1/traces",
            span_exporter=exporter,
            score_transport=MemoryScoreTransport(),
            use_simple_processor=True,
            **{k: v for k, v in overrides.items() if k not in ("ingestion_key", "base_url")},
        )

    monkeypatch.setattr(client_mod.SoftprobeClient, "from_env", classmethod(lambda cls, **kw: _from_env(**kw)))

    h = auto_instrument_from_env()
    assert h is not None
    assert is_instrumented()
    manager = CallbackManager.configure()
    assert any(getattr(x, "name", None) == "SoftprobeCallbackHandler" for x in manager.handlers)

    monkeypatch.setenv("SOFTPROBE_LANGCHAIN", "0")
    uninstrument()
    assert auto_instrument_from_env() is None
    uninstrument()


def test_auto_instrument_from_standard_otel_env_without_base_url(monkeypatch) -> None:
    uninstrument()
    monkeypatch.delenv("SOFTPROBE_BASE_URL", raising=False)
    monkeypatch.delenv("INGESTION_KEY", raising=False)
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "https://explorer-staging.softprobe.ai/api/thelake/v1/traces",
    )
    monkeypatch.setenv(
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "Authorization=Bearer staging-key",
    )
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")
    monkeypatch.delenv("SOFTPROBE_LANGCHAIN", raising=False)

    from softprobe import client as client_mod

    exporter = InMemorySpanExporter()

    def _from_env(**overrides):
        return SoftprobeClient(
            ingestion_key="staging-key",
            base_url="https://explorer.softprobe.ai/api/thelake",
            otlp_endpoint="https://explorer-staging.softprobe.ai/api/thelake/v1/traces",
            span_exporter=exporter,
            score_transport=MemoryScoreTransport(),
            use_simple_processor=True,
            **overrides,
        )

    monkeypatch.setattr(
        client_mod.SoftprobeClient,
        "from_env",
        classmethod(lambda cls, **kwargs: _from_env(**kwargs)),
    )
    handler = auto_instrument_from_env()
    assert handler is not None
    assert is_instrumented()
    uninstrument()


def test_explicit_parent_and_metadata() -> None:
    client, exporter = make_client()
    parent = client.start_observation(name="parent", as_type="agent")
    child = client.start_observation(
        name="child",
        as_type="tool",
        parent=parent,
        metadata={"k": "v"},
    )
    child.end(output={"ok": True})
    parent.end()
    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    child_span = next(span for span in spans if span["name"] == "child")
    assert child_span["parent_name"] == "parent"
    assert child_span["attributes"]["sp.metadata.k"] == "v"
    client.shutdown()


def test_langgraph_state_and_tool_message_serialize() -> None:
    """LangGraph passes State / ToolMessage objects — must not raise on JSON."""
    from langchain_core.messages import ToolMessage

    from softprobe.redaction import serialize_captured

    class FakeState:
        def __init__(self) -> None:
            self.messages = [HumanMessage(content="hi"), ToolMessage(content="21", tool_call_id="c1")]

        def model_dump(self, mode: str = "python") -> dict:
            return {"messages": self.messages}

    raw = serialize_captured(
        {"messages": [HumanMessage(content="3*7"), ToolMessage(content="21", tool_call_id="c1")]},
        [],
    )
    assert raw is not None
    parsed = json.loads(raw)
    assert parsed["messages"][0]["content"] == "3*7"
    assert parsed["messages"][1]["tool_call_id"] == "c1"

    state_json = serialize_captured(FakeState(), [])
    assert state_json is not None
    assert "21" in state_json

    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client, session_id="sess-ser")
    chain_id = uuid4()
    tool_id = uuid4()
    handler.on_chain_start(
        {"name": "agent"},
        FakeState(),
        run_id=chain_id,
        name="ReAct Agent",
    )
    handler.on_tool_start(
        {"name": "multiply"},
        "a=3,b=7",
        run_id=tool_id,
        parent_run_id=chain_id,
        name="multiply",
    )
    handler.on_tool_end(ToolMessage(content="21", tool_call_id="c1"), run_id=tool_id)
    handler.on_chain_end({"messages": [HumanMessage(content="done")]}, run_id=chain_id)
    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    assert any(s["name"] == "multiply" for s in spans)
    client.shutdown()


def _export_generation_attrs(response: LLMResult, model: str = "gemini-2.5-pro") -> dict[str, object]:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)
    llm_id = uuid4()
    handler.on_chat_model_start(
        {"id": ["ChatVertexAI"], "kwargs": {"model": model}},
        [[HumanMessage(content="explain")]],
        run_id=llm_id,
        name="ChatVertexAI",
        invocation_params={"model": model},
    )
    handler.on_llm_end(response, run_id=llm_id)
    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    client.shutdown()
    assert len(spans) == 1
    return dict(spans[0]["attributes"])


def test_chat_vertex_ai_usage_metadata_preserves_reasoning_total_tokens() -> None:
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="ok",
                        usage_metadata={
                            "input_tokens": 120,
                            "output_tokens": 30,
                            "total_tokens": 185,
                        },
                    )
                )
            ]
        ],
        llm_output={},
    )
    assert _extract_usage(response) == {
        "input_tokens": 120,
        "output_tokens": 30,
        "total_tokens": 185,
    }
    attrs = _export_generation_attrs(response)
    assert attrs["gen_ai.usage.input_tokens"] == 120
    assert attrs["gen_ai.usage.output_tokens"] == 30
    assert attrs["gen_ai.usage.total_tokens"] == 185


def test_multi_generation_usage_metadata_aggregates_across_generations() -> None:
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="first",
                        usage_metadata={
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "total_tokens": 145,
                        },
                    )
                ),
                ChatGeneration(
                    message=AIMessage(
                        content="second",
                        usage_metadata={
                            "input_tokens": 100,
                            "output_tokens": 25,
                            "total_tokens": 140,
                        },
                    )
                ),
            ],
            [
                ChatGeneration.model_construct(
                    text="third-without-explicit-total",
                    message=AIMessage.model_construct(
                        content="third-without-explicit-total",
                        usage_metadata={"input_tokens": 10, "output_tokens": 5},
                    ),
                ),
                Generation(text="plain-text-without-usage"),
            ],
        ],
        llm_output={"token_usage": {}},
    )
    assert _extract_usage(response) == {
        "input_tokens": 210,
        "output_tokens": 50,
        "total_tokens": 300,
    }
    attrs = _export_generation_attrs(response)
    assert attrs["gen_ai.usage.input_tokens"] == 210
    assert attrs["gen_ai.usage.output_tokens"] == 50
    assert attrs["gen_ai.usage.total_tokens"] == 300


def test_llm_output_and_usage_metadata_do_not_double_count() -> None:
    response = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="ok",
                        usage_metadata={
                            "input_tokens": 50,
                            "output_tokens": 12,
                            "total_tokens": 62,
                        },
                    )
                )
            ]
        ],
        llm_output={
            "token_usage": {
                "prompt_tokens": 50,
                "completion_tokens": 12,
                "total_tokens": 62,
            }
        },
    )
    assert _extract_usage(response) == {
        "input_tokens": 50,
        "output_tokens": 12,
        "total_tokens": 62,
    }
    attrs = _export_generation_attrs(response, model="gpt-4o-mini")
    assert attrs["gen_ai.usage.input_tokens"] == 50
    assert attrs["gen_ai.usage.output_tokens"] == 12
    assert attrs["gen_ai.usage.total_tokens"] == 62


def test_legacy_llm_output_token_usage_without_usage_metadata() -> None:
    response = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="4"))]],
        llm_output={
            "token_usage": {
                "prompt_tokens": 18,
                "completion_tokens": 7,
                "total_tokens": 25,
            }
        },
    )
    assert _extract_usage(response) == {
        "input_tokens": 18,
        "output_tokens": 7,
        "total_tokens": 25,
    }
    attrs = _export_generation_attrs(response, model="gpt-4o-mini")
    assert attrs["gen_ai.usage.input_tokens"] == 18
    assert attrs["gen_ai.usage.output_tokens"] == 7
    assert attrs["gen_ai.usage.total_tokens"] == 25

    anthropic_legacy = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="ok"))]],
        llm_output={"usage": {"input_tokens": 22, "output_tokens": 8}},
    )
    anthropic_attrs = _export_generation_attrs(anthropic_legacy, model="claude-sonnet-4-5")
    assert anthropic_attrs["gen_ai.usage.input_tokens"] == 22
    assert anthropic_attrs["gen_ai.usage.output_tokens"] == 8
    assert anthropic_attrs["gen_ai.usage.total_tokens"] == 30


def test_usage_metadata_object_attribute_access_and_total_fallback() -> None:
    object_meta_gen = ChatGeneration.model_construct(
        text="attribute-based",
        message=AIMessage.model_construct(
            content="attribute-based",
            usage_metadata=SimpleNamespace(input_tokens=40, output_tokens=15, total_tokens=None),
        ),
    )
    object_meta_result = LLMResult(generations=[[object_meta_gen]], llm_output=None)
    assert _extract_usage(object_meta_result) == {
        "input_tokens": 40,
        "output_tokens": 15,
        "total_tokens": 55,
    }

    empty_response = LLMResult(
        generations=[[ChatGeneration(message=AIMessage(content="no usage"))]],
        llm_output={},
    )
    assert _extract_usage(empty_response) is None
    empty_attrs = _export_generation_attrs(empty_response)
    assert "gen_ai.usage.input_tokens" not in empty_attrs
    assert "gen_ai.usage.output_tokens" not in empty_attrs
    assert "gen_ai.usage.total_tokens" not in empty_attrs


def test_tool_start_and_end_redact_json_string_secrets() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client, session_id="sess-redact-lc")

    chain_id = uuid4()
    tool_id = uuid4()

    handler.on_chain_start(
        {"name": "RefundAgent", "id": ["RefundAgent"]},
        {"input": "check refund", "password": "chain-dict-password"},
        run_id=chain_id,
        name="RefundAgent",
    )
    handler.on_tool_start(
        {"name": "py_refund_check"},
        '{"api_key": "sk-py-lc-secret", "order_id": "ord-1"}',
        run_id=tool_id,
        parent_run_id=chain_id,
        name="py_refund_check",
        metadata={"tool_call_id": "call_refund_1"},
    )
    handler.on_tool_end(
        '{"password": "pw-tool-secret", "secret": "s-tool-secret", "token": "tok-tool-secret", "order_id": "ord-1"}',
        run_id=tool_id,
    )
    handler.on_chain_end({"output": "done"}, run_id=chain_id)

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    by_name = {span["name"]: span for span in spans}

    serialized_all = json.dumps(spans)
    for leaked in (
        "chain-dict-password",
        "sk-py-lc-secret",
        "pw-tool-secret",
        "s-tool-secret",
        "tok-tool-secret",
    ):
        assert leaked not in serialized_all

    tool_span = by_name["py_refund_check"]
    tool_attrs = tool_span["attributes"]
    assert "[REDACTED]" in tool_attrs["sp.input"]
    assert "ord-1" in tool_attrs["sp.input"]
    parsed_input_str = json.loads(tool_attrs["sp.input"])
    assert isinstance(parsed_input_str, str)
    assert json.loads(parsed_input_str) == {
        "api_key": "[REDACTED]",
        "order_id": "ord-1",
    }

    parsed_output_str = json.loads(tool_attrs["sp.output"])
    assert isinstance(parsed_output_str, str)
    assert json.loads(parsed_output_str) == {
        "password": "[REDACTED]",
        "secret": "[REDACTED]",
        "token": "[REDACTED]",
        "order_id": "ord-1",
    }

    tool_event = next(e for e in tool_span["events"] if e["name"] == "gen_ai.tool.message")
    event_content = json.loads(tool_event["attributes"]["content"])
    assert json.loads(event_content["content"]) == {
        "password": "[REDACTED]",
        "secret": "[REDACTED]",
        "token": "[REDACTED]",
        "order_id": "ord-1",
    }
    client.shutdown()


def test_tool_end_tool_message_redacts_json_string_content() -> None:
    from langchain_core.messages import ToolMessage

    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)
    tool_id = uuid4()

    handler.on_tool_start(
        {"name": "lookup_auth"},
        '{"order_id": "ord-2"}',
        run_id=tool_id,
        name="lookup_auth",
    )
    handler.on_tool_end(
        ToolMessage(
            content='{"token": "tok-msg-secret", "authorization": "Bearer secret-jwt", "ok": true}',
            tool_call_id="call_auth_1",
        ),
        run_id=tool_id,
    )

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    serialized_all = json.dumps(spans)
    assert "tok-msg-secret" not in serialized_all
    assert "Bearer secret-jwt" not in serialized_all

    tool_span = spans[0]
    parsed_output = json.loads(tool_span["attributes"]["sp.output"])
    assert json.loads(parsed_output["content"]) == {
        "token": "[REDACTED]",
        "authorization": "[REDACTED]",
        "ok": True,
    }
    tool_event = next(e for e in tool_span["events"] if e["name"] == "gen_ai.tool.message")
    event_payload = json.loads(tool_event["attributes"]["content"])
    assert json.loads(event_payload["content"]["content"]) == {
        "token": "[REDACTED]",
        "authorization": "[REDACTED]",
        "ok": True,
    }
    client.shutdown()


def test_tool_preserves_malformed_json_and_plain_strings() -> None:
    client, exporter = make_client()
    handler = CallbackHandler(softprobe_client=client)
    tool_id = uuid4()

    malformed = '{"api_key": "not-closed'
    handler.on_tool_start(
        {"name": "raw_tool"},
        malformed,
        run_id=tool_id,
        name="raw_tool",
    )
    handler.on_tool_end("plain response text", run_id=tool_id)

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    attrs = spans[0]["attributes"]
    assert json.loads(attrs["sp.input"]) == malformed
    assert json.loads(attrs["sp.output"]) == "plain response text"
    client.shutdown()


def test_langchain_metadata_and_chat_tool_calls_redact_json_secrets() -> None:
    from langchain_core.messages import ToolMessage

    client, exporter = make_client()
    handler = CallbackHandler(
        softprobe_client=client,
        metadata={
            "api_key": "sk-handler-meta-secret",
            "meta_json": '{"token": "tok-handler-meta-json", "env": "test"}',
        },
    )

    chain_id = uuid4()
    llm_id = uuid4()

    handler.on_chain_start(
        {"name": "RefundAgent", "id": ["RefundAgent"]},
        {"input": "refund"},
        run_id=chain_id,
        name="RefundAgent",
        metadata={
            "configurable": {"thread_id": "t-redact", "password": "pw-configurable-secret"},
            "authorization": "Bearer chain-meta-jwt",
        },
    )

    prompt_ai = AIMessage.model_construct(
        content="",
        tool_calls=[
            {
                "id": "call_prev_1",
                "name": "py_refund_check",
                "args": '{"api_key": "sk-prompt-tool-arg", "order_id": "ord-10"}',
            }
        ],
    )
    prompt_tool = ToolMessage(
        content='{"secret": "s-prompt-tool-msg", "status": "ok"}',
        tool_call_id="call_prev_1",
    )
    handler.on_chat_model_start(
        {"id": ["ChatOpenAI"], "kwargs": {"model": "gpt-4o-mini"}},
        [[HumanMessage(content="check"), prompt_ai, prompt_tool]],
        run_id=llm_id,
        parent_run_id=chain_id,
        name="ChatOpenAI",
        invocation_params={"model": "gpt-4o-mini"},
        metadata={"token": "tok-llm-meta-secret"},
    )

    completion_ai = AIMessage.model_construct(
        content="",
        tool_calls=[
            {
                "id": "call_next_2",
                "function": {
                    "name": "issue_refund",
                    "arguments": '{"password": "pw-completion-tool-arg", "order_id": "ord-10"}',
                },
            }
        ],
    )
    handler.on_llm_end(
        LLMResult(generations=[[ChatGeneration.model_construct(text="", message=completion_ai)]]),
        run_id=llm_id,
    )
    handler.on_chain_end({"output": "ok"}, run_id=chain_id)

    client.force_flush()
    spans = normalize_readable_spans(list(exporter.get_finished_spans()))
    dumped = json.dumps(spans)
    for leaked in (
        "sk-handler-meta-secret",
        "tok-handler-meta-json",
        "pw-configurable-secret",
        "Bearer chain-meta-jwt",
        "sk-prompt-tool-arg",
        "s-prompt-tool-msg",
        "tok-llm-meta-secret",
        "pw-completion-tool-arg",
    ):
        assert leaked not in dumped

    by_name = {span["name"]: span for span in spans}
    agent_attrs = by_name["RefundAgent"]["attributes"]
    assert agent_attrs["sp.metadata.api_key"] == "[REDACTED]"
    assert agent_attrs["sp.metadata.authorization"] == "[REDACTED]"
    assert json.loads(agent_attrs["sp.metadata.meta_json"]) == {
        "token": "[REDACTED]",
        "env": "test",
    }
    assert json.loads(agent_attrs["sp.metadata.configurable"]) == {
        "thread_id": "t-redact",
        "password": "[REDACTED]",
    }

    llm_span = by_name["ChatOpenAI"]
    llm_attrs = llm_span["attributes"]
    assert llm_attrs["sp.metadata.token"] == "[REDACTED]"
    llm_input = json.loads(llm_attrs["sp.input"])
    assert json.loads(llm_input["messages"][1]["tool_calls"][0]["arguments"]) == {
        "api_key": "[REDACTED]",
        "order_id": "ord-10",
    }
    assert json.loads(llm_input["messages"][2]["content"]) == {
        "secret": "[REDACTED]",
        "status": "ok",
    }
    llm_output = json.loads(llm_attrs["sp.output"])
    assert json.loads(llm_output["generations"][0]["tool_calls"][0]["arguments"]) == {
        "password": "[REDACTED]",
        "order_id": "ord-10",
    }

    events_by_name = {e["name"]: e for e in llm_span["events"]}
    prompt_evt = json.loads(events_by_name["gen_ai.content.prompt"]["attributes"]["content"])
    assert json.loads(prompt_evt[1]["tool_calls"][0]["arguments"]) == {
        "api_key": "[REDACTED]",
        "order_id": "ord-10",
    }
    completion_evt = json.loads(
        events_by_name["gen_ai.content.completion"]["attributes"]["content"]
    )
    assert json.loads(completion_evt[0]["tool_calls"][0]["arguments"]) == {
        "password": "[REDACTED]",
        "order_id": "ord-10",
    }
    client.shutdown()
