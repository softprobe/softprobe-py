from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from opentelemetry import baggage as otel_baggage
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.propagators.textmap import CarrierT, Getter, Setter, TextMapPropagator
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from softprobe import (
    SP_REPLAY_SIG_HEADER,
    SoftprobeClient,
    build_outgoing_softprobe_headers,
    create_softprobe_span_processor,
    decode_sp_trace_state,
    encode_sp_trace_state,
    extract_sp_vendor_entry,
    extract_trace_headers,
    inject_trace_headers,
    is_sp_replay_mode,
    is_valid_w3c_trace_id,
    merge_sp_trace_state,
    propagate_attributes,
    upsert_sp_trace_state_header,
    wrap_propagator,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT: dict[str, Any] = json.loads(
    (ROOT / "contracts" / "fixtures" / "propagation-v1.json").read_text(encoding="utf-8")
)


def _make_client() -> tuple[SoftprobeClient, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    client = SoftprobeClient(
        ingestion_key="spk_test_py_unified",
        base_url="http://127.0.0.1:8091",
        span_exporter=exporter,
        use_simple_processor=True,
    )
    return client, exporter


class _DictGetter(Getter[dict[str, str]]):
    def get(self, carrier: dict[str, str], key: str) -> list[str] | None:
        lower = key.lower()
        for k, v in carrier.items():
            if k.lower() == lower:
                return [v]
        return None

    def keys(self, carrier: dict[str, str]) -> list[str]:
        return list(carrier.keys())


class _RecordingSetter(Setter[dict[str, str]]):
    def __init__(self) -> None:
        self.log: list[tuple[str, str]] = []

    def set(self, carrier: dict[str, str], key: str, value: str) -> None:
        self.log.append((key, value))
        carrier[key] = value


class _B3Propagator(TextMapPropagator):
    def extract(
        self,
        carrier: CarrierT,
        context: otel_context.Context | None = None,
        getter: Getter[CarrierT] | None = None,
    ) -> otel_context.Context:
        return context if context is not None else otel_context.get_current()

    def inject(
        self,
        carrier: CarrierT,
        context: otel_context.Context | None = None,
        setter: Setter[CarrierT] | None = None,
    ) -> None:
        if setter is None:
            return
        ctx = context if context is not None else otel_context.get_current()
        sc = otel_trace.get_current_span(ctx).get_span_context()
        tid = format(sc.trace_id, "032x") if sc.is_valid else "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
        sid = format(sc.span_id, "016x") if sc.is_valid else "bbbbbbbbbbbbbbbb"
        setter.set(carrier, "x-b3-traceid", tid)
        setter.set(carrier, "x-b3-spanid", sid)
        setter.set(carrier, "traceparent", f"00-{tid}-{sid}-01")
        setter.set(carrier, "tracestate", "dd=s:1")
        setter.set(carrier, "baggage", "tenant=acme")

    @property
    def fields(self) -> set[str]:
        return {"x-b3-traceid", "x-b3-spanid", "traceparent", "tracestate", "baggage"}


def test_ts_01_preserves_fulllink_unknown_and_foreign_vendors() -> None:
    v = next(
        item
        for item in CONTRACT["vectors"]["tracestateCodec"]
        if item["id"] == "ts-01-preserve-unknown-and-fulllink-keys"
    )
    sp_raw = extract_sp_vendor_entry(v["input"]["existingTracestate"])
    assert sp_raw is not None
    decoded = decode_sp_trace_state(sp_raw)
    merged = merge_sp_trace_state(decoded, sid=v["input"]["update"]["sid"])
    header = upsert_sp_trace_state_header(
        v["input"]["existingTracestate"], encode_sp_trace_state(merged)
    )
    assert header.startswith("sp=")
    re_decoded = decode_sp_trace_state(extract_sp_vendor_entry(header))
    expected = v["expected"]["spSubKeysPreserved"]
    assert re_decoded.mode == expected["mode"]
    assert re_decoded.tid == expected["tid"]
    assert re_decoded.rid == expected["rid"]
    assert re_decoded.cs == expected["cs"]
    assert re_decoded.sid == expected["sid"]
    assert re_decoded.sg == expected["sg"]
    assert re_decoded.fl == expected["fl"]
    assert re_decoded.dp == expected["dp"]
    assert ("x_new", expected["x_new"]) in re_decoded.unknown_entries
    parts = header.split(",")
    assert parts[1:] == v["expected"]["foreignEntriesOrder"]


def test_ts_02_and_ts_03_trimming_and_valueless_flags() -> None:
    ts02 = next(
        item
        for item in CONTRACT["vectors"]["tracestateCodec"]
        if item["id"] == "ts-02-trim-large-foreign-first-never-drop-sp"
    )
    header2 = upsert_sp_trace_state_header(
        ts02["input"]["existingTracestate"], ts02["input"]["spValue"]
    )
    assert header2.startswith(f"sp={ts02['input']['spValue']}")
    assert len(header2) <= 512
    for retained in ts02["expected"]["mustRetain"]:
        assert retained in header2
    for dropped in ts02["expected"]["droppedFirst"]:
        assert dropped not in header2
    assert [e.split("=")[0] for e in header2.split(",")] == [
        "sp",
        "v1",
        "v2",
        "v3",
        "v7",
    ]

    ts03 = next(
        item
        for item in CONTRACT["vectors"]["tracestateCodec"]
        if item["id"] == "ts-03-trim-32-entries-cap-never-drop-sp"
    )
    foreign = ",".join(f"k{i}=v{i}" for i in range(ts03["input"]["foreignEntryCount"]))
    header3 = upsert_sp_trace_state_header(foreign, ts03["input"]["spValue"])
    entries = header3.split(",")
    assert len(entries) == ts03["expected"]["totalEntries"]
    assert entries[0] == f"sp={ts03['input']['spValue']}"
    idx = ts03["expected"]["droppedEntryIndex"]
    assert f"k{idx}=v{idx}" not in entries
    assert "k30=v30" in entries

    # Valueless flag and empty-value unknown sub-keys preserved; empty known key ignored.
    dec = decode_sp_trace_state("mode:;mode:replay;xflag;xempty:;x_kv:123")
    assert encode_sp_trace_state(dec) == "mode:replay;xflag;xempty:;x_kv:123"


def test_ts_04_and_tp_04_record_mode_and_legacy_traceid_rejection() -> None:
    ts04 = next(
        item
        for item in CONTRACT["vectors"]["tracestateCodec"]
        if item["id"] == "ts-04-absent-mode-means-record"
    )
    decoded = decode_sp_trace_state(extract_sp_vendor_entry(ts04["input"]["tracestate"]))
    assert decoded.mode is None
    assert is_sp_replay_mode(decoded) is False
    assert decoded.tid == ts04["expected"]["tid"]
    assert decoded.sid == ts04["expected"]["sid"]

    assert is_valid_w3c_trace_id("SP-10-4-202-26-4699332") is False
    assert is_valid_w3c_trace_id("00000000000000000000000000000000") is False
    assert is_valid_w3c_trace_id("4BF92F3577B34DA6A3CE929D0E0E4736") is False

    with extract_trace_headers(
        {"tracestate": "sp=tid:SP-10-4-202-26-4699332;sid:00f067aa0ba902b7"}
    ):
        out = inject_trace_headers()
    assert "traceparent" not in out
    assert out["tracestate"] == "sp=tid:SP-10-4-202-26-4699332;sid:00f067aa0ba902b7"


def test_private_contextvar_does_not_pollute_customer_global_otel_context() -> None:
    customer_exporter = InMemorySpanExporter()
    customer_provider = TracerProvider()
    customer_provider.add_span_processor(SimpleSpanProcessor(customer_exporter))
    customer_tracer = customer_provider.get_tracer("customer-app")

    client, sp_exporter = _make_client()

    with customer_tracer.start_as_current_span("customer.root") as cust_root:
        cust_tid = format(cust_root.get_span_context().trace_id, "032x")
        cust_sid = format(cust_root.get_span_context().span_id, "016x")

        # Level 3: Softprobe dynamically inherits customer's traceId WITHOUT mutating global active span!
        with client.observation(name="sp.op") as sp_obs:
            assert sp_obs.trace_id == cust_tid
            active_global = otel_trace.get_current_span()
            assert format(active_global.get_span_context().span_id, "016x") == cust_sid

            # Customer child span started inside Softprobe observation MUST parent to customer.root!
            with customer_tracer.start_as_current_span("customer.child"):
                pass

            # Nested Softprobe span via client.tracer MUST parent to sp.op (Level 1)!
            with client.tracer.start_as_current_span("sp.nested") as sp_nested:
                assert format(otel_trace.get_current_span().get_span_context().span_id, "016x") == cust_sid
                assert format(sp_nested.get_span_context().trace_id, "032x") == cust_tid

    client.force_flush()
    customer_provider.force_flush()

    cust_spans = {s.name: s for s in customer_exporter.get_finished_spans()}
    assert cust_spans["customer.child"].parent is not None
    assert format(cust_spans["customer.child"].parent.span_id, "016x") == cust_sid

    sp_spans = {s.name: s for s in sp_exporter.get_finished_spans()}
    assert sp_spans["sp.nested"].parent is not None
    assert (
        format(sp_spans["sp.nested"].parent.span_id, "016x")
        == format(sp_spans["sp.op"].context.span_id, "016x")
    )

    client.shutdown()
    customer_provider.shutdown()


def test_pr_01_and_pr_02_inbound_w3c_beats_customer_span_and_replay_tid_does_not_hijack_traceid() -> None:
    customer_provider = TracerProvider()
    customer_tracer = customer_provider.get_tracer("customer-b3")
    client, sp_exporter = _make_client()

    inbound_tid = "dddddddddddddddddddddddddddddddd"
    inbound_sid = "eeeeeeeeeeeeeeee"
    recorded_tid = "4bf92f3577b34da6a3ce929d0e0e4736"

    with customer_tracer.start_as_current_span("customer.b3.root") as cust_root:
        cust_sid = format(cust_root.get_span_context().span_id, "016x")
        with extract_trace_headers(
            {
                "traceparent": f"00-{inbound_tid}-{inbound_sid}-01",
                "tracestate": (
                    f"dd=s:1,sp=mode:full-replay;tid:{recorded_tid};rid:replay-55;"
                    f"sid:00f067aa0ba902b7;sg:seg-9;x_new:abc"
                ),
                "baggage": "tenant=acme,sp.session.id=sess_browser_1",
                SP_REPLAY_SIG_HEADER: "v1.k1.1900000000.sig_py_1",
            }
        ):
            # Customer global active span MUST remain untouched!
            assert format(otel_trace.get_current_span().get_span_context().span_id, "016x") == cust_sid

            with client.observation(name="ai.handle") as obs:
                # Level 2 inbound W3C beats customer active span, AND sp=tid does NOT hijack OTel traceId!
                assert obs.trace_id == inbound_tid
                out = inject_trace_headers(
                    {
                        "traceparent": "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01",
                        "baggage": "region=us",
                    }
                )

    client.force_flush()
    span = next(s for s in sp_exporter.get_finished_spans() if s.name == "ai.handle")
    attrs = dict(span.attributes or {})
    assert format(span.context.trace_id, "032x") == inbound_tid
    assert span.parent is not None
    assert format(span.parent.span_id, "016x") == inbound_sid
    assert attrs["sp.record.trace_id"] == recorded_tid
    assert attrs["sp.replay.id"] == "replay-55"
    assert attrs["sp.mode"] == "full-replay"
    assert attrs["sp.upstream.sid"] == "00f067aa0ba902b7"
    assert attrs["sp.session.id"] == "sess_browser_1"

    # Non-overwrite of existing valid traceparent + full replay passthrough + baggage merge
    assert out["traceparent"] == "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01"
    assert out["tracestate"].startswith("sp=")
    assert "mode:full-replay" in out["tracestate"]
    assert f"tid:{recorded_tid}" in out["tracestate"]
    assert "rid:replay-55" in out["tracestate"]
    assert "sg:seg-9" in out["tracestate"]
    assert "x_new:abc" in out["tracestate"]
    assert "dd=s:1" in out["tracestate"]
    assert out[SP_REPLAY_SIG_HEADER] == "v1.k1.1900000000.sig_py_1"
    baggage_members = out["baggage"].split(",")
    assert "region=us" in baggage_members
    assert "tenant=acme" in baggage_members
    assert "sp.session.id=sess_browser_1" in baggage_members

    client.shutdown()
    customer_provider.shutdown()


def test_wrap_propagator_and_create_softprobe_span_processor_across_non_w3c_b3() -> None:
    wrapped = wrap_propagator(_B3Propagator())
    inbound = {
        "tracestate": (
            "dd=s:1,sp=mode:full-replay;tid:4bf92f3577b34da6a3ce929d0e0e4736;"
            "rid:replay-b3-py;sg:seg-b"
        ),
        "baggage": "sp.session.id=sess_b3_py",
        SP_REPLAY_SIG_HEADER: "v1.k1.1900000000.sig_b3_py",
    }

    extracted_ctx = wrapped.extract(carrier=inbound, getter=_DictGetter())

    customer_exporter = InMemorySpanExporter()
    customer_provider = TracerProvider()
    customer_provider.add_span_processor(create_softprobe_span_processor())
    customer_provider.add_span_processor(SimpleSpanProcessor(customer_exporter))
    customer_tracer = customer_provider.get_tracer("customer-b3")

    with customer_tracer.start_as_current_span("b3.child", context=extracted_ctx) as span:
        child_ctx = otel_trace.set_span_in_context(span, extracted_ctx)
        carrier: dict[str, str] = {}
        setter = _RecordingSetter()
        wrapped.inject(carrier=carrier, context=child_ctx, setter=setter)
        span_sid = format(span.get_span_context().span_id, "016x")

    assert carrier["x-b3-spanid"] == span_sid
    assert carrier["tracestate"].startswith("sp=")
    assert "mode:full-replay" in carrier["tracestate"]
    assert "tid:4bf92f3577b34da6a3ce929d0e0e4736" in carrier["tracestate"]
    assert "rid:replay-b3-py" in carrier["tracestate"]
    assert "sg:seg-b" in carrier["tracestate"]
    assert f"sid:{span_sid}" in carrier["tracestate"]
    assert "dd=s:1" in carrier["tracestate"]
    assert carrier[SP_REPLAY_SIG_HEADER] == "v1.k1.1900000000.sig_b3_py"
    assert "tenant=acme" in carrier["baggage"]
    assert "sp.session.id=sess_b3_py" in carrier["baggage"]
    assert len([k for k, _ in setter.log if k.lower() == "tracestate"]) == 1
    assert len([k for k, _ in setter.log if k.lower() == "baggage"]) == 1

    # Trace-only propagator wrapped with wrap_propagator MUST NOT leak customer in-process baggage!
    class _TraceOnlyProp(TextMapPropagator):
        def extract(self, carrier: CarrierT, context: otel_context.Context | None = None, getter: Getter[CarrierT] | None = None) -> otel_context.Context:
            return context if context is not None else otel_context.get_current()

        def inject(self, carrier: CarrierT, context: otel_context.Context | None = None, setter: Setter[CarrierT] | None = None) -> None:
            return None

        @property
        def fields(self) -> set[str]:
            return {"traceparent"}

    ctx_with_secret = otel_baggage.set_baggage("secret", "do-not-leak", context=otel_context.Context())
    ctx_with_secret = otel_baggage.set_baggage("sp.session.id", "sess_only", context=ctx_with_secret)
    trace_only_out: dict[str, str] = {}
    wrap_propagator(_TraceOnlyProp()).inject(
        carrier=trace_only_out, context=ctx_with_secret, setter=_RecordingSetter()
    )
    assert trace_only_out.get("baggage") == "sp.session.id=sess_only"

    # Verify `inject_trace_headers()` without explicit `context` also reads wrap_propagator's
    # active OTel Context keys (e.g. FastAPI middleware attaching extracted_ctx), AND that a
    # nested `extract_trace_headers` boundary overrides outer global wrap_propagator replay state!
    tok = otel_context.attach(extracted_ctx)
    try:
        ambient_out = inject_trace_headers()
        with extract_trace_headers(
            {"traceparent": "00-55555555555555555555555555555555-6666666666666666-01"}
        ):
            inner_client, inner_exporter = _make_client()
            with inner_client.observation(name="inner.webhook"):
                webhook_out = inject_trace_headers()
            inner_client.force_flush()
            inner_span = next(
                s for s in inner_exporter.get_finished_spans() if s.name == "inner.webhook"
            )
            inner_attrs = dict(inner_span.attributes or {})
            inner_client.shutdown()
    finally:
        otel_context.detach(tok)
    assert "mode:full-replay" in ambient_out.get("tracestate", "")
    assert ambient_out.get(SP_REPLAY_SIG_HEADER) == "v1.k1.1900000000.sig_b3_py"
    assert "mode:full-replay" not in webhook_out.get("tracestate", "")
    assert SP_REPLAY_SIG_HEADER not in webhook_out
    assert "baggage" not in webhook_out
    assert "sp.replay.id" not in inner_attrs
    assert "sp.mode" not in inner_attrs
    assert "sp.session.id" not in inner_attrs

    customer_provider.force_flush()
    b3_span = next(s for s in customer_exporter.get_finished_spans() if s.name == "b3.child")
    b3_attrs = dict(b3_span.attributes or {})
    assert b3_attrs["sp.session.id"] == "sess_b3_py"
    assert b3_attrs["sp.replay.id"] == "replay-b3-py"
    assert b3_attrs["sp.mode"] == "full-replay"
    customer_provider.shutdown()


def test_detached_root_nested_boundary_and_baggage_encoding_limits() -> None:
    client, exporter = _make_client()

    # 1. Detached root=True & explicit parent child MUST NOT leak replay state or X-SP-Replay-Sig.
    with extract_trace_headers(
        {
            "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
            "tracestate": "dd=s:1,sp=mode:replay;tid:4bf92f3577b34da6a3ce929d0e0e4736;rid:replay-bg",
            SP_REPLAY_SIG_HEADER: "v1.k1.1900000000.sig_bg",
        }
    ):
        with client.observation(name="bg.root", root=True) as bg:
            assert bg.trace_id != "4bf92f3577b34da6a3ce929d0e0e4736"
            bg_out = inject_trace_headers()

        explicit_root = client.start_agent(name="bg.explicit-root", root=True)
        with client.observation(name="bg.explicit-child", parent=explicit_root) as child:
            assert child.trace_id == explicit_root.trace_id
            child_out = inject_trace_headers()
        explicit_root.end()

        # Nested extract_trace_headers replaces inbound boundary & outer attributes cleanly.
        with (
            propagate_attributes(session_id="outer_sess_should_not_leak"),
            extract_trace_headers(
                {"traceparent": "00-33333333333333333333333333333333-4444444444444444-01"}
            ),
            client.observation(name="inner.req"),
        ):
            inner_out = inject_trace_headers()

    assert "mode:replay" not in bg_out.get("tracestate", "")
    assert SP_REPLAY_SIG_HEADER not in bg_out
    assert "mode:replay" not in child_out.get("tracestate", "")
    assert SP_REPLAY_SIG_HEADER not in child_out
    assert "mode:replay" not in inner_out.get("tracestate", "")
    assert SP_REPLAY_SIG_HEADER not in inner_out
    assert "baggage" not in inner_out

    # 2. Baggage percent-encoded non-ASCII key deduplication + single-decode + ASCII re-encode + 180/8192 limits.
    with extract_trace_headers(
        {"baggage": "%E7%A7%9F=1,a%20b=2,a%2541=3,tenant=acme,sp.session.id=sess_enc"}
    ):
        enc_out = inject_trace_headers()
        default_auto = build_outgoing_softprobe_headers()
    assert enc_out["baggage"].split(",") == [
        "sp.session.id=sess_enc",
        "%E7%A7%9F=1",
        "a%20b=2",
        "a%2541=3",
        "tenant=acme",
    ]
    assert enc_out["baggage"].isascii()
    assert default_auto.baggage == "sp.session.id=sess_enc"

    short_200 = ",".join(f"s{i}=1" for i in range(200))
    with extract_trace_headers({"baggage": f"{short_200},sp.session.id=sess_180"}):
        trunc_count = inject_trace_headers()["baggage"].split(",")
    assert len(trunc_count) == 180
    assert trunc_count[0] == "sp.session.id=sess_180"

    huge_200 = ",".join(f"k{i}={'v' * 60}" for i in range(200))
    oversized = f"huge={'x' * 4200}"
    with extract_trace_headers({"baggage": f"{oversized},{huge_200},sp.session.id=sess_8k"}):
        trunc_bytes = inject_trace_headers()["baggage"]
    assert trunc_bytes.split(",")[0] == "sp.session.id=sess_8k"
    assert len(trunc_bytes.encode("utf-8")) <= 8192
    assert "huge=" not in trunc_bytes

    # 3. Future W3C version 01-...-ext preserved; invalid all-zero & v00-junk replaced.
    with client.observation(name="tp.versions") as obs:
        future_tp = "01-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01-ext1"
        assert inject_trace_headers({"traceparent": future_tp})["traceparent"] == future_tp
        replaced = inject_trace_headers(
            {"Traceparent": "00-00000000000000000000000000000000-0000000000000000-00"}
        )
        assert "Traceparent" not in replaced
        expected_flags = format(int(obs.otel_span.get_span_context().trace_flags) & 0xFF, "02x")
        assert replaced["traceparent"] == f"00-{obs.trace_id}-{obs.span_id}-{expected_flags}"

        # Passing an explicit empty Context() to inject_trace_headers suppresses propagation cleanly.
        assert inject_trace_headers(context=otel_context.Context()) == {}

        # Passing an explicit empty Context() to client.tracer.start_span creates a detached root span.
        explicit_root_span = client.tracer.start_span(
            "explicit.empty.ctx.root", context=otel_context.Context()
        )
        assert format(explicit_root_span.get_span_context().trace_id, "032x") != obs.trace_id
        explicit_root_span.end()

        # Malformed trace_context falls back cleanly without throwing ValueError.
        bad_tc_obs = client.start_observation(
            name="bad.tc.fallback", trace_context={"trace_id": "not-hex"}
        )
        bad_tc_obs.end()

    # W3C §3.2.3.1: duplicate traceparent headers MUST be rejected (in BOTH Softprobe
    # ContextVar AND the yielded OTel Context!).
    with (
        extract_trace_headers(
            [
                ("traceparent", "00-11111111111111111111111111111111-2222222222222222-01"),
                ("traceparent", "00-33333333333333333333333333333333-4444444444444444-01"),
            ]
        ) as dup_ctx,
        client.observation(name="dup.tp") as dup_obs,
    ):
        assert not otel_trace.get_current_span(dup_ctx).get_span_context().is_valid
        assert dup_obs.trace_id not in {
            "11111111111111111111111111111111",
            "33333333333333333333333333333333",
        }

    # Merged prior_baggage + injected baggage respects W3C 180-member & 8192-byte caps,
    # keeping active sp.session.id first when omitted from prior_baggage.
    with propagate_attributes(session_id="sess_prior_cap"):
        merged_capped = inject_trace_headers(
            {"baggage": ",".join(f"p{i}={'x' * 60}" for i in range(200))}
        )["baggage"]
    assert merged_capped.split(",")[0] == "sp.session.id=sess_prior_cap"
    assert len(merged_capped.encode("utf-8")) <= 8192
    assert len(merged_capped.split(",")) <= 180

    client.force_flush()
    by_name = {s.name: dict(s.attributes or {}) for s in exporter.get_finished_spans()}
    assert "sp.replay.id" not in by_name["bg.root"]
    assert "sp.mode" not in by_name["bg.root"]
    assert "sp.replay.id" not in by_name["bg.explicit-child"]
    assert "sp.mode" not in by_name["bg.explicit-child"]
    client.shutdown()


@pytest.mark.asyncio
async def test_asyncio_concurrent_tasks_isolate_softprobe_contextvar() -> None:
    client, _ = _make_client()

    async def worker(tid: str, sid: str, rid: str, sig: str) -> dict[str, str]:
        with extract_trace_headers(
            {
                "traceparent": f"00-{tid}-{sid}-01",
                "tracestate": f"sp=mode:replay;tid:{tid};rid:{rid}",
                "baggage": f"sp.session.id=sess_{rid}",
                SP_REPLAY_SIG_HEADER: sig,
            }
        ):
            async with client.async_observation(name=f"task.{rid}") as obs:
                await asyncio.sleep(0.01)
                assert obs.trace_id == tid
                return inject_trace_headers()

    r1, r2 = await asyncio.gather(
        worker("11111111111111111111111111111111", "1111111111111111", "r1", "v1.k1.1.sig1"),
        worker("22222222222222222222222222222222", "2222222222222222", "r2", "v1.k1.1.sig2"),
    )
    assert "rid:r1" in r1["tracestate"]
    assert r1[SP_REPLAY_SIG_HEADER] == "v1.k1.1.sig1"
    assert "sp.session.id=sess_r1" in r1["baggage"]
    assert "rid:r2" in r2["tracestate"]
    assert r2[SP_REPLAY_SIG_HEADER] == "v1.k1.1.sig2"
    assert "sp.session.id=sess_r2" in r2["baggage"]
    client.shutdown()


def test_exhaustive_boundary_and_detachment_negative_guards() -> None:
    """Whole-class negative audit across all boundary & detachment state channels."""
    from opentelemetry.baggage.propagation import W3CBaggagePropagator
    from opentelemetry.propagators.composite import CompositePropagator
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    from softprobe.propagation import resolve_softprobe_span_parent_context

    client, exporter = _make_client()

    cust_exporter = InMemorySpanExporter()
    cust_provider = TracerProvider()
    cust_provider.add_span_processor(create_softprobe_span_processor())
    cust_provider.add_span_processor(SimpleSpanProcessor(cust_exporter))
    cust_tracer = cust_provider.get_tracer("customer.audit")

    wrapped = wrap_propagator(
        CompositePropagator([TraceContextTextMapPropagator(), W3CBaggagePropagator()])
    )
    outer_ctx = wrapped.extract(
        {
            "traceparent": "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01",
            "tracestate": "sp=mode:full-replay;tid:4bf92f3577b34da6a3ce929d0e0e4736;rid:r-outer",
            "baggage": "tenant=acme,sp.session.id=sess_outer",
            SP_REPLAY_SIG_HEADER: "v1.k1.1900000000.sig_outer",
        }
    )

    tok = otel_context.attach(outer_ctx)
    try:
        # 1. Empty `{}` and `None` extract_trace_headers MUST still establish a clean boundary
        #    and MUST NOT leak outer global wrap_propagator traceparent/replay/sig/baggage.
        for empty_headers in ({}, None):
            with extract_trace_headers(empty_headers):
                assert inject_trace_headers() == {}
                with client.observation(name=f"empty.{empty_headers is None}"):
                    pass
                # 2. Customer OTel span inside extract_trace_headers MUST NOT inherit outer
                #    wrap_propagator replay/session state from ambient global context.
                with cust_tracer.start_as_current_span(f"cust.empty.{empty_headers is None}"):
                    pass

        # 3. Detached context passed to inject_trace_headers MUST NOT inherit replay/sig.
        detached_ctx = resolve_softprobe_span_parent_context(root=True)
        det_out = inject_trace_headers(context=detached_ctx)
        assert "mode:full-replay" not in det_out.get("tracestate", "")
        assert SP_REPLAY_SIG_HEADER not in det_out
    finally:
        otel_context.detach(tok)

    # 4. Explicit `Context()` passed to client.tracer.start_span inside tracestate-only replay
    #    (no inbound traceparent) MUST NOT stamp outer sp.mode/sp.replay.id/sp.session.id.
    with extract_trace_headers(
        {
            "tracestate": "sp=mode:full-replay;tid:SP-10-4-legacy;rid:r-tsonly",
            "baggage": "sp.session.id=sess_tsonly",
            SP_REPLAY_SIG_HEADER: "v1.k1.1900000000.sig_tsonly",
        }
    ):
        empty_ctx_span = client.tracer.start_span(
            "explicit.empty.tsonly", context=otel_context.Context()
        )
        empty_ctx_span.end()

        # Customer native OTel tracer passing explicit empty Context() inside tracestate-only replay
        # MUST NOT stamp outer sp.mode/sp.replay.id/sp.session.id either!
        cust_empty_span = cust_tracer.start_span(
            "cust.explicit.empty.tsonly", context=otel_context.Context()
        )
        cust_empty_span.end()

        # 5. Implicit Level-1 child created inside `root=True` MUST propagate is_detached_root=True
        #    to grandchildren created via `parent=child` even after exiting the `root=True` scope!
        with client.observation(name="detached.root.parent", root=True):
            implicit_child = client.start_observation(name="detached.implicit.child")
            assert implicit_child.is_detached_root is True
            implicit_child.end()
        grandchild = client.start_observation(
            name="detached.grandchild.outside", parent=implicit_child
        )
        assert grandchild.is_detached_root is True
        grandchild.end()

    client.force_flush()
    cust_provider.force_flush()

    sp_by_name = {s.name: dict(s.attributes or {}) for s in exporter.get_finished_spans()}
    cust_by_name = {s.name: dict(s.attributes or {}) for s in cust_exporter.get_finished_spans()}

    for name in ("empty.False", "empty.True", "explicit.empty.tsonly"):
        attrs = sp_by_name[name]
        for forbidden in (
            "sp.mode",
            "sp.replay.id",
            "sp.record.trace_id",
            "sp.session.id",
            "gen_ai.conversation.id",
        ):
            assert forbidden not in attrs, f"{name} leaked {forbidden}={attrs[forbidden]}"

    for name in ("cust.empty.False", "cust.empty.True", "cust.explicit.empty.tsonly"):
        attrs = cust_by_name[name]
        for forbidden in (
            "sp.mode",
            "sp.replay.id",
            "sp.record.trace_id",
            "sp.session.id",
            "gen_ai.conversation.id",
        ):
            assert forbidden not in attrs, f"{name} leaked {forbidden}={attrs[forbidden]}"

    for name in ("detached.implicit.child", "detached.grandchild.outside"):
        attrs = sp_by_name[name]
        for forbidden in ("sp.mode", "sp.replay.id", "sp.record.trace_id"):
            assert forbidden not in attrs, f"{name} leaked {forbidden}={attrs[forbidden]}"

    # 6. If span.end() throws inside Observation.end(), private ContextVar token MUST still reset!
    from softprobe.propagation import get_softprobe_context_state

    boom_obs = client.start_observation(name="boom.end")
    boom_obs.attach()
    assert len(get_softprobe_context_state().span_stack) == 1

    def _boom_end(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("exporter boom")

    boom_obs._span.end = _boom_end  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="exporter boom"):
        boom_obs.end()
    assert get_softprobe_context_state().span_stack == ()

    client.shutdown()
    cust_provider.shutdown()
