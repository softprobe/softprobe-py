# 覆盖轴矩阵：`softprobe-py` 统一传播与 OTel 零冲突共存

- **基线提交**：`origin/main` @ `5793c4f`
- **对齐规范**：`contracts/fixtures/propagation-v1.json`（`softprobe.propagation.v1`）与 `sp-agent-java` `origin/feat/fulllink` `SpTraceStateCodec.java`、`softprobe-js` PR 1a (`#66`)
- **适用模块**：`softprobe.sp_tracestate`、`softprobe.propagation`、`softprobe.observation`、`softprobe.client`、`softprobe.__init__`

---

## 一、核心行为轴表（STEP 2 验收单）

| # | 这次动哪条轴 | 谁在消费它（开工前 grep 核实） | 夹具/单测里有没有这条轴的形状 |
|---|---|---|---|
| **1** | **宿主轴（无上下文路径）**：无 Softprobe 上下文时调用 `SoftprobeClient` / `inject_trace_headers` | `softprobe.client`、`softprobe.propagation`、宿主 Python 应用 | **原缺完整守卫 → 本次必补**：验证 `SoftprobeClient()` 不调用 `otel_trace.set_tracer_provider` / `propagate.set_global_textmap`，无上下文下 `inject_trace_headers()` 不注入无关头、不抛错、不篡改传入 `headers` |
| **2** | **宿主轴（录制路径零副作用 & 客户 OTel 共存）**：客户已配全局 Python OTel `TracerProvider`（含 B3/W3C Propagator）且有活跃客户 Span 时 | `extract_trace_headers`、`propagate_attributes`、`Observation.attach()`、`client.observation()`、`client.tracer`（`start_span` / `start_as_current_span`） | **原必污染（`otel_context.attach` 直接覆写全局 Span 与 Baggage）→ 本次必补**：① `extract_trace_headers`、`propagate_attributes`、`client.observation`、`client.tracer.start_as_current_span` 全部走 Softprobe 私有 `ContextVar`，绝不改写客户全局 `otel_trace.get_current_span()` 或全局 `otel_baggage`；② 客户在 `SoftprobeClient` 前后注册全局 Provider 互不抢占、`shutdown()` 不影响客户 Provider |
| **3** | **宿主轴（回放路径透传与隔离）**：含 `tracestate: sp=mode:replay\|full-replay;tid:...;rid:...;sg:...;x_new:...` 与 `X-SP-Replay-Sig` 的回放请求穿过 Python/AI 服务 | `extract_trace_headers`、`inject_trace_headers`、`wrap_propagator`、`BaggageSessionSpanProcessor`、下游 `sp-agent-java` | **原无 → 本次必补**：① 服务端 Python SDK 原样保留透传 `mode`/`rid`/`cs`/`sg`/`fl`/`dp`/未知子键（含无值 flag `xflag` 与空值未知键 `xempty:`）与 `X-SP-Replay-Sig`；② Blackbox Span 保持 W3C `traceparent` 的 `traceId`（不被 `sp=tid` 劫持），仅将 `sp.record.trace_id`/`sp.replay.id`/`sp.mode`/`sp.upstream.sid` 写为只读属性；③ `root=True` 分离根（含显式 `parent` 子孙）与嵌套 `extract_trace_headers` 彻底隔离上游回放态与签名 |
| **4** | **`sp_tracestate` 编解码与 W3C 裁剪**：解析/合并 `sp=` 子键、保留未知子键与外家条目、超 32 条 / 512B（先裁 `>128` 字符外家）且**永不丢 `sp=`** | `softprobe.sp_tracestate`、`softprobe.propagation` | **原无 → 本次必补**：直驱 `contracts/fixtures/propagation-v1.json` 全部 `ts-01`~`ts-04` 与 `tp-01`~`tp-04` 向量（含尾部短条目 `v7=short7` 保留证明先删 `>128` 字符外家、`mode` 缺省严格等价于录制、拒绝老 `SP-10-4-...` 写进 `traceparent`） |
| **5** | **独立 `ContextVar` 全入口收口与 4 级父子优先级（`pr-01`、`pr-02`）** | `extract_trace_headers`、`propagate_attributes`、`Observation`、`client.observation`/`async_observation`、`client.tracer`、`BaggageSessionSpanProcessor` | **原缺 4 级优先级 → 本次必补**：① 显式 `parent`/`trace_context`/`root=True`/显式 `context`；② Softprobe 私有 `ContextVar` Span 栈顶；③ 入站提取的 W3C `SpanContext`（优先于客户 B3/OTel 活跃 Span，保 Browser→Python 边）；④ 动态只读客户全局活跃 OTel Span（不改客户全局 context）；⑤ 建新根；`baggage(sp.session.id)` 独立合并传递 |
| **6** | **出站 `traceparent` 礼让不覆盖 + W3C `baggage` 安全转发（单次解码 + ASCII key 重编码 + 180/4096/8192 截断）** | `inject_trace_headers`、`build_outgoing_softprobe_headers`、`wrap_propagator` | **原有覆写漏洞 → 本次必补**：① 已有合法 `traceparent`（含未来 W3C `01..fe` 版本）绝不覆盖，仍合并 `tracestate(sp=)`/`baggage`/`X-SP-Replay-Sig`；② 全零/畸形或带尾缀 `00-...-junk` 可安全替换；③ `inject_trace_headers()` 安全转发入站 + `otel_context.get_current()` 客户 baggage（`%E7%A7%9F=1` 纯 ASCII 重编码、180/4096/8192 截断且 `sp.session.id` 置首）；④ 显式 `context` / `wrap_propagator` 默认 `forward_all_baggage=False` 不外泄 trace-only 传播器中的客户 OTel baggage |
| **7** | **客户已有 Python OTel 显式集成接口**：`wrap_propagator(customer_propagator)` 与 `create_softprobe_span_processor()` | 已有 `TracerProvider` / FastAPI / Flask / httpx OTel 插桩的 Python 应用、`softprobe.__init__` | **原无 → 本次必补**：① `wrap_propagator(b3_propagator)` 在 `extract` 挂 OTel ContextKey 透传回放态与 `X-SP-Replay-Sig`（无需调用 `extract_trace_headers`、跨非 W3C B3 `traceId` 不断链），`inject` 缓冲合并单次写 `tracestate`/`baggage`/`X-SP-Replay-Sig` 兼容 append-only setter；② `create_softprobe_span_processor()` 挂入客户 `TracerProvider` 正确打 `sp.session.id` 与 `sp.*` 关联属性（`sp.upstream.sid` 仅打在入口 Span） |
| **8** | **既有消费者兼容性与类型/异步安全**（`langchain.py`、`openai.py`、`test_baggage_propagation.py`、`test_client.py`、`asyncio` 并发任务隔离） | 全仓 `src/softprobe/*`、`tests/*`、`mypy --strict` | 既有 8 个测试文件全量回归 + `asyncio.gather` 并发任务隔离测试 + `mypy --strict` 零错误 |

---

## 二、跨语言对齐表（对照 `softprobe-js` PR 1a & `sp-agent-java` `origin/feat/fulllink`）

| 能力 | `sp-agent-java` (`origin/feat/fulllink`) | `softprobe-js` (`#66`) | `softprobe-py`（本 PR） |
|---|---|---|---|
| `sp=` 已知子键 `mode/tid/rid/cs/sid/sg/fl/dp` | ✅ | ✅ | ✅ |
| 未知子键无损保留（含无值 flag `xflag` 与 `xempty:`） | 仅已知键 | ✅ | ✅ |
| W3C 32 条 / 512B（先裁 >128B 外家）永不丢 `sp=` | ✅ | ✅ | ✅ |
| `X-SP-Replay-Sig` 服务端原样透传 | 验签入口 | ✅ | ✅ |
| 独立私有上下文不污染客户全局 OTel | JVM 字节码独立 | 独立 `AsyncLocalStorage` | 独立 `ContextVar`（线程 & `asyncio` 原生隔离） |
| 4 级父子优先级 + `root=True` 传递隔离 | 服务端规则 | ✅ | ✅ |
| `wrap_propagator` + `create_softprobe_span_processor` | N/A | ✅ | ✅ |
| `baggage` 单次解码 + ASCII key 重编码 + 180/4096/8192 | 只读 | ✅ | ✅ |

---

## 三、全仓消费者影响矩阵（grep 实证）

- `src/softprobe/client.py`：封装 `self._runtime.tracer` 为 `_SoftprobeTracer`（读写私有 `ContextVar`），透传 `root: bool = False`
- `src/softprobe/observation.py`：`Observation.attach()` / `end()` 改用私有 `ContextVar` 栈 Token，绝不调用 `otel_context.attach`；支持 `root: bool = False` 与 `is_detached_root` 沿 `parent` 传递继承
- `src/softprobe/langchain.py`：仅调用 `propagate_attributes(...)`，零破坏性变更
- `src/softprobe/openai.py`：调用 `client.generation(...)` / `client.start_generation(...)`，自动受益于私有 `ContextVar` 不再污染客户全局 OTel context
- `src/softprobe/__init__.py`：新增导出 `SP_REPLAY_SIG_HEADER`、`SpTraceState`、`build_outgoing_softprobe_headers`、`create_softprobe_propagator`、`create_softprobe_span_processor`、`decode_sp_trace_state`、`encode_sp_trace_state`、`extract_sp_vendor_entry`、`is_sp_replay_mode`、`is_valid_w3c_span_id`、`is_valid_w3c_trace_id`、`merge_sp_trace_state`、`upsert_sp_trace_state_header`、`wrap_propagator`
