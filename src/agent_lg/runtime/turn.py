"""跑一轮 agent 的前端无关入口。

当前形态是无状态 async generator 函数 `run_turn`。

何时升级到 Runtime 类的触发信号——出现任一个就升级：
- 需要给每轮 agent 绑独立的 cancel token（Phase 1.5 取消机制）
- 需要在 runtime 实例上累计 metrics（per-thread token 用量 / 平均延迟）
- 需要往 runtime 上挂事件钩子（on_turn_start / on_turn_end）

机械重构路径：把 `run_turn(app, ...)` 的参数搬进 `Runtime.__init__`，
函数体改 `self.app.astream_events(...)`，调用方从 `run_turn(app, prompt)`
改 `runtime.run(prompt)`。测试同步从 `test_turn.py` 改 `test_runtime.py`。

详见 mydocs/specs/2026-05-31-runtime-design.md § 未来扩展。

2026-05-31 起：注入 recursion_limit（来自 settings）；接 GraphRecursionError
往 transcript 追加补偿 Parts（孤儿 ToolResult + AssistantText + TurnEnd）
回 state（仅在有 thread_id 时）。
设计见 mydocs/specs/2026-05-31-message-stream-layering-design.md §5.2。
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any, AsyncIterator, Literal, Protocol, cast

from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from agent_lg.config.settings import get_settings
from agent_lg.archive import NullWriter
from agent_lg.archive.store import SessionStore, SessionWriter
from agent_lg.context.assembly import build_turn_inputs
from agent_lg.runtime.cancellation import (
    CancellationToken,
    _SENTINEL,
    _set_current_token,
)
from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    FilePart,
    INTERRUPTED_TOOL_MARKER,
    Part,
    ToolResult,
    Transcript,
    TurnEnd,
)
from agent_lg.utils.event_log import EventLogSink, open_session
from agent_lg.runtime.recursion import RuntimeRecursionConfig


# 哪些节点 on_chain_end 时尝试归档 transcript。新增节点必须扩这里——
# 否则该节点产生的 Part 不会被归档（集成测试守这个契约）。
# "LangGraph" 是顶层图自身的 on_chain_end，作为保底——前面节点的 snapshot
# 可能还没看到本 superstep 的提交，顶层结束时一定能拿到完整 transcript。
_ARCHIVE_NODE_NAMES = frozenset(
    {"call_llm", "tools", "reflect", "compact", "LangGraph"}
)


class RecursionCompensator(Protocol):
    """递归撞顶补偿回调协议(spec §2.1)。

    实现方(默认在 run_turn 里注入 `_emit_recursion_compensation` 的 partial)
    负责:
    - 若 thread_id 非 None:从 checkpoint 抽当前 transcript,补写 orphan
      ToolResult + AssistantText(友好文案)+ TurnEnd(reason=recursion_limit)
    - 返回一个 `on_recursion_limit` 合成事件 dict,供 run_agent_stream yield
      给下游 renderer

    Args:
        app: 已编译的 graph
        config: astream_events 的 config(含 configurable.thread_id 与
            recursion_limit)
        thread_id: 可选;None 时不做 aupdate_state(oneshot 语义)
        reason: `grants_exhausted` 或 `hard_ceiling`
        step: 当前 checkpoint step(从 aget_state metadata 拿;拿不到传 0)
        soft_limit: 原始 soft_limit(用于友好文案)

    Returns:
        `{"event": "on_recursion_limit", "data": {...}}` 合成事件
    """

    async def __call__(
        self,
        *,
        app: CompiledStateGraph,
        config: dict[str, object],
        thread_id: str | None,
        reason: Literal["grants_exhausted", "hard_ceiling"],
        step: int,
        soft_limit: int,
    ) -> dict[str, object]:
        ...


class CancelCompensator(Protocol):
    """取消补偿回调协议(spec §2.1)。

    实现方(默认在 run_turn 里注入 `_emit_cancel_compensation` 的 partial)
    负责:
    - 从 checkpoint 抽当前 transcript,补写 orphan ToolResult
      (`[CANCELLED] ...`)+ Cancelled(reason)+ TurnEnd(reason=cancelled)
    - 无返回值(run_agent_stream 用固定的 `on_cancelled` 合成事件通知
      下游,不由 compensator 提供)

    必须从 except / finally 分支调用 —— asyncio cancel 信号只投递一次,
    补偿 await 不会被二次中断。

    Args:
        app: 已编译的 graph
        config: astream_events 的 config
        reason: 取消原因字符串(默认 `user_interrupt`)
    """

    async def __call__(
        self,
        *,
        app: CompiledStateGraph,
        config: dict[str, object],
        reason: str,
    ) -> None:
        ...


async def _archive_from_event(
    writer: SessionWriter,
    ev: dict[str, Any],
    app: CompiledStateGraph,
    config: dict[str, Any],
) -> None:
    """节点 on_chain_end 后从 checkpoint 拿全量 transcript 喂 writer。

    on_chain_end[node] 触发时 checkpoint 未必已经包含本节点 delta，所以
    取 snapshot 拿到的可能是上一个 superstep 的状态——但 SessionWriter
    (ArchiveWriter) 用 _last_id 水位做幂等差量写入，多余的旧 snapshot 不会重复 append。
    最终 on_chain_end[LangGraph]（顶层图）一定能看到完整 transcript，作为
    保底。

    NullWriter 直接早返：oneshot 模式没 checkpointer，aget_state 会抛。
    """
    if isinstance(writer, NullWriter):
        return
    snapshot: Any = await app.aget_state(config)
    transcript = snapshot.values.get("transcript", []) or []
    if transcript:
        writer.append_diff(transcript)


def _recursion_limit_text(limit: int) -> str:
    """Friendly user-facing message for recursion-limit interruption.

    抽成函数以保证 transcript 里 AssistantText 的 content 与 on_recursion_limit
    合成事件的 data.content 永远是同一份字符串字面量。
    """
    return (
        f"⚠️ 已达最大推理步数（{limit} 步），"
        "本轮中止。请缩小任务范围或分步提问。"
    )


async def _write_compensation(
    app: CompiledStateGraph,
    config: dict[str, Any],
    archive_writer: SessionWriter,
    *,
    orphan_content: str,
    orphan_status: Literal["cancelled", "error"],
    closing_parts: list[Part],
) -> None:
    """补偿骨架:孤儿扫描 → 造补偿 Parts → aupdate_state → append_diff。

    cancel / recursion 两种中止场景共用此骨架,只传差异:
    - orphan_content / orphan_status: 孤儿 ToolResult 的文案与状态
    - closing_parts: 收尾 Part 序列
      (cancel=[Cancelled, TurnEnd]; recursion=[AssistantText, TurnEnd])

    调用方保证已判定 thread_id 非 None(补偿要写 checkpoint)。
    本函数不吞异常 —— 与原两处 _emit_* 一致:cancel 由 caller 的 except 兜
    (turn 内核 / 外壳);recursion 由 _emit_recursion_compensation 自身
    try/except 兜。
    """
    snapshot: Any = await app.aget_state(config)
    transcript: list[Part] = snapshot.values.get("transcript", []) or []
    compensation_parts: list[Part] = []
    for orphan in Transcript.from_parts(transcript).orphan_tool_calls():
        compensation_parts.append(
            ToolResult(
                tool_call_id=orphan.tool_call_id,
                tool_name=orphan.tool_name,
                content=orphan_content,
                status=orphan_status,
            )
        )
    compensation_parts.extend(closing_parts)
    await app.aupdate_state(config, {"transcript": compensation_parts})
    updated: Any = await app.aget_state(config)
    archive_writer.append_diff(updated.values.get("transcript", []) or [])


async def _emit_cancel_compensation(
    app: CompiledStateGraph,
    config: dict[str, Any],
    archive_writer: SessionWriter,
    *,
    reason: str,
) -> None:
    """中断补偿:孤儿 ToolResult(cancelled)+ Cancelled + TurnEnd(cancelled)。

    骨架见 _write_compensation。必须从 except / finally 分支调用 ——
    asyncio 取消信号只投递一次,补偿 await 不会被二次中断。调用方负责重新 raise。

    设计见 mydocs/specs/2026-06-04-cancel-compensation-design.md。
    """
    await _write_compensation(
        app,
        config,
        archive_writer,
        orphan_content=INTERRUPTED_TOOL_MARKER,
        orphan_status="cancelled",
        closing_parts=[Cancelled(reason=reason), TurnEnd(reason="cancelled")],
    )


async def _emit_recursion_compensation(
    app: CompiledStateGraph,
    config: dict[str, Any],
    archive_writer: SessionWriter,
    *,
    thread_id: str | None,
    reason: Literal["grants_exhausted", "hard_ceiling"],
    step: int,
    soft_limit: int,
) -> dict[str, Any]:
    """硬退补偿: 孤儿 ToolResult(error)+ AssistantText + TurnEnd(recursion_limit)。

    骨架见 _write_compensation。spec §4.2 / §8: aget_state 失败时跳过补偿
    Parts, 只 yield 合成事件(thread_id is None 亦不写补偿)。

    Returns:
        synthetic event dict {"event": "on_recursion_limit", "data": {...}}
    """
    friendly_text = _recursion_limit_text(soft_limit)
    if thread_id is not None:
        try:
            await _write_compensation(
                app,
                config,
                archive_writer,
                orphan_content="[工具调用未执行：本轮被中止]",
                orphan_status="error",
                closing_parts=[
                    AssistantText(content=friendly_text),
                    TurnEnd(reason="recursion_limit"),
                ],
            )
        except Exception as exc:  # noqa: BLE001
            import logging

            logging.getLogger(__name__).warning(
                "recursion compensation failed: %s", exc
            )
    return {
        "event": "on_recursion_limit",
        "data": {
            "content": friendly_text,
            "reason": reason,
            "step": step,
        },
    }


async def run_agent_stream(
    app: CompiledStateGraph,
    inputs: dict[str, object] | None,
    config: dict[str, object],
    *,
    token: CancellationToken | None = None,
    recursion_config: RuntimeRecursionConfig | None = None,
    on_recursion_compensate: RecursionCompensator | None = None,
    on_cancel_compensate: CancelCompensator | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """跑一个 CompiledStateGraph,吐 astream_events(v2) 事件流。支持续杯。

    与 run_turn 的关系: run_turn 是"外壳"(archive + sink + InputSource
    联动),run_agent_stream 是"内核"(纯 graph 事件流 + 续杯 + 取消补偿)。
    Phase 2B subagent executor(mydocs/specs/2026-07-08-subagent-design.md
    §2.6)直接调本函数,避免与 run_turn 长两套 recursion/cancel 补偿代码。

    Args:
        app: 已编译的 graph(来自 build_react_graph 等工厂)。
        inputs: 首段 astream_events 的 input;续杯路径 caller 若用 None
            则 resume from checkpoint。**caller 负责把用户输入转成
            initial_react_state 或类似结构**;本函数不做输入包装。
        config: astream_events 的 config dict。**caller 负责设置
            recursion_limit / configurable.thread_id**;本函数不 mutate
            config 的顶层字段(续杯时会临时改 `config["recursion_limit"]`
            为 `extension_size`,这是原 run_turn 的既有行为)。
        token: 可选 CancellationToken。None 时用 _SENTINEL(永不 cancel)。
            通过 _set_current_token 注入 ContextVar,工具入口 current_token()
            拿到。
        recursion_config: 可选续杯配置。None 时从 settings 构造即用即弃实例
            (与 run_turn 语义一致)。**caller 负责决定生命周期**(REPL 由
            Repl 实例持有跨轮共享;oneshot 每次即用即弃)。
        on_recursion_compensate: 递归撞顶补偿回调。None 时撞顶直接冒泡
            (调用方负责兜底 —— 主 turn 用 partial(_emit_recursion_compensation,
            archive_writer=writer),subagent 用同款但写子 transcript)。
        on_cancel_compensate: 取消补偿回调。None 时 CancelledError 直接
            向上抛,不写补偿 transcript。

    Yields:
        astream_events(v2) 的事件 dict,及合成事件 on_extension_granted /
        on_recursion_limit / on_cancelled。

    续杯语义(spec §4.2 / §8): 与 run_turn 完全一致。grants_used 在函数
    入口通过 recursion_config.reset_grants() 重置(caller 若共享
    recursion_config 需注意跨调用 semantic:run_turn 一直是这个做法)。

    设计见 mydocs/specs/2026-07-08-subagent-design.md §2.1。
    """
    _set_current_token(token if token is not None else _SENTINEL)
    cfg = recursion_config or RuntimeRecursionConfig.from_settings(get_settings())
    cfg.reset_grants()

    thread_id: str | None = None
    configurable = config.get("configurable")
    if isinstance(configurable, dict):
        raw_thread_id = configurable.get("thread_id")
        if isinstance(raw_thread_id, str):
            thread_id = raw_thread_id

    input_arg: Any = inputs  # 首段=完整 inputs;续杯=None(resume from checkpoint)
    try:
        while True:
            try:
                async for ev in app.astream_events(
                    input_arg, config=config, version="v2"
                ):
                    yield ev
                break  # 正常跑完
            except GraphRecursionError:
                # oneshot 模式无 checkpointer:resume 物理上不可能,直接红面板退。
                # spec §2.5: oneshot 跑完就退,不参与续杯。
                if thread_id is None:
                    if on_recursion_compensate is not None:
                        synthetic = await on_recursion_compensate(
                            app=app, config=config,
                            thread_id=None,
                            reason="grants_exhausted",
                            step=0,
                            soft_limit=cfg.soft_limit,
                        )
                        yield synthetic
                    break
                # 取当前 step (checkpoint metadata)
                current_step = 0
                try:
                    snap: Any = await app.aget_state(config)
                    if hasattr(snap, "metadata") and snap.metadata is not None:
                        current_step = snap.metadata.get("step", 0)
                except Exception:  # noqa: BLE001
                    pass

                # 决策 1: grants 用尽
                if cfg.grants_used >= cfg.extension_grants:
                    if on_recursion_compensate is not None:
                        synthetic = await on_recursion_compensate(
                            app=app, config=config,
                            thread_id=thread_id,
                            reason="grants_exhausted",
                            step=current_step,
                            soft_limit=cfg.soft_limit,
                        )
                        yield synthetic
                    break

                # 决策 2: 下一窗超 hard_ceiling
                if current_step + cfg.extension_size > cfg.hard_ceiling:
                    if on_recursion_compensate is not None:
                        synthetic = await on_recursion_compensate(
                            app=app, config=config,
                            thread_id=thread_id,
                            reason="hard_ceiling",
                            step=current_step,
                            soft_limit=cfg.soft_limit,
                        )
                        yield synthetic
                    break

                # 续杯: 不写 transcript, 只 yield synthetic
                cfg.grants_used += 1
                input_arg = None
                config["recursion_limit"] = cfg.extension_size
                granted = {
                    "event": "on_extension_granted",
                    "data": {
                        "grant_no": cfg.grants_used,
                        "grants_total": cfg.extension_grants,
                        "new_limit": cfg.extension_size,
                        "step": current_step,
                        "hard_ceiling": cfg.hard_ceiling,
                    },
                }
                yield granted
                continue
    except asyncio.CancelledError:
        # 用户 ^C 触发(asyncio task cancel 路径)。补偿 transcript 让下一轮 LLM
        # 知道上一轮被中止,消除跨轮孤儿 UserText 上下文污染。
        # 设计见 mydocs/specs/2026-06-04-cancel-compensation-design.md。
        if thread_id is not None and on_cancel_compensate is not None:
            try:
                await on_cancel_compensate(
                    app=app, config=config, reason="user_interrupt"
                )
            except Exception as comp_exc:  # noqa: BLE001
                import logging
                logging.getLogger(__name__).warning(
                    "cancel compensation failed: %s", comp_exc
                )
        synthetic = {
            "event": "on_cancelled",
            "data": {"reason": "user_interrupt"},
        }
        try:
            yield synthetic
        except (asyncio.CancelledError, GeneratorExit):
            pass
        raise
    except GeneratorExit:
        # 外部 caller `await gen.aclose()` 触发。CPython 通过 asyncgen finalizer
        # 异步调度到本 `aclose()`,但外壳 `run_turn` 的 `except GeneratorExit`
        # 已经同步完成过补偿 —— 若此处再调 on_cancel_compensate,会造成 transcript
        # 双写(2 条 Cancelled + 2 条 TurnEnd)+ archive 双写。
        #
        # 因此:GeneratorExit 路径下**只 raise**,由外壳独占补偿职责。
        # CancelledError 路径下仍在内核补偿(该路径无双写风险 —— 内核是 CancelledError
        # 的唯一处理点,run_turn 外壳没有对应的 except CancelledError 分支)。
        raise


async def run_turn(
    app: CompiledStateGraph,
    user_input: str,
    *,
    thread_id: str | None = None,
    token: CancellationToken | None = None,
    sink: EventLogSink | None = None,
    recursion_config: RuntimeRecursionConfig | None = None,
    history_parts: list[Part] | None = None,
    archive_thread_id: str | None = None,
    session_store: SessionStore | None = None,
    attachments: list[FilePart] | None = None,
    recall_reminder: str | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """跑一轮 agent，吐 LangGraph astream_events v2 的事件流。支持续杯。

    Args:
        app: 已编译的 graph（来自 build_react_graph 等工厂）。
        user_input: 用户原始输入字符串。runtime 内部会包成 UserText Part
            放进初始 transcript。
        thread_id: 可选 LangGraph thread 标识。REPL 模式传 UUID 维持跨轮
            checkpointer 状态；oneshot 模式不传（无状态）。
        token: 可选取消把柄。caller 持有它以便 cancel 当前 turn。
            None 时 runtime 不 set ContextVar，工具拿到的是 sentinel
            （永不 cancel）——oneshot 模式走这条路。
        sink: 可选外部 EventLogSink。REPL 模式由 run_repl 在启动时创建并跨轮
            共享（一次启动一个文件）；None 时自建一个临时 sink（oneshot / 测试）。
        recursion_config: 可选续杯配置。None 时从 settings 构造即用即弃实例。
            REPL 模式由 Repl 实例持有并跨轮共享（/recursion 命令可改写）。
        history_parts: 可选。web 场景传 archive 读来的全量历史 Parts(已 sanitize)。
            None(CLI)和非 None(web)两条路径的输入组装均委托给 build_turn_inputs 处理:
            None 时只本轮 UserText 入 transcript(靠 checkpoint 累积);非 None 时
            transcript = [*history_parts, 本轮 UserText],archive 只写本轮新 Part。
        archive_thread_id: 可选。archive 文件名用它(web 传稳定 session_id,与临时
            checkpoint thread_id 解耦)。None 时回退 thread_id(CLI 原行为)。
        session_store: 可选。注入的 SessionStore 实例。非 None 且 archive_tid 非 None
            时才真写归档；None 时等价不归档（NullWriter）。装配层（REPL/oneshot/web）
            按 settings.archive_enabled 决定传 JsonlSessionStore 还是不传。
        attachments: 可选媒体附件 FilePart 列表;None 时纯文字路径不变。
        recall_reminder: 可选。memory 召回结果(已含 <system-reminder> 标签)。
            非空且 settings.memory_enabled=True 时透传给 build_turn_inputs,
            追加一条 UserText 在 initial transcript 尾部(messages 尾注入路径)。
            空串 / None 时行为逐字等价。仅主 agent turn 传入此参数;
            subagent 路径(executor.run_subagent)不经 run_turn,天然不注入。

    Yields:
        astream_events v2 的事件 dict（on_chat_model_end / on_tool_end /
        on_chain_end 等），及合成事件 on_extension_granted / on_recursion_limit /
        on_cancelled。Renderer 直接消费。

    续杯语义（spec §4.2 / §8）：
        - 每次 GraphRecursionError 先看 grants_used < extension_grants 且
          step + extension_size <= hard_ceiling；两门均通则 yield
          on_extension_granted（黄面板）并以 input=None resume checkpoint；
        - 否则 yield on_recursion_limit（红面板，reason=grants_exhausted|hard_ceiling）
          + 补偿 Parts 写回 state（孤儿 ToolResult + AssistantText + TurnEnd）；
        - 续杯过程 transcript 零写入；aget_state 失败时跳过补偿 Parts 直接红面板退。

    grants_used 在 run_turn 入口重置（reset_grants()），不跨轮累计。
    Ctrl+C 优先级 > 续杯：CancelledError 不被 except GraphRecursionError 截。
    """
    settings = get_settings()
    cfg = recursion_config or RuntimeRecursionConfig.from_settings(settings)

    # memory_enabled 门控:仅主 agent turn 注入召回串;subagent 不经 run_turn 天然隔离。
    # recall_reminder 由调用方(装配层 / B6 全链路)传入;A6 只负责接线。
    _effective_recall = recall_reminder if settings.memory_enabled else None

    # 输入组装(cli/web 策略差异保留)收进 build_turn_inputs 单一权威。
    inputs, _entry_archive_parts = build_turn_inputs(
        user_input, attachments, history_parts, recall_reminder=_effective_recall
    )

    config: dict[str, Any] = {"recursion_limit": cfg.soft_limit}
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}

    # Archive:旁路只读归档。session_store 注入决定要不要真写(装配层按
    # settings.archive_enabled 选 Jsonl/Null store);archive_tid 仍决定文件名/thread。
    # 新增节点时必须扩 _ARCHIVE_NODE_NAMES 白名单——否则该节点产生的 Part 不会被归档。
    archive_tid = archive_thread_id or thread_id
    archive_writer: SessionWriter
    if session_store is not None and archive_tid is not None:
        archive_writer = session_store.writer(archive_tid)
        archive_writer.ensure_session(initial_user_input=user_input)
        archive_writer.append_new(_entry_archive_parts)
    else:
        archive_writer = NullWriter()

    _own_sink = sink is None
    _sink = sink if sink is not None else open_session(
        log_dir=settings.log_dir,
        enabled=settings.log_enabled,
        max_files=settings.log_max_files,
    )
    _sink.turn_start(user_input)

    # 用 partial 把 archive_writer 绑进补偿回调,让 run_agent_stream 无需
    # 认识 archive/sink 概念。签名与 RecursionCompensator / CancelCompensator
    # Protocol 完全对齐(见 spec §2.1)。
    recursion_cb = cast(
        "RecursionCompensator",
        partial(_emit_recursion_compensation, archive_writer=archive_writer),
    )
    cancel_cb = cast(
        "CancelCompensator",
        partial(_emit_cancel_compensation, archive_writer=archive_writer),
    )

    try:
        async for ev in run_agent_stream(
            app,
            inputs,
            config,
            token=token,
            recursion_config=cfg,
            on_recursion_compensate=recursion_cb,
            on_cancel_compensate=cancel_cb,
        ):
            _sink.write(ev)
            if (
                ev.get("event") == "on_chain_end"
                and ev.get("name") in _ARCHIVE_NODE_NAMES
            ):
                await _archive_from_event(archive_writer, ev, app, config)
            yield ev
    except GeneratorExit:
        # GeneratorExit(gen.aclose())无法通过 async for 传入内核——内核的
        # aclose() 是异步完成的,补偿不会及时写回 checkpoint。外壳在此直接
        # 触发补偿,保持与原 run_turn 行为一致。CancelledError 路径由内核处理。
        if thread_id is not None:
            try:
                await cancel_cb(app=app, config=config, reason="user_interrupt")
            except Exception as comp_exc:  # noqa: BLE001
                import logging
                logging.getLogger(__name__).warning(
                    "cancel compensation failed: %s", comp_exc
                )
        synthetic = {
            "event": "on_cancelled",
            "data": {"reason": "user_interrupt"},
        }
        _sink.write(synthetic)
        raise
    finally:
        if _own_sink:
            _sink.close()
