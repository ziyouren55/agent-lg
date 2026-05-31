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
写友好 AIMessage 回 state（仅在有 thread_id 时）。
设计见 mydocs/specs/2026-05-31-prune-context-design.md。
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from agent_lg.config.settings import get_settings
from agent_lg.graphs.state import initial_react_state
from agent_lg.runtime.cancellation import (
    CancellationToken,
    _SENTINEL,
    _set_current_token,
)


async def run_turn(
    app: CompiledStateGraph,
    user_input: str,
    *,
    thread_id: str | None = None,
    token: CancellationToken | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """跑一轮 agent，吐 LangGraph astream_events v2 的事件流。

    Args:
        app: 已编译的 graph（来自 build_react_graph 等工厂）。
        user_input: 用户原始输入字符串。runtime 内部会包成 HumanMessage
            放进初始 state。
        thread_id: 可选 LangGraph thread 标识。REPL 模式传 UUID 维持跨轮
            checkpointer 状态；oneshot 模式不传（无状态）。
        token: 可选取消把柄。caller 持有它以便 cancel 当前 turn。
            None 时 runtime 不 set ContextVar，工具拿到的是 sentinel
            （永不 cancel）——oneshot 模式走这条路。

    Yields:
        astream_events v2 的事件 dict（on_chat_model_end / on_tool_end /
        on_chain_end 等）。Renderer 直接消费。

    config 注入：始终包含 recursion_limit（来自 settings）；thread_id 存在
    时附加 configurable.thread_id。

    异常处理：捕获 GraphRecursionError，追加一条友好 AIMessage 写回 state
    （需 thread_id；oneshot 模式无 checkpoint，只 yield 合成事件）。其他
    异常仍由调用方处理（决策 #12）。

    ContextVar 每轮显式 set：无论调用方是否传 token，都调用
    _set_current_token（传 sentinel 或真 token），确保同一 asyncio task
    内连续跑多轮时不会让上一轮的 token 泄漏到下一轮。
    """
    _set_current_token(token if token is not None else _SENTINEL)
    settings = get_settings()
    inputs = initial_react_state(user_input)

    config: dict[str, Any] = {"recursion_limit": settings.react_recursion_limit}
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}

    try:
        async for ev in app.astream_events(inputs, config=config, version="v2"):
            yield ev
    except GraphRecursionError:
        msg = AIMessage(
            content=(
                f"⚠️ 已达最大推理步数（{settings.react_recursion_limit} 步），"
                "本轮中止。请缩小任务范围或分步提问。"
            )
        )
        if thread_id is not None:
            await app.aupdate_state(config, {"messages": [msg]})
        yield {"event": "on_recursion_limit", "data": {"message": msg}}
