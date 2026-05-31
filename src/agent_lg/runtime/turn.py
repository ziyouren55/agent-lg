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
"""

from __future__ import annotations

from typing import Any, AsyncIterator

from langgraph.graph.state import CompiledStateGraph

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

    异常处理：runtime **不 catch 任何异常**。底层 graph / LLM / 工具抛
    什么就抛什么，由调用方按场景决策——oneshot 让其冒泡到 main 走非零
    退出码（决策 #12），REPL 自己 try/except 渲染错误面板。

    ContextVar 每轮显式 set：无论调用方是否传 token，都调用
    _set_current_token（传 sentinel 或真 token），确保同一 asyncio task
    内连续跑多轮时不会让上一轮的 token 泄漏到下一轮。
    """
    _set_current_token(token if token is not None else _SENTINEL)
    inputs = initial_react_state(user_input)
    config: dict[str, Any] | None = None
    if thread_id is not None:
        config = {"configurable": {"thread_id": thread_id}}
    async for ev in app.astream_events(inputs, config=config, version="v2"):
        yield ev
