"""真 LangGraph + fake LLM 跑续杯路径(不开 E2E,只验图行为)。

钉死契约：
- soft=5 / grants=2 / size=5：LoopingLLM 每次都发同一 tool_call；
  图应 yield 恰好 2 次 on_extension_granted 事件、1 次 on_recursion_limit 事件；
- on_recursion_limit.data.reason == "grants_exhausted"
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.runtime import run_turn
from agent_lg.runtime.recursion import RuntimeRecursionConfig


class _LoopingLLM(FakeMessagesListChatModel):
    """每次调用都返回一个唯一 id 的 tool_call，制造无限循环。

    FakeMessagesListChatModel 本身会循环单条 response，但 ToolNode 需要
    tool_call_id 在当前 messages 窗口内唯一，所以我们在 _generate 里
    动态注入递增 id。
    """

    _counter: int = 0

    def __init__(self, **kwargs: Any) -> None:
        # 初始占位 response；实际在 _generate 里覆盖
        super().__init__(
            responses=[AIMessage(content="placeholder")],
            **kwargs,
        )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        type(self)._counter += 1
        call_id = f"call_{type(self)._counter:04d}"
        reply = AIMessage(
            content="",
            tool_calls=[
                {
                    "id": call_id,
                    "name": "echo",
                    "args": {"text": "continue"},
                }
            ],
        )
        from langchain_core.outputs import ChatGeneration, ChatResult

        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


@tool
async def echo(text: str) -> str:
    """Echo the input."""
    return f"echoed: {text}"


async def test_real_graph_extends_then_hits_grants_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """soft=5 / grants=2 / size=5：真图跑 LoopingLLM，
    断言恰好 2 次 on_extension_granted、1 次 on_recursion_limit。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    # 重置计数器，避免多次运行测试时 id 累积
    _LoopingLLM._counter = 0

    llm = _LoopingLLM()
    app = build_react_graph(
        llm=llm,
        tools=[echo],
        checkpointer=InMemorySaver(),
    )
    cfg = RuntimeRecursionConfig(
        soft_limit=5, extension_grants=2, extension_size=5, hard_ceiling=100
    )
    events = [
        ev async for ev in run_turn(
            app, "loop please", thread_id="t-ext-e2e", recursion_config=cfg
        )
    ]
    granted = [ev for ev in events if ev.get("event") == "on_extension_granted"]
    rl = [ev for ev in events if ev.get("event") == "on_recursion_limit"]
    assert len(granted) == 2, f"期望 2 次续杯, 实际 {len(granted)}"
    assert len(rl) == 1, f"期望 1 次红面板, 实际 {len(rl)}"
    assert rl[0]["data"]["reason"] == "grants_exhausted", (
        f"期望 grants_exhausted, 实际 {rl[0]['data']['reason']}"
    )
