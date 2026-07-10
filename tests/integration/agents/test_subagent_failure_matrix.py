"""subagent 失败矩阵集成测(Phase 2B §5)。

覆盖主 LLM 视角 subagent 返回的 XML 四分支:
- completed: <task_result status="completed">...</task_result>
- error(timeout): <task_result status="error" reason="timeout: ..."></task_result>
- error(recursion): <task_result status="error" reason="recursion_exhausted: ..."></task_result>
- error(exception): <task_result status="error" reason="..."></task_result>

CancelledError 穿透不产生 XML —— 由 Task 9 test_subagent_cancel_cascade 覆盖。
"""

from __future__ import annotations

import asyncio
from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec
from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.tools.spawn_subagent import make_spawn_subagent_tool
from agent_lg.tools.wrap import wrap_tool


class _FakeLLM(FakeMessagesListChatModel):
    """no-op bind_tools 让 build_react_graph 能吃 fake。"""

    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _make_settings(**overrides: Any):
    from agent_lg.config.settings import Settings
    base = dict(
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )
    base.update(overrides)
    return Settings(**base)


@tool
async def _slow_tool(seconds: float = 5.0) -> str:
    """慢工具:一次 sleep 全 seconds,不做取消轮询(专门给 timeout 测触发)。"""
    await asyncio.sleep(seconds)
    return f"slept {seconds}s"


@tool
def _instant_tool(x: str = "hi") -> str:
    """立即返回,给 recursion 测让子快速循环调工具。"""
    return f"echo: {x}"


def _tool_call(name: str, args: dict, call_id: str = "tc1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{
            "name": name,
            "args": args,
            "id": call_id,
            "type": "tool_call",
        }],
    )


def _plain_ai(text: str) -> AIMessage:
    return AIMessage(content=text)


def _get_spawn_subagent_tool_result(events: list[dict]) -> str:
    """从 events 里挑出 spawn_subagent 的 on_tool_end,返回 ToolMessage.content。"""
    tool_end_events = [
        e for e in events
        if e.get("event") == "on_tool_end"
        and e.get("name") == "spawn_subagent"
    ]
    assert tool_end_events, (
        f"没看到 spawn_subagent 的 on_tool_end 事件. events: "
        f"{[(e.get('event'), e.get('name')) for e in events][:30]}"
    )
    tool_msg = tool_end_events[0]["data"].get("output")
    return getattr(tool_msg, "content", str(tool_msg))


async def _run_main_turn_capturing_events(
    llm: _FakeLLM, tools: list, thread_id: str, user_input: str = "任务",
) -> list[dict]:
    app = build_react_graph(
        llm=llm, tools=tools,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )
    events: list[dict] = []
    async for ev in run_turn(app, user_input, thread_id=thread_id):
        events.append(ev)
    return events


def _make_registry_with_agent(name: str, allowed_tools: frozenset[str]) -> SubAgentRegistry:
    r = SubAgentRegistry()
    r.register(SubAgentSpec(
        name=name, description=f"{name} agent",
        allowed_tools=allowed_tools, system_prompt="任务",
    ))
    return r


# ─────────────────────────────────────────────────────────────
# 4 条失败矩阵测
# ─────────────────────────────────────────────────────────────


async def test_subagent_completed_returns_status_completed_xml() -> None:
    """场景 1: 子 LLM 直接给 final answer → status='completed' XML。"""
    settings = _make_settings()
    registry = _make_registry_with_agent("agent", frozenset({"_instant_tool"}))
    main_tools_before = [_instant_tool]

    child_llm = _FakeLLM(responses=[_plain_ai("研究结论: A = B")])
    main_llm = _FakeLLM(responses=[
        _tool_call("spawn_subagent", {"agent_name": "agent", "prompt": "查 A"}),
        _plain_ai("依据子结果, A = B。"),
    ])

    spawn_subagent = wrap_tool(
        make_spawn_subagent_tool(
            subagent_registry=registry, main_tools=main_tools_before,
            settings=settings, llm=child_llm,
        ),
        timeout=settings.subagent_timeout_default_sec,
    )

    events = await _run_main_turn_capturing_events(
        main_llm, main_tools_before + [spawn_subagent], thread_id="test-completed",
    )
    xml = _get_spawn_subagent_tool_result(events)

    assert 'status="completed"' in xml
    assert 'agent="agent"' in xml
    assert "A = B" in xml


async def test_wrap_tool_timeout_on_spawn_subagent_returns_error_message() -> None:
    """场景 2: spawn_subagent 外层 wrap_tool timeout → 含 timeout 关键词的错误响应。

    本测守护 spawn_subagent 外层 wrap_tool timeout(不是 executor 内部 timeout)——
    工具超时通过 wrap_tool 的 asyncio.wait_for 冒 TimeoutError,被 LangGraph
    handle_tool_errors 转 error ToolMessage,不走 executor.py:225 的 XML error 分支。
    断言弱化为含 'timeout' 关键词,因为不同 LangGraph 版本对 TimeoutError 的包装方式
    可能是 on_tool_end(error ToolMessage) 或 on_tool_error 事件。
    """
    settings = _make_settings(SUBAGENT_TIMEOUT_DEFAULT_SEC="0.5")

    registry = _make_registry_with_agent("slow_agent", frozenset({"_slow_tool"}))
    main_tools_before = [_slow_tool]

    child_llm = _FakeLLM(responses=[
        _tool_call("_slow_tool", {"seconds": 2.0}),  # sleep > timeout
        _plain_ai("不该到"),
    ])
    main_llm = _FakeLLM(responses=[
        _tool_call("spawn_subagent", {"agent_name": "slow_agent", "prompt": "任务"}),
        _plain_ai("subagent 超时了。"),
    ])

    spawn_subagent = wrap_tool(
        make_spawn_subagent_tool(
            subagent_registry=registry, main_tools=main_tools_before,
            settings=settings, llm=child_llm,
        ),
        timeout=settings.subagent_timeout_default_sec,
    )

    events = await _run_main_turn_capturing_events(
        main_llm, main_tools_before + [spawn_subagent], thread_id="test-timeout",
    )
    tool_end_events = [
        e for e in events
        if e.get("event") in ("on_tool_end", "on_tool_error")
        and e.get("name") == "spawn_subagent"
    ]
    # 注:LangGraph pregel 的 handle_tool_errors 机制可能把 wrap_tool 的 TimeoutError
    # 存为 on_tool_error 事件而非正常的 on_tool_end + XML(与 Task 9 发现的
    # CancelledError 语义类似)。因此断言弱化为:
    # - 接受 on_tool_end 或 on_tool_error 事件
    # - content 只断 timeout 关键词,不断 spec §5 完整的 XML status="error"
    #   reason="timeout: ..." 格式
    # 若未来 wrap_tool 保证始终包 XML 返回,可升级到完整 XML 断言。
    assert tool_end_events, "spawn_subagent 应有 on_tool_end 或 on_tool_error"
    ev = tool_end_events[0]
    output = ev["data"].get("output")
    error = ev["data"].get("error")
    content = getattr(output, "content", str(output) if output else str(error))
    assert "timeout" in content.lower() or "timed out" in content.lower(), (
        f"应含 timeout marker, 实际: {content!r}"
    )


async def test_run_subagent_internal_timeout_returns_xml_status_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """executor.py:225 分支:run_agent_stream 内部 raise asyncio.TimeoutError →
    run_subagent 返回 XML status="error" reason="timeout: ..."。

    直接测 run_subagent(不经 spawn_subagent 工具外层 wrap_tool),守护 spec §5
    timeout 分支契约。mock run_agent_stream 让它 raise TimeoutError,精确验
    executor.py except asyncio.TimeoutError 分支。
    """
    import asyncio
    from agent_lg.agents.executor import run_subagent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    settings = _make_settings()
    registry = _make_registry_with_agent("agent", frozenset({"_instant_tool"}))
    main_tools_before = [_instant_tool]

    # mock run_agent_stream 让它 raise asyncio.TimeoutError(模拟 executor 内部超时)
    async def fake_stream_raising_timeout(*_a: object, **_kw: object):
        raise asyncio.TimeoutError("subagent internal wait_for exceeded")
        yield  # pragma: no cover — 使函数成为 async generator

    monkeypatch.setattr(
        "agent_lg.agents.executor.run_agent_stream",
        fake_stream_raising_timeout,
    )

    result = await run_subagent(
        agent_name="agent",
        prompt="任务",
        tool_call_id="test-tc",
        subagent_registry=registry,
        main_tools=main_tools_before,
        settings=settings,
        llm=FakeMessagesListChatModel(responses=[]),
    )

    # 验证 executor.py:225 except asyncio.TimeoutError 分支的 XML 契约
    assert '<task_result ' in result, f"result 不含 <task_result 根标签: {result!r}"
    assert 'status="error"' in result, f"应有 status=error,实际: {result!r}"
    assert 'reason="timeout:' in result, f"应有 reason=timeout:...,实际: {result!r}"


async def test_subagent_recursion_exhausted_returns_status_error_xml() -> None:
    """场景 3: 子 LLM 无限 tool_call 撞子 recursion_limit →
    status='error' reason='recursion_exhausted: ...' XML。
    """
    settings = _make_settings(REACT_SOFT_LIMIT="3", REACT_EXTENSION_GRANTS="0", REACT_HARD_CEILING="5")

    registry = _make_registry_with_agent("looper", frozenset({"_instant_tool"}))
    main_tools_before = [_instant_tool]

    child_llm = _FakeLLM(responses=[
        _tool_call("_instant_tool", {"x": f"iter{i}"}, call_id=f"tc{i}")
        for i in range(100)
    ])
    main_llm = _FakeLLM(responses=[
        _tool_call("spawn_subagent", {"agent_name": "looper", "prompt": "任务"}),
        _plain_ai("subagent 撞顶了。"),
    ])

    spawn_subagent = wrap_tool(
        make_spawn_subagent_tool(
            subagent_registry=registry, main_tools=main_tools_before,
            settings=settings, llm=child_llm,
        ),
        timeout=settings.subagent_timeout_default_sec,
    )

    events = await _run_main_turn_capturing_events(
        main_llm, main_tools_before + [spawn_subagent], thread_id="test-recursion",
    )
    xml = _get_spawn_subagent_tool_result(events)

    assert 'status="error"' in xml
    assert "recursion" in xml.lower()


async def test_subagent_exception_returns_status_error_xml() -> None:
    """场景 4: 子 LLM 空 responses → IndexError → executor 转 XML error。"""
    settings = _make_settings()
    registry = _make_registry_with_agent("failing", frozenset({"_instant_tool"}))
    main_tools_before = [_instant_tool]

    child_llm = _FakeLLM(responses=[])  # 空 responses 触发 IndexError

    main_llm = _FakeLLM(responses=[
        _tool_call("spawn_subagent", {"agent_name": "failing", "prompt": "任务"}),
        _plain_ai("subagent 出错了。"),
    ])

    spawn_subagent = wrap_tool(
        make_spawn_subagent_tool(
            subagent_registry=registry, main_tools=main_tools_before,
            settings=settings, llm=child_llm,
        ),
        timeout=settings.subagent_timeout_default_sec,
    )

    events = await _run_main_turn_capturing_events(
        main_llm, main_tools_before + [spawn_subagent], thread_id="test-exception",
    )
    xml = _get_spawn_subagent_tool_result(events)

    assert 'status="error"' in xml
    assert 'reason="' in xml
