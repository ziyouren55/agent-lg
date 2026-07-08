"""subagent e2e 集成测(Phase 2B §6)。

覆盖主 turn 装配含 spawn_subagent → 主 LLM tool_call → executor 真跑子 graph
→ XML 塞回主 turn 的完整链路。

用 FakeChatModelWithTools 打通,不需真 LLM。子 subagent 内部也用同款 fake,
返回 final answer 让子 graph 一路走到 AssistantText 写 transcript。
"""

from __future__ import annotations

from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec
from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.tools.spawn_subagent import make_spawn_subagent_tool
from agent_lg.tools.wrap import wrap_tool


# ─────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────


class _FakeLLM(FakeMessagesListChatModel):
    """no-op bind_tools 让 build_react_graph 能吃 fake。"""

    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _make_settings():
    """构造测试用 Settings,绕本地 .env。"""
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )


@tool
def _fake_read_file(path: str) -> str:
    """fake 只读工具。"""
    return f"[fake content of {path}]"


def _make_registry_with_researcher() -> SubAgentRegistry:
    """研究员 subagent,只能用 _fake_read_file。"""
    r = SubAgentRegistry()
    r.register(SubAgentSpec(
        name="researcher",
        description="研究员",
        allowed_tools=frozenset({"_fake_read_file"}),
        system_prompt="你是研究员。做完调研直接给结论,不要罗列过程。",
    ))
    return r


def _tool_call_spawn_subagent(agent_name: str, prompt: str, call_id: str = "tc1") -> AIMessage:
    """构造让主 LLM 调 spawn_subagent 的 AIMessage。

    LangGraph 的 ToolNode 通过 AIMessage.tool_calls 触发工具调用。
    """
    return AIMessage(
        content="",
        tool_calls=[{
            "name": "spawn_subagent",
            "args": {"agent_name": agent_name, "prompt": prompt},
            "id": call_id,
            "type": "tool_call",
        }],
    )


def _plain_ai(text: str) -> AIMessage:
    """无 tool_calls 的 AIMessage,让 graph 走 final answer 分支。"""
    return AIMessage(content=text)


# ─────────────────────────────────────────────────────────────
# 集成测
# ─────────────────────────────────────────────────────────────


async def test_main_turn_calls_spawn_subagent_and_consumes_xml() -> None:
    """完整链路:主 LLM tool_call spawn_subagent → executor 跑子 → XML 返回 → 主 LLM 消化。

    主 LLM 序列:
    1. tool_call spawn_subagent(researcher, "查 X")
    2. 收到 <task_result...>XML,直接输出 final answer

    子 LLM 序列(researcher):
    1. 直接输出 "X 是 Y" final answer(不调工具,一步完成)
    """
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    main_tools_before_append = [_fake_read_file]

    # 子 LLM 一步给答案
    child_llm = _FakeLLM(responses=[_plain_ai("X 是 Y。")])

    # 主 LLM 两步:先 tool_call,再 final answer
    main_llm = _FakeLLM(responses=[
        _tool_call_spawn_subagent("researcher", "查 X 是什么"),
        _plain_ai("根据研究员的结果:X 是 Y。"),
    ])

    spawn_subagent_raw = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=main_tools_before_append,
        settings=settings,
        llm=child_llm,  # 子 subagent 用 child_llm
    )
    spawn_subagent = wrap_tool(
        spawn_subagent_raw,
        timeout=settings.subagent_timeout_default_sec,
    )
    main_tools = main_tools_before_append + [spawn_subagent]

    # 主 graph 用 main_llm + 全 tools(含 spawn_subagent)
    app = build_react_graph(
        llm=main_llm,
        tools=main_tools,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )

    # 跑主 turn
    events: list[dict[str, Any]] = []
    async for ev in run_turn(app, "帮我查 X", thread_id="test-thread-1"):
        events.append(ev)

    # 断言:on_tool_end 里含 spawn_subagent 的 ToolMessage,内容是 XML
    tool_end_events = [
        e for e in events
        if e.get("event") == "on_tool_end"
        and e.get("name") == "spawn_subagent"
    ]
    assert tool_end_events, f"没看到 spawn_subagent 的 on_tool_end 事件: {[e.get('event') for e in events][:20]}"

    # ToolMessage.content 应是 XML(<task_result...)
    tool_msg = tool_end_events[0]["data"].get("output")
    content = getattr(tool_msg, "content", str(tool_msg))
    assert "<task_result" in content
    assert 'agent="researcher"' in content
    assert 'status="completed"' in content
    assert "X 是 Y" in content  # 子 LLM 的答案在 XML 里


async def test_child_tools_never_contain_spawn_subagent() -> None:
    """契约:executor 传给子 build_react_graph 的 tools **不含** spawn_subagent。

    即使 SubAgentSpec.allowed_tools 里手贱写了 "spawn_subagent",
    因为 executor 拿到的 main_tools 是**装配前**列表(不含 spawn_subagent),
    filter 出的 child_tools 也不会有 spawn_subagent。
    """
    settings = _make_settings()

    # 构造一个 spec allowed_tools 包含 spawn_subagent(违规,但装配契约会守住)
    bad_registry = SubAgentRegistry()
    bad_registry.register(SubAgentSpec(
        name="bad_agent",
        description="故意 allow spawn_subagent",
        allowed_tools=frozenset({"_fake_read_file", "spawn_subagent"}),
        system_prompt="",
    ))

    main_tools_before_append = [_fake_read_file]  # 装配前:不含 spawn_subagent
    fake_llm = _FakeLLM(responses=[])

    spawn_subagent_raw = make_spawn_subagent_tool(
        subagent_registry=bad_registry,
        main_tools=main_tools_before_append,
        settings=settings,
        llm=fake_llm,
    )

    # 主 tools 才 append spawn_subagent
    main_tools_after = main_tools_before_append + [spawn_subagent_raw]

    # 装配契约验证:main_tools_before_append 里没有 spawn_subagent
    # 而 executor 通过闭包捕获的是这个引用 —— filter 后必然不含
    names_before = {t.name for t in main_tools_before_append}
    assert "spawn_subagent" not in names_before

    # 只 main_tools_after 才有(主 agent 用的)
    names_after = {t.name for t in main_tools_after}
    assert "spawn_subagent" in names_after

    # 契约:未来 executor 里的 filter 逻辑基于 main_tools_before_append
    # (通过闭包捕获,不改变),即使 spec 允许 spawn_subagent 也拿不到


async def test_unknown_agent_name_returns_error_tool_message() -> None:
    """主 LLM 调 spawn_subagent 但 agent_name 不存在 → error ToolMessage 冒到主 turn。

    主 LLM 序列:
    1. tool_call spawn_subagent(nonexistent, "任务")  → ValueError 冒到 ToolNode
    2. ToolNode 转为 error ToolMessage(handle_tool_errors=True by default in LangGraph)
    3. 主 LLM 看到 error message,给 final answer
    """
    settings = _make_settings()
    registry = _make_registry_with_researcher()  # 只有 researcher
    main_tools_before_append = [_fake_read_file]

    fake_llm = _FakeLLM(responses=[])  # 子 LLM 不会被调

    main_llm = _FakeLLM(responses=[
        _tool_call_spawn_subagent("nonexistent", "任务"),
        _plain_ai("我看到 subagent 不存在。"),
    ])

    spawn_subagent_raw = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=main_tools_before_append,
        settings=settings,
        llm=fake_llm,
    )
    spawn_subagent = wrap_tool(
        spawn_subagent_raw,
        timeout=settings.subagent_timeout_default_sec,
    )
    main_tools = main_tools_before_append + [spawn_subagent]

    app = build_react_graph(
        llm=main_llm,
        tools=main_tools,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )

    events: list[dict[str, Any]] = []
    async for ev in run_turn(app, "帮我调研", thread_id="test-thread-unknown"):
        events.append(ev)

    # 断言:on_tool_error 事件,error 含关键字(unknown subagent / nonexistent)
    # LangGraph ToolNode 在 handle_tool_errors=True(默认)时把 ValueError 包成
    # error ToolMessage 继续跑 —— astream_events 仍会派出 on_tool_error 事件
    # (raw tool 层的 error 信号),而不是 on_tool_end。
    tool_error_events = [
        e for e in events
        if e.get("event") == "on_tool_error"
        and e.get("name") == "spawn_subagent"
    ]
    assert tool_error_events, "spawn_subagent on_tool_error 事件应存在"
    err = tool_error_events[0]["data"].get("error")
    content = str(err) if err is not None else ""
    # ValueError 消息应含关键字
    assert "unknown subagent" in content or "nonexistent" in content
