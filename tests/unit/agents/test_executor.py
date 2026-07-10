"""run_subagent 单元测试(Phase 2B §2.6)。

用 FakeChatModel 打通 executor,不依赖真 LLM。覆盖:
- completed / recursion_exhausted / exception / unknown_agent_name 4 分支
- last_text 从 transcript 抽取
- XML 格式化 + reason 转义
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError

from agent_lg.agents.executor import (
    _extract_last_assistant_text,
    _format_result_xml,
    _short_traceback,
    run_subagent,
)
from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec
from agent_lg.transcript.parts import AssistantText, ToolCall
from tests.unit.graphs._fakes import FakeChatModelWithTools


# ─────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────


def _make_settings():
    """构造测试用 Settings。

    用 Settings(_env_file=None, ...) 绕过 .env 文件,避免本地 LLM_API_PROVIDER
    与测试填的 LLM_MODEL_PROVIDER 校验冲突。
    """
    from agent_lg.config.settings import Settings
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )


def _make_registry_with_researcher() -> SubAgentRegistry:
    """构造含 researcher 的 registry。"""
    r = SubAgentRegistry()
    r.register(SubAgentSpec(
        name="researcher",
        description="研究员",
        allowed_tools=frozenset({"noop_tool"}),
        system_prompt="你是研究员",
    ))
    return r


def _make_fake_tool():
    """一个最小的 noop 工具(不实际调用,只让 allowed_tools filter 有东西留)。"""
    from langchain_core.tools import tool

    @tool
    def noop_tool(x: str) -> str:
        """noop tool for testing."""
        return f"noop: {x}"

    return noop_tool


# ─────────────────────────────────────────────────────────────
# 单元测试
# ─────────────────────────────────────────────────────────────


def test_format_result_xml_completed() -> None:
    """XML 完成态格式:含 task_id / agent / status / content。"""
    xml = _format_result_xml(
        task_id="abc12345",
        agent_name="researcher",
        status="completed",
        reason=None,
        content="研究完成:X 用于 Y",
    )
    assert 'task_id="abc12345"' in xml
    assert 'agent="researcher"' in xml
    assert 'status="completed"' in xml
    assert "reason" not in xml  # None 时不出现
    assert "研究完成:X 用于 Y" in xml
    assert xml.startswith("<task_result ")
    assert xml.rstrip().endswith("</task_result>")


def test_format_result_xml_with_reason_escapes_quotes() -> None:
    """XML 里 reason 字段:& 和 " 要转义,防止 XML 断裂。"""
    xml = _format_result_xml(
        task_id="tid",
        agent_name="researcher",
        status="error",
        reason='timeout: after 300s & retry "aborted"',
        content="partial",
    )
    # & 转义
    assert "&amp;" in xml
    # " 转义
    assert "&quot;" in xml
    # 原始未转义符号不应存在(除 attrs 的定界符外)
    # 判断转义是否生效:reason attr value 里不含裸 &
    assert 'reason="timeout: after 300s &amp; retry &quot;aborted&quot;"' in xml


def test_format_result_xml_truncates_long_reason() -> None:
    """reason 超过 200 字符截断,防主 LLM 上下文被吞。"""
    long_reason = "x" * 500
    xml = _format_result_xml(
        task_id="tid",
        agent_name="researcher",
        status="error",
        reason=long_reason,
        content="",
    )
    # 提取 reason 的 attr value 长度
    import re
    m = re.search(r'reason="([^"]*)"', xml)
    assert m
    reason_in_xml = m.group(1)
    # 200 字符是上限;可能因转义略变但不会 500
    assert len(reason_in_xml) <= 210


def test_short_traceback_returns_short_string() -> None:
    """_short_traceback 截断到 200 字以内,保留 exc 类型+消息。"""
    try:
        raise ValueError("some detailed error " + ("x" * 500))
    except Exception as exc:
        result = _short_traceback(exc)

    assert isinstance(result, str)
    assert len(result) <= 200
    assert "ValueError" in result


def test_extract_last_assistant_text_returns_last() -> None:
    """从 transcript 拿最后一条 AssistantText 内容。"""
    transcript = [
        AssistantText(content="first"),
        ToolCall(tool_call_id="1", tool_name="x", args={}),
        AssistantText(content="last"),
    ]
    assert _extract_last_assistant_text(transcript) == "last"


def test_extract_last_assistant_text_empty_returns_empty() -> None:
    """无 AssistantText 时返空串。"""
    transcript = [
        ToolCall(tool_call_id="1", tool_name="x", args={}),
    ]
    assert _extract_last_assistant_text(transcript) == ""


def test_extract_last_assistant_text_empty_transcript_returns_empty() -> None:
    """空 transcript 返空串。"""
    assert _extract_last_assistant_text([]) == ""


async def test_run_subagent_unknown_agent_name_raises_valueerror() -> None:
    """未知 agent_name 抛 ValueError(由 SubAgentRegistry.get 抛出)。

    ValueError 冒到 ToolNode 会被转成 error ToolMessage 喂给主 LLM,
    主 LLM 看到 available 列表可改 agent_name 重试。
    """
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]

    with pytest.raises(ValueError, match="unknown subagent"):
        await run_subagent(
            agent_name="nonexistent",
            prompt="任务",
            tool_call_id="test-tc",
            subagent_registry=registry,
            main_tools=tools,
            settings=settings,
            llm=FakeMessagesListChatModel(responses=[]),
        )


async def test_run_subagent_no_tools_left_after_filter_raises() -> None:
    """allowed_tools filter 后 child_tools 空 → ValueError。"""
    settings = _make_settings()
    registry = SubAgentRegistry()
    registry.register(SubAgentSpec(
        name="bad_agent",
        description="缺 tool 的 agent",
        allowed_tools=frozenset({"totally_unknown_tool"}),
        system_prompt="",
    ))
    tools = [_make_fake_tool()]  # 只有 noop_tool,不匹配 allowed_tools

    with pytest.raises(ValueError, match="left 0 tools"):
        await run_subagent(
            agent_name="bad_agent",
            prompt="任务",
            tool_call_id="test-tc",
            subagent_registry=registry,
            main_tools=tools,
            settings=settings,
            llm=FakeMessagesListChatModel(responses=[]),
        )


async def test_run_subagent_completed_returns_xml() -> None:
    """子 LLM 直接给 final answer → run_subagent 返回 XML completed。

    FakeChatModel 返回一个不含 tool_call 的 AIMessage,子 graph 直接进
    final answer 分支写 AssistantText,executor 抽出返回。
    """
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]

    # 子 LLM 直接回文字答案(FakeChatModelWithTools 覆写 bind_tools 为 no-op,
    # 保证 build_react_graph 内部 client.call bind_tools 不抛 NotImplementedError)
    fake_llm = FakeChatModelWithTools(responses=[
        AIMessage(content="研究结果:发现 X 用于 Y"),
    ])

    result = await run_subagent(
        agent_name="researcher",
        prompt="研究 X",
        tool_call_id="test-tc",
        subagent_registry=registry,
        main_tools=tools,
        settings=settings,
        llm=fake_llm,
    )

    assert result.startswith("<task_result ")
    assert 'status="completed"' in result
    assert 'agent="researcher"' in result
    assert "研究结果:发现 X 用于 Y" in result


async def test_run_subagent_exception_returns_error_xml() -> None:
    """子 LLM 抛异常 → status=error XML。

    FakeMessagesListChatModel 用空 responses,当图调 LLM 时会抛 IndexError。
    """
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]

    # 空 responses → 子 LLM 抛异常
    fake_llm = FakeMessagesListChatModel(responses=[])

    result = await run_subagent(
        agent_name="researcher",
        prompt="研究 X",
        tool_call_id="test-tc",
        subagent_registry=registry,
        main_tools=tools,
        settings=settings,
        llm=fake_llm,
    )

    assert 'status="error"' in result
    assert "reason=" in result  # 有具体错误原因

async def test_run_subagent_transcript_isolation() -> None:
    """子 subagent 用独立 InMemorySaver,不污染主 checkpointer。"""
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]
    fake_llm = FakeChatModelWithTools(responses=[
        AIMessage(content="done"),
    ])

    result = await run_subagent(
        agent_name="researcher",
        prompt="任务",
        tool_call_id="test-tc",
        subagent_registry=registry,
        main_tools=tools,
        settings=settings,
        llm=fake_llm,
    )
    # executor 返回后,子 saver 已经随局部变量释放
    # 这里主要断言 XML 结构完整(如果 saver 泄漏或状态错乱,前面几步会先崩)
    assert result.startswith("<task_result ")
    assert result.rstrip().endswith("</task_result>")


async def test_run_subagent_recursion_exhausted_returns_error_xml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """子 turn 撞 recursion 顶 → XML status=error reason=recursion_exhausted。"""
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]

    # 把 run_agent_stream mock 成 raise GraphRecursionError
    async def fake_stream(*_a: object, **_kw: object):
        raise GraphRecursionError("simulated recursion limit")
        yield  # pragma: no cover — make it an async gen

    monkeypatch.setattr(
        "agent_lg.agents.executor.run_agent_stream",
        fake_stream,
    )

    result = await run_subagent(
        agent_name="researcher",
        prompt="任务",
        tool_call_id="test-tc",
        subagent_registry=registry,
        main_tools=tools,
        settings=settings,
        llm=FakeMessagesListChatModel(responses=[]),
    )

    assert 'status="error"' in result
    assert "recursion_exhausted" in result


async def test_run_subagent_timeout_returns_error_xml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """子 turn timeout → XML status=error reason=timeout。"""
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]

    async def fake_stream(*_a: object, **_kw: object):
        raise asyncio.TimeoutError("simulated timeout")
        yield  # pragma: no cover

    monkeypatch.setattr(
        "agent_lg.agents.executor.run_agent_stream",
        fake_stream,
    )

    result = await run_subagent(
        agent_name="researcher",
        prompt="任务",
        tool_call_id="test-tc",
        subagent_registry=registry,
        main_tools=tools,
        settings=settings,
        llm=FakeMessagesListChatModel(responses=[]),
    )

    assert 'status="error"' in result
    assert "timeout" in result


async def test_run_subagent_cancelled_error_passes_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CancelledError 穿透 executor,不包 XML(主 turn 的 cancel_compensation 接住)。"""
    settings = _make_settings()
    registry = _make_registry_with_researcher()
    tools = [_make_fake_tool()]

    async def fake_stream(*_a: object, **_kw: object):
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    monkeypatch.setattr(
        "agent_lg.agents.executor.run_agent_stream",
        fake_stream,
    )

    with pytest.raises(asyncio.CancelledError):
        await run_subagent(
            agent_name="researcher",
            prompt="任务",
            tool_call_id="test-tc",
            subagent_registry=registry,
            main_tools=tools,
            settings=settings,
            llm=FakeMessagesListChatModel(responses=[]),
        )
