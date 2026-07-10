"""spawn_subagent 工具工厂契约测试(Phase 2B §2.7)。"""

from __future__ import annotations

import os

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.tools import tool

from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec
from agent_lg.tools.spawn_subagent import make_spawn_subagent_tool


def _make_settings():
    """构造测试用 Settings,绕本地 .env(与 test_executor.py 一致)。"""
    from agent_lg.config.settings import Settings
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )


def _make_registry_with_two_specs() -> SubAgentRegistry:
    r = SubAgentRegistry()
    r.register(SubAgentSpec(
        name="researcher",
        description="研究员 subagent,做只读调研",
        allowed_tools=frozenset({"read_file"}),
        system_prompt="你是研究员",
    ))
    r.register(SubAgentSpec(
        name="analyzer",
        description="分析员 subagent,拆解复杂任务",
        allowed_tools=frozenset({"read_file"}),
        system_prompt="你是分析员",
    ))
    return r


@tool
def _fake_read_file(path: str) -> str:
    """fake read tool."""
    return f"content of {path}"


def test_make_spawn_subagent_tool_returns_basetool() -> None:
    """工厂返回 BaseTool 实例,name='spawn_subagent'。"""
    from langchain_core.tools import BaseTool

    settings = _make_settings()
    registry = _make_registry_with_two_specs()
    fake_llm = FakeMessagesListChatModel(responses=[])

    tool_obj = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=[_fake_read_file],
        settings=settings,
        llm=fake_llm,
    )
    assert isinstance(tool_obj, BaseTool)
    assert tool_obj.name == "spawn_subagent"


def test_description_lists_all_registered_specs() -> None:
    """tool description 动态列出 registry 里所有 spec 的 name + description。"""
    settings = _make_settings()
    registry = _make_registry_with_two_specs()
    fake_llm = FakeMessagesListChatModel(responses=[])

    tool_obj = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=[_fake_read_file],
        settings=settings,
        llm=fake_llm,
    )
    desc = tool_obj.description
    # 两个 name 都在
    assert "researcher" in desc
    assert "analyzer" in desc
    # description 段(部分)也在
    assert "研究员" in desc
    assert "分析员" in desc
    # 有引导语("何时用" 或类似)
    assert "何时用" in desc or "适合" in desc or "启动一个 subagent" in desc


def test_empty_registry_raises_valueerror() -> None:
    """registry 为空时抛 ValueError —— 装配层不应装 spawn_subagent。"""
    settings = _make_settings()
    empty_registry = SubAgentRegistry()
    fake_llm = FakeMessagesListChatModel(responses=[])

    with pytest.raises(ValueError, match="no subagent registered"):
        make_spawn_subagent_tool(
            subagent_registry=empty_registry,
            main_tools=[_fake_read_file],
            settings=settings,
            llm=fake_llm,
        )


def test_tool_args_schema_has_agent_name_and_prompt() -> None:
    """生成的工具 args_schema 应含 agent_name / prompt 两个字段。"""
    settings = _make_settings()
    registry = _make_registry_with_two_specs()
    fake_llm = FakeMessagesListChatModel(responses=[])

    tool_obj = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=[_fake_read_file],
        settings=settings,
        llm=fake_llm,
    )
    # args_schema 是 pydantic model class,fields 应含 agent_name + prompt
    schema = tool_obj.args_schema
    if schema is None:
        # 若 langchain-core 用另一种模式(比如 args dict),尝试拿 args
        assert set(tool_obj.args.keys()) >= {"agent_name", "prompt"}
    else:
        fields = set(schema.model_fields.keys())  # pydantic v2
        assert "agent_name" in fields
        assert "prompt" in fields


async def test_tool_invocation_calls_run_subagent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """工具被调时,内部调 run_subagent 并透传参数。"""
    settings = _make_settings()
    registry = _make_registry_with_two_specs()
    fake_llm = FakeMessagesListChatModel(responses=[])

    captured: dict[str, object] = {}

    async def fake_run_subagent(*, agent_name, prompt, **_kw):
        captured["agent_name"] = agent_name
        captured["prompt"] = prompt
        return f"<task_result agent={agent_name!r}>fake</task_result>"

    monkeypatch.setattr(
        "agent_lg.tools.spawn_subagent.run_subagent",
        fake_run_subagent,
    )

    tool_obj = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=[_fake_read_file],
        settings=settings,
        llm=fake_llm,
    )
    result = await tool_obj.ainvoke({
        "name": "spawn_subagent",
        "args": {"agent_name": "researcher", "prompt": "task X"},
        "type": "tool_call",
        "id": "tc-test",
    })

    assert captured["agent_name"] == "researcher"
    assert captured["prompt"] == "task X"
    # ToolCall 格式调用时 ainvoke 返回 ToolMessage；取 content 断言
    content = result.content if hasattr(result, "content") else str(result)
    assert "fake" in content
