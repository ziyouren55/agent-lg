"""CLI 装配 spawn_subagent 集成测(Phase 2B §2.9)。

覆盖:
- Settings.subagent_timeout_default_sec 默认 300.0 + 环境变量覆盖
- 装配契约:spawn_subagent 只在主 agent tools 里,executor 拿到的 main_tools 不含
- registry 为空时不装 spawn_subagent(不出现在主 tools 里)
"""

from __future__ import annotations

import os

import pytest
from langchain_core.tools import tool

from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec
from agent_lg.tools.spawn_subagent import make_spawn_subagent_tool


def _make_settings(**overrides):
    """构造测试用 Settings,绕本地 .env(与其他 subagent 测一致)。"""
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


def test_settings_subagent_timeout_default_300() -> None:
    """subagent_timeout_default_sec 默认 300.0 秒(5min)。"""
    s = _make_settings()
    assert s.subagent_timeout_default_sec == 300.0


def test_settings_subagent_timeout_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """环境变量 SUBAGENT_TIMEOUT_DEFAULT_SEC 能覆盖默认值。"""
    from agent_lg.config.settings import Settings
    monkeypatch.setenv("SUBAGENT_TIMEOUT_DEFAULT_SEC", "600")
    s = Settings(
        _env_file=None,
        LLM_API_KEY="test-key",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )
    assert s.subagent_timeout_default_sec == 600.0


def test_settings_subagent_timeout_rejects_non_positive() -> None:
    """subagent_timeout_default_sec 必须 > 0(gt=0 校验)。"""
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        _make_settings(SUBAGENT_TIMEOUT_DEFAULT_SEC="0")


@tool
def _fake_tool_a(x: str) -> str:
    """fake tool a."""
    return x


@tool
def _fake_tool_b(x: str) -> str:
    """fake tool b."""
    return x


def _make_registry() -> SubAgentRegistry:
    r = SubAgentRegistry()
    r.register(SubAgentSpec(
        name="researcher",
        description="researcher",
        allowed_tools=frozenset({"_fake_tool_a"}),
        system_prompt="",
    ))
    return r


def test_assembly_contract_spawn_subagent_not_in_main_tools_captured() -> None:
    """契约: make_spawn_subagent_tool 拿到的 main_tools **不含** spawn_subagent。

    模拟装配层调用顺序:
    1. main_tools = [fake_a, fake_b]  # assemble_tools 输出
    2. spawn_subagent = make_spawn_subagent_tool(main_tools=main_tools, ...)
    3. main_tools_for_main_agent = main_tools + [spawn_subagent]

    executor 用的 main_tools 是步骤 2 传入的引用 —— 装配前的列表。
    """
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    settings = _make_settings()
    registry = _make_registry()
    main_tools = [_fake_tool_a, _fake_tool_b]  # assemble_tools 模拟输出

    spawn_subagent = make_spawn_subagent_tool(
        subagent_registry=registry,
        main_tools=main_tools,  # 传的是装配前列表
        settings=settings,
        llm=FakeMessagesListChatModel(responses=[]),
    )

    # 主 agent 用的组合列表
    main_tools_for_main_agent = main_tools + [spawn_subagent]

    # 断言:main_tools_for_main_agent 有 spawn_subagent
    main_names = {t.name for t in main_tools_for_main_agent}
    assert "spawn_subagent" in main_names
    assert "_fake_tool_a" in main_names
    assert "_fake_tool_b" in main_names

    # 断言:main_tools(闭包捕获的,executor 会用)**不含** spawn_subagent
    captured_names = {t.name for t in main_tools}
    assert "spawn_subagent" not in captured_names, (
        f"契约违反: main_tools 应不含 spawn_subagent, 但含: {captured_names}"
    )


def test_empty_registry_skips_spawn_subagent_assembly() -> None:
    """registry 为空时,装配层应跳过 make_spawn_subagent_tool(避免抛)。

    这是装配代码的责任 —— 装配前先判 len(registry) == 0。
    此测断言 make_spawn_subagent_tool 对空 registry 会抛 ValueError,
    从而反证装配层必须先跳过(否则 CLI 启动崩)。
    """
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    settings = _make_settings()
    empty_registry = SubAgentRegistry()

    with pytest.raises(ValueError, match="no subagent registered"):
        make_spawn_subagent_tool(
            subagent_registry=empty_registry,
            main_tools=[],
            settings=settings,
            llm=FakeMessagesListChatModel(responses=[]),
        )
