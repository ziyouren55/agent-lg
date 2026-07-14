"""tests for settings tool_output_max_chars_for_llm rename + alias 兼容."""

from __future__ import annotations

import logging

import pytest

from agent_lg.config.settings import Settings


@pytest.fixture
def base_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """所有测试共享:LLM_API_KEY 必填字段。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")


def test_new_alias_reads_value(monkeypatch: pytest.MonkeyPatch, base_env: None) -> None:
    """TOOL_OUTPUT_MAX_CHARS_FOR_LLM 是首选 env 名。"""
    monkeypatch.setenv("TOOL_OUTPUT_MAX_CHARS_FOR_LLM", "5000")
    s = Settings()  # type: ignore[call-arg]
    assert s.tool_output_max_chars_for_llm == 5000


def test_old_alias_still_works(monkeypatch: pytest.MonkeyPatch, base_env: None) -> None:
    """PRUNE_TOOL_OUTPUT_MAX_CHARS 旧 env 名仍然能读到值(兼容期)。"""
    monkeypatch.setenv("PRUNE_TOOL_OUTPUT_MAX_CHARS", "3000")
    s = Settings()  # type: ignore[call-arg]
    assert s.tool_output_max_chars_for_llm == 3000


def test_old_alias_emits_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch, base_env: None, caplog: pytest.LogCaptureFixture,
) -> None:
    """旧 alias 命中时启动一次 deprecation warning(通过 get_settings)。"""
    from agent_lg.config.settings import get_settings
    monkeypatch.setenv("PRUNE_TOOL_OUTPUT_MAX_CHARS", "3000")
    with caplog.at_level(logging.WARNING, logger="agent_lg.config.settings"):
        get_settings()
    assert any(
        "PRUNE_TOOL_OUTPUT_MAX_CHARS" in rec.message and "deprecated" in rec.message.lower()
        for rec in caplog.records
    )


def test_new_alias_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, base_env: None, caplog: pytest.LogCaptureFixture,
) -> None:
    """新 alias 命中不应触发 deprecation warning。"""
    from agent_lg.config.settings import get_settings
    monkeypatch.setenv("TOOL_OUTPUT_MAX_CHARS_FOR_LLM", "5000")
    with caplog.at_level(logging.WARNING, logger="agent_lg.config.settings"):
        get_settings()
    assert not any("deprecated" in rec.message.lower() for rec in caplog.records)


def test_protected_tools_old_alias_works(
    monkeypatch: pytest.MonkeyPatch, base_env: None,
) -> None:
    """PRUNE_PROTECTED_TOOLS 旧 alias 同样兼容。"""
    monkeypatch.setenv("PRUNE_PROTECTED_TOOLS", '["task_write", "custom_tool"]')
    s = Settings()  # type: ignore[call-arg]
    assert "custom_tool" in s.protected_tools_for_llm


def test_protected_tools_old_alias_emits_deprecation_warning(
    monkeypatch: pytest.MonkeyPatch, base_env: None, caplog: pytest.LogCaptureFixture,
) -> None:
    """PRUNE_PROTECTED_TOOLS 旧 alias 命中时也触发 deprecation warning。"""
    from agent_lg.config.settings import get_settings
    monkeypatch.setenv("PRUNE_PROTECTED_TOOLS", '["task_write"]')
    with caplog.at_level(logging.WARNING, logger="agent_lg.config.settings"):
        get_settings()
    assert any(
        "PRUNE_PROTECTED_TOOLS" in rec.message and "deprecated" in rec.message.lower()
        for rec in caplog.records
    )


def test_default_values_unchanged(base_env: None) -> None:
    """无 env 设置时,新字段保持原 default 行为。"""
    s = Settings()  # type: ignore[call-arg]
    assert s.tool_output_max_chars_for_llm == 2000
    assert s.protected_tools_for_llm == ["task_write", "skill"]
