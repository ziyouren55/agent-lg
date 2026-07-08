"""BUILTIN_SUBAGENTS 契约测试(Phase 2B §2.5)。"""

from __future__ import annotations

from agent_lg.agents.builtin import BUILTIN_SUBAGENTS, RESEARCHER
from agent_lg.agents.spec import SubAgentSpec


def test_researcher_is_valid_spec() -> None:
    """RESEARCHER 是合法 SubAgentSpec。"""
    assert isinstance(RESEARCHER, SubAgentSpec)
    assert RESEARCHER.name == "researcher"


def test_researcher_has_readonly_tools() -> None:
    """RESEARCHER 只有只读工具(不含 write_file / run_shell 等修改类)。"""
    # 允许的工具:全部是只读(spec §2.5)
    expected = frozenset({
        "web_search",
        "read_file",
        "glob_search",
        "doc_search",
    })
    assert RESEARCHER.allowed_tools == expected


def test_researcher_does_not_allow_spawn_subagent() -> None:
    """RESEARCHER 默认不含 spawn_subagent —— 防嵌套 Task(spec §Q6)。"""
    assert "spawn_subagent" not in RESEARCHER.allowed_tools


def test_researcher_system_prompt_nonempty() -> None:
    """RESEARCHER 有非空 system_prompt。"""
    assert len(RESEARCHER.system_prompt) > 0
    # 提示语指定研究员角色
    assert "研究" in RESEARCHER.system_prompt or "researcher" in RESEARCHER.system_prompt.lower()


def test_researcher_description_nonempty() -> None:
    """RESEARCHER 有非空 description(拼给主 LLM 用)。"""
    assert len(RESEARCHER.description) > 0


def test_builtin_subagents_tuple_contains_researcher() -> None:
    """BUILTIN_SUBAGENTS tuple 首版含 RESEARCHER。"""
    assert isinstance(BUILTIN_SUBAGENTS, tuple)
    assert RESEARCHER in BUILTIN_SUBAGENTS
    # 首版只 1 个
    assert len(BUILTIN_SUBAGENTS) == 1
