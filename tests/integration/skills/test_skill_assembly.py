"""skill 装配 + prune 保护集成测(真造 .agent-lg/skills 目录)。"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent_lg.media.blob import FileBlobStore
from agent_lg.skills import loader

# 只对 async 测标记 asyncio


def _write_skill(root: Path, name: str, body: str) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: 用于{name}\n---\n\n{body}\n", encoding="utf-8"
    )


@pytest.mark.asyncio
async def test_assemble_tools_includes_skill_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from agent_lg.tools.assembly import assemble_tools

    proj = tmp_path / "proj"
    _write_skill(proj, "foo", "# Foo\n照做")
    monkeypatch.setattr(loader, "_project_skills_dir", lambda: proj)
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: tmp_path / "no")
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [])

    settings = SimpleNamespace(
        tool_timeout_default_sec=30, mcp_timeout_default_sec=60, archive_dir="",
    )
    tools, _registry, skill_registry = await assemble_tools(settings, FileBlobStore(tmp_path))  # type: ignore[arg-type]
    names = [t.name for t in tools]
    assert "skill" in names
    assert skill_registry.get("foo")
    skill_tool = next(t for t in tools if t.name == "skill")
    assert "foo: 用于foo" in skill_tool.description


@pytest.mark.asyncio
async def test_assemble_tools_no_skill_no_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from agent_lg.tools.assembly import assemble_tools

    monkeypatch.setattr(loader, "_project_skills_dir", lambda: tmp_path / "a")
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: tmp_path / "b")
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [])
    settings = SimpleNamespace(tool_timeout_default_sec=30, mcp_timeout_default_sec=60, archive_dir="")
    tools, _registry, skill_registry = await assemble_tools(settings, FileBlobStore(tmp_path))  # type: ignore[arg-type]
    assert "skill" not in [t.name for t in tools]
    assert len(skill_registry) == 0


def test_skill_in_protected_tools_default() -> None:
    """prune 保护名单默认含 skill(body 不被截断)。"""
    # 绕过 LLM_API_KEY 必填:使用 anthropic 直连 provider(对齐 test_assembly.py 方式)
    os.environ.setdefault("LLM_API_KEY", "test")
    from agent_lg.config.settings import Settings

    s = Settings()  # type: ignore[call-arg]
    assert "skill" in s.protected_tools_for_llm
