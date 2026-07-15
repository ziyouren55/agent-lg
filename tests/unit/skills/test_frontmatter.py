"""SKILL.md frontmatter 极简解析单元测。"""
from __future__ import annotations

from pathlib import Path

from agent_lg.skills.frontmatter import parse_skill_md

_BASE = Path("/tmp/skills/foo")


def test_parse_normal_skill() -> None:
    text = (
        "---\n"
        "name: commit-helper\n"
        "description: 提交代码时用\n"
        "when_to_use: 用户说提交时\n"
        "allowed-tools: run_shell, read_file\n"
        "---\n"
        "\n"
        "# Commit Helper\n"
        "\n"
        "1. git status\n"
    )
    spec = parse_skill_md(text, base_dir=_BASE, source="project")
    assert spec is not None
    assert spec.name == "commit-helper"
    assert spec.description == "提交代码时用"
    assert spec.when_to_use == "用户说提交时"
    assert spec.allowed_tools == ("run_shell", "read_file")
    assert "# Commit Helper" in spec.body
    assert spec.base_dir == _BASE
    assert spec.source == "project"
    assert spec.disable_model_invocation is False
    assert spec.user_invocable is True


def test_parse_bool_flags() -> None:
    text = (
        "---\n"
        "name: deployer\n"
        "description: 部署\n"
        "disable-model-invocation: true\n"
        "user-invocable: FALSE\n"
        "---\n"
        "body\n"
    )
    spec = parse_skill_md(text, base_dir=_BASE, source="user")
    assert spec is not None
    assert spec.disable_model_invocation is True
    assert spec.user_invocable is False


def test_parse_unknown_key_ignored() -> None:
    text = (
        "---\n"
        "name: x\n"
        "description: d\n"
        "some-future-field: whatever\n"
        "---\n"
        "body\n"
    )
    spec = parse_skill_md(text, base_dir=_BASE, source="project")
    assert spec is not None
    assert spec.name == "x"


def test_missing_name_returns_none() -> None:
    text = "---\ndescription: d\n---\nbody\n"
    assert parse_skill_md(text, base_dir=_BASE, source="project") is None


def test_missing_description_returns_none() -> None:
    text = "---\nname: x\n---\nbody\n"
    assert parse_skill_md(text, base_dir=_BASE, source="project") is None


def test_no_frontmatter_returns_none() -> None:
    # 无 frontmatter → 无 name/description → 无效
    text = "# Just a markdown\n\nno frontmatter here\n"
    assert parse_skill_md(text, base_dir=_BASE, source="project") is None


def test_empty_body_returns_none() -> None:
    text = "---\nname: x\ndescription: d\n---\n\n"
    assert parse_skill_md(text, base_dir=_BASE, source="project") is None
