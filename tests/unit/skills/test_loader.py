"""分层发现单元测(monkeypatch 三层目录)。"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_lg.skills import loader


def _write_skill(root: Path, name: str, description: str) -> None:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\nbody of {name}\n",
        encoding="utf-8",
    )


def test_discover_from_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = tmp_path / "proj"
    _write_skill(proj, "foo", "项目技能")
    monkeypatch.setattr(loader, "_project_skills_dir", lambda: proj)
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: tmp_path / "nouser")
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [])
    reg = loader.discover_skills()
    assert reg.get("foo").description == "项目技能"
    assert reg.get("foo").source == "project"


def test_project_wins_over_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj, user = tmp_path / "proj", tmp_path / "user"
    _write_skill(proj, "dup", "来自项目")
    _write_skill(user, "dup", "来自用户")
    monkeypatch.setattr(loader, "_project_skills_dir", lambda: proj)
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: user)
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [])
    reg = loader.discover_skills()
    # project 先扫 → first-wins
    assert reg.get("dup").description == "来自项目"


def test_bad_skill_skipped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = tmp_path / "proj"
    _write_skill(proj, "good", "好的")
    # 坏的:缺 description
    bad = proj / "bad"
    bad.mkdir(parents=True)
    (bad / "SKILL.md").write_text("---\nname: bad\n---\nbody\n", encoding="utf-8")
    monkeypatch.setattr(loader, "_project_skills_dir", lambda: proj)
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: tmp_path / "no")
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [])
    reg = loader.discover_skills()
    assert len(reg) == 1
    assert reg.get("good")


def test_empty_dirs_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "_project_skills_dir", lambda: tmp_path / "a")
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: tmp_path / "b")
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [])
    reg = loader.discover_skills()
    assert len(reg) == 0


def test_claude_skills_dir_compat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    claude = tmp_path / "claude"
    _write_skill(claude, "cc", "来自 claude")
    monkeypatch.setattr(loader, "_project_skills_dir", lambda: tmp_path / "no1")
    monkeypatch.setattr(loader, "_user_skills_dir", lambda: tmp_path / "no2")
    monkeypatch.setattr(loader, "_claude_skills_dirs", lambda: [claude])
    reg = loader.discover_skills()
    assert reg.get("cc").source == "claude"
