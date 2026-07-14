"""分层发现 skill(照 mcp/config.py 的 user/project 分层 + 软处理)。

扫描顺序(first-wins,先扫的优先):
1. project: <cwd>/.agent-lg/skills/<name>/SKILL.md
2. user:    ~/.agent-lg/skills/<name>/SKILL.md
3. .claude 兼容: <cwd>/.claude/skills + ~/.claude/skills

目录格式仅 <name>/SKILL.md(不支持裸 .md)。解析失败 warn 跳过,不炸。
路径函数单独包便于测试 monkeypatch(照 mcp/config.py 约定)。
"""

from __future__ import annotations

import logging
from pathlib import Path

from agent_lg.skills.frontmatter import parse_skill_md
from agent_lg.skills.registry import SkillRegistry

_logger = logging.getLogger(__name__)


def _project_skills_dir() -> Path:
    return Path.cwd() / ".agent-lg" / "skills"


def _user_skills_dir() -> Path:
    return Path.home() / ".agent-lg" / "skills"


def _claude_skills_dirs() -> list[Path]:
    return [Path.cwd() / ".claude" / "skills", Path.home() / ".claude" / "skills"]


def discover_skills() -> SkillRegistry:
    """扫三层目录 → SkillRegistry。first-wins(project → user → claude)。"""
    registry = SkillRegistry()
    layers: list[tuple[Path, str]] = [
        (_project_skills_dir(), "project"),
        (_user_skills_dir(), "user"),
    ]
    layers.extend((d, "claude") for d in _claude_skills_dirs())
    for base, source in layers:
        _scan_dir(base, source, registry)
    return registry


def _scan_dir(base: Path, source: str, registry: SkillRegistry) -> None:
    if not base.is_dir():
        return
    for sub in sorted(base.iterdir()):
        if not sub.is_dir():
            continue
        skill_md = sub / "SKILL.md"
        if not skill_md.is_file():
            continue
        try:
            text = skill_md.read_text(encoding="utf-8")
        except OSError as exc:
            _logger.warning("skill read failed %s: %s", skill_md, exc)
            continue
        spec = parse_skill_md(text, base_dir=sub.resolve(), source=source)
        if spec is None:
            _logger.warning("skill invalid, skipped: %s", skill_md)
            continue
        registry.register(spec)
