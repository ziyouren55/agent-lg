"""skill 系统:SKILL.md 发现/解析/注册 + catalog 生成。"""

from __future__ import annotations

from agent_lg.skills.catalog import build_catalog
from agent_lg.skills.loader import discover_skills
from agent_lg.skills.registry import SkillRegistry
from agent_lg.skills.spec import SkillSpec

__all__ = ["SkillSpec", "SkillRegistry", "discover_skills", "build_catalog"]
