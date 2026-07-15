"""SkillRegistry 容器(照 SubAgentRegistry,纯数据无 async)。

与 SubAgentRegistry 的差异:重复 name **first-wins**(loader 分层发现,
project 先于 user 先于 .claude,先发现的优先) —— 不抛异常,静默忽略后者。
"""

from __future__ import annotations

import logging

from agent_lg.skills.spec import SkillSpec

_logger = logging.getLogger(__name__)


class SkillRegistry:
    """skill 容器。启动时装配一次。"""

    def __init__(self) -> None:
        self._specs: dict[str, SkillSpec] = {}

    def register(self, spec: SkillSpec) -> None:
        """注册 spec。重复 name first-wins(忽略后者 + warn)。"""
        if spec.name in self._specs:
            _logger.warning(
                "skill %r already registered from %r; ignoring duplicate from %r",
                spec.name, self._specs[spec.name].source, spec.source,
            )
            return
        self._specs[spec.name] = spec

    def get(self, name: str) -> SkillSpec:
        """按 name 拿 spec。未知抛 ValueError 带 available 列表。"""
        try:
            return self._specs[name]
        except KeyError:
            raise ValueError(
                f"unknown skill: {name!r}. available: {sorted(self._specs)}"
            ) from None

    def list_specs(self) -> list[SkillSpec]:
        """返回快照。"""
        return list(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)
