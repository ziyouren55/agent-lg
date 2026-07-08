"""SubAgentRegistry 容器(Phase 2B §2.4)。

与 ToolRegistry 相似但更简单:
- 无 async load(profile 是纯数据)
- name 主键(重复注册抛 ValueError)
- list_specs() 给 spawn_subagent 工具装配 description 用

CLI 启动时装配一次(oneshot / repl 都走一遍)。
"""

from __future__ import annotations

from agent_lg.agents.spec import SubAgentSpec


class SubAgentRegistry:
    """Subagent profile 容器。CLI 启动时装配一次。"""

    def __init__(self) -> None:
        self._specs: dict[str, SubAgentSpec] = {}

    def register(self, spec: SubAgentSpec) -> None:
        """注册 spec。重复 name 抛 ValueError。"""
        if spec.name in self._specs:
            raise ValueError(f"subagent {spec.name!r} already registered")
        self._specs[spec.name] = spec

    def get(self, name: str) -> SubAgentSpec:
        """按 name 拿 spec。未知 name 抛 ValueError 带 available 列表(方便主 LLM 改 agent_name 重试)。"""
        try:
            return self._specs[name]
        except KeyError:
            raise ValueError(
                f"unknown subagent: {name!r}. "
                f"available: {sorted(self._specs)}"
            ) from None

    def list_specs(self) -> list[SubAgentSpec]:
        """给 spawn_subagent 装配用(构造 description)。返回快照,外部改动不影响内部。"""
        return list(self._specs.values())

    def __len__(self) -> int:
        return len(self._specs)
