"""ReAct 续杯运行时配置。

四字段策略(spec §5):
- soft_limit: 单次 invoke 的 recursion_limit, 撞顶后触发续杯判定
- extension_grants: 本轮最多续杯几次, 0=禁用续杯
- extension_size: 每次续杯追加多少 step
- hard_ceiling: 本轮 step 总数硬上限, 兜底防跑飞

生命期(spec §4.1):
- 静态默认: Settings(.env)
- REPL 运行时态: Repl.recursion_config(/recursion 改写)
- 本轮快照: run_turn 形参(不可改)

grants_used 是单轮计数, run_turn 入口由 reset_grants() 重置。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from agent_lg.errors.types import ConfigError

if TYPE_CHECKING:
    from agent_lg.config.settings import Settings


@dataclass
class RuntimeRecursionConfig:
    soft_limit: int
    extension_grants: int
    extension_size: int
    hard_ceiling: int
    grants_used: int = field(default=0)

    @classmethod
    def from_settings(cls, s: "Settings") -> "RuntimeRecursionConfig":
        return cls(
            soft_limit=s.react_soft_limit,
            extension_grants=s.react_extension_grants,
            extension_size=s.react_extension_size,
            hard_ceiling=s.react_hard_ceiling,
        )

    def validate(self) -> None:
        """slash set/preset 改写后调用。失败抛 ConfigError, 调用方不动 config。"""
        if self.soft_limit < 1:
            raise ConfigError("soft_limit must be >= 1")
        if self.extension_grants < 0:
            raise ConfigError("extension_grants must be >= 0")
        if self.extension_size < 1:
            raise ConfigError("extension_size must be >= 1")
        if self.hard_ceiling < self.soft_limit:
            raise ConfigError("hard_ceiling must be >= soft_limit")

    def reset_grants(self) -> None:
        """每轮 run_turn 入口调用。"""
        self.grants_used = 0


PRESETS: dict[str, dict[str, int]] = {
    "tight":     {"soft_limit": 30,  "extension_grants": 1,  "extension_size": 30,  "hard_ceiling": 100},
    "default":   {"soft_limit": 50,  "extension_grants": 3,  "extension_size": 50,  "hard_ceiling": 500},
    "long":      {"soft_limit": 100, "extension_grants": 5,  "extension_size": 100, "hard_ceiling": 1000},
    "off":       {"soft_limit": 50,  "extension_grants": 0,  "extension_size": 50,  "hard_ceiling": 50},
    "unlimited": {"soft_limit": 100, "extension_grants": 99, "extension_size": 100, "hard_ceiling": 10000},
}
