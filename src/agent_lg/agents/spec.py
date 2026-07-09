"""SubAgentSpec 数据类(Phase 2B §2.3)。

一个 SubAgentSpec 声明一个 subagent profile:
- name: 唯一标识,用于 spawn_subagent(agent_name=...) 与 UI 展示
- description: 给主 LLM 的 tool description 补充
- allowed_tools: 按名字白名单过滤主 tools(默认不含 spawn_subagent,防嵌套)
- system_prompt: subagent 独立 system_prompt,与主 agent 隔离
- model_override: 未来支持轻量模型(当前 None = 复用主 agent LLM)
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# name 校验正则:小写字母 / 数字 / 下划线 / 短横线,长度 1-32
# 避免包名冲突或 UI 显示错乱
_NAME_PATTERN = re.compile(r"^[a-z0-9_-]{1,32}$")


@dataclass(frozen=True)
class SubAgentSpec:
    """Subagent profile 声明。frozen=True 防止运行时被改。"""

    name: str
    """Subagent 唯一 name。用于 spawn_subagent(agent_name=...) 调用与 UI 展示。
    要求 [a-z0-9_-]{1,32} —— 避免包名冲突或 UI 显示错乱。"""

    description: str
    """给主 LLM 看的 tool description 补充说明。
    装配 spawn_subagent 时会拼接:'agent_name 可选:<name>: <description>; ...'"""

    allowed_tools: frozenset[str]
    """按名字白名单过滤主 tools。**默认不含 spawn_subagent**(防止嵌套 Task)——
    要嵌套必须显式加。frozenset 保证不可变,防止 spec 被外部修改。"""

    system_prompt: str
    """subagent 独立 system_prompt。写具体任务定位("你是研究员,任务是...")。
    与主 agent prompt 独立,避免污染。"""

    model_override: str | None = None
    """None = 复用主 agent 的 LLM 实例(不换 client)。Future work:
    支持 subagent 用轻量模型(gpt-4o-mini 之流)。"""

    def __post_init__(self) -> None:
        if not _NAME_PATTERN.match(self.name):
            raise ValueError(
                f"invalid subagent name: {self.name!r} "
                f"(must match [a-z0-9_-]{{1,32}})"
            )
