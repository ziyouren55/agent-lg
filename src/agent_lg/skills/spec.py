"""SkillSpec 数据类（skill 系统 MVP）。

一个 SkillSpec 声明一个 skill:
- name: 唯一标识,== 目录名,用于 skill(name=...) 调用与 /skill <name>
- description: 喂 catalog / 模型判定何时 invoke
- body: SKILL.md markdown 正文(去 frontmatter)
- base_dir: skill 目录,body 注入时前缀让脚本/资源相对路径可解析
- when_to_use: 可选附加触发提示,拼进 catalog
- allowed_tools: 可选,MVP 仅解析+存,不强制过滤(见 spec §2.3)
- disable_model_invocation: true → 模型不能自动 invoke,仅 /name
- user_invocable: false → 不出现为 /name,仅模型 invoke
- source: user/project/claude,同名冲突诊断用
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

# name 校验:小写字母/数字/短横线(对齐 CC/oc SKILL.md 约定),长度 1-64
_NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass(frozen=True)
class SkillSpec:
    """单个 skill 声明。frozen 防运行时被改。"""

    name: str
    description: str
    body: str
    base_dir: Path
    when_to_use: str | None = None
    allowed_tools: tuple[str, ...] | None = None
    disable_model_invocation: bool = False
    user_invocable: bool = True
    source: str = "project"

    def __post_init__(self) -> None:
        if not _NAME_PATTERN.match(self.name) or len(self.name) > 64:
            raise ValueError(
                f"invalid skill name: {self.name!r} "
                f"(must match [a-z0-9]+(-[a-z0-9]+)* and <=64 chars)"
            )
