"""catalog 文本生成:name: description[; when_to_use] 清单。

只含可被模型自动 invoke 的 skill(disable_model_invocation=False)——
disable 的仅 /name 可达,不该让模型看到(对齐 CC getSkillToolCommands 过滤)。
"""

from __future__ import annotations

from agent_lg.skills.spec import SkillSpec


def build_catalog(specs: list[SkillSpec]) -> str:
    """生成 catalog 文本。空列表返 ""。"""
    lines: list[str] = []
    for s in specs:
        if s.disable_model_invocation:
            continue
        line = f"- {s.name}: {s.description}"
        if s.when_to_use:
            line += f"; 何时用:{s.when_to_use}"
        lines.append(line)
    return "\n".join(lines)
