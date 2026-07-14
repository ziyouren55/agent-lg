"""skill 元工具 + SkillSource(照 spawn_subagent 动态 description + RagSource 退化)。

skill 系统的 tool 层入口:一个 skill(name, arguments?) 元工具,description 承载 catalog
(渐进披露 Level 1),invoke 时读 body(Level 2)作为 ToolResult 回喂。
"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from agent_lg.errors.types import ToolError
from agent_lg.skills.catalog import build_catalog
from agent_lg.skills.registry import SkillRegistry


def make_skill_tool(registry: SkillRegistry) -> BaseTool:
    """构造 skill 元工具。description 动态拼 catalog。

    契约:调用方保证 registry 非空(SkillSource.load 已判)。
    """
    catalog = build_catalog(registry.list_specs())
    description = (
        "加载一个 skill 的完整指令并照其执行。skill 是可复用的任务专属指令包。\n"
        "何时用:任务匹配下列某个 skill 的场景时,先 invoke 它拿到完整步骤再做。\n\n"
        f"可用 skills:\n{catalog}\n\n"
        "调用 skill(name=...) 加载该 skill 的完整指令;可选 arguments 传参(替换 body 里 $ARGUMENTS)。"
    )

    @tool("skill", description=description)
    async def skill(name: str, arguments: str | None = None) -> str:
        """
        Args:
            name: 见 description 里的可用 skills 列表。
            arguments: 可选参数,替换 skill body 里的 $ARGUMENTS。
        """
        try:
            spec = registry.get(name)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        if spec.disable_model_invocation:
            raise ToolError(f"skill {name!r} is user-only (invoke via /skill instead)")
        body = spec.body
        if arguments:
            body = body.replace("$ARGUMENTS", arguments)
        return f"Base directory for this skill: {spec.base_dir}\n\n{body}"

    return skill


class SkillSource:
    """skill 工具来源。无 skill → 返 [](照 RagSource 退化)。

    持有 registry 供 CLI /skill slash 复用(避免重复发现)。
    """

    name = "skill"

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    async def load(self) -> list[BaseTool]:
        if len(self.registry) == 0:
            return []
        return [make_skill_tool(self.registry)]
