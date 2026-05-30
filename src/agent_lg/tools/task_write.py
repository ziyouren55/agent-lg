"""task_write 工具：让 LLM 在长任务里自管步骤清单。

数据不进 state、不进模块全局——清单作为 ToolMessage 输出留在 state["messages"]，
LLM 看最新一次 ToolMessage 即可回忆当前清单。

调用语义是**全量覆写**：每次调 task_write 都是当前清单的完整快照，不是补丁。
约定"最新一次 task_write 的 ToolMessage 即真理"。
"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent_lg.errors import ToolError

_STATUS_GLYPH: dict[str, str] = {
    "pending": "[ ]",
    "in_progress": "[▶]",
    "completed": "[✓]",
}


class TaskItem(BaseModel):
    content: str = Field(..., min_length=1)
    status: Literal["pending", "in_progress", "completed"]


@tool
def task_write(tasks: list[TaskItem]) -> str:
    """覆写当前任务清单（全量快照，不是增量补丁）。

    适用场景：
    - 用户给出复杂任务（多文件 / 多步骤）时，先用本工具列出 3~7 步计划再开干。
    - 推进过程中更新某项状态（pending → in_progress → completed）时，重发整张清单。
    - 开始一个全新的、与之前无关的任务时，用本工具重写整张清单。

    约束：
    - tasks 不能为空。
    - 同时只允许一项 in_progress（强制串行思考）。
    - 已 completed 的项保留在清单里展示进度，不要从中删除。

    Args:
        tasks: 当前完整清单（全量快照）。每项 {content: str, status: "pending"|"in_progress"|"completed"}。

    Returns:
        渲染好的清单文本（带状态符号），同时供 LLM 自查与 UI 复用。
    """
    if not tasks:
        raise ToolError("tasks 不能为空。要重置清单就用新的全量列表覆盖。")
    in_progress_count = sum(1 for t in tasks if t.status == "in_progress")
    if in_progress_count > 1:
        raise ToolError(
            f"同时只允许一项 in_progress，当前有 {in_progress_count} 项"
        )
    lines = [f"📋 任务清单（共 {len(tasks)} 项）"]
    for i, t in enumerate(tasks, 1):
        glyph = _STATUS_GLYPH[t.status]
        suffix = "  ← 进行中" if t.status == "in_progress" else ""
        lines.append(f"{glyph} {i}. {t.content}{suffix}")
    return "\n".join(lines)
