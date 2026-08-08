"""tui 动态补全候选源:/ slash 命令 + @ 文件路径。

用于 textual_autocomplete.AutoComplete(candidates=...)。overlay 由库负责
(锚定输入框、向上展开、不占布局流)。iter_attachment_files 是纯函数,直接复用。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from textual_autocomplete import DropdownItem, TargetState

from agent_lg.cli import slash
from agent_lg.cli.completion import iter_attachment_files


def make_tui_candidates(
    root: Path, file_limit: int = 500
) -> Callable[[TargetState], list[DropdownItem]]:
    """返回 textual-autocomplete 候选源 callable。

    - text[:cursor] 去左空白后以 `/` 开头且无空格 → slash 命令候选（带 help prefix）
    - cursor 前存在 `@token`（无空格）→ 文件路径候选
    - 其余 → 空列表
    """

    def _candidates(state: TargetState) -> list[DropdownItem]:
        text = state.text[: state.cursor_position]
        stripped = text.lstrip()
        if stripped.startswith("/") and " " not in stripped:
            prefix = stripped[1:]
            out: list[DropdownItem] = []
            for name in slash.command_names():
                if name.startswith(prefix):
                    out.append(DropdownItem(main=f"/{name}", prefix=slash.help_for(name)))
            return out
        at = text.rfind("@")
        if at != -1:
            token = text[at + 1 :]
            if " " not in token:
                q = token.lower()
                return [
                    DropdownItem(main=rel)
                    for rel in iter_attachment_files(root, file_limit)
                    if q in rel.lower()
                ]
        return []

    return _candidates
