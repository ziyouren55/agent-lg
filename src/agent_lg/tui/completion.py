"""tui 动态补全候选源:/ slash 命令 + @ 文件路径。

用于 TuiAutoComplete(target=..., candidates=make_tui_candidates(...))。
overlay 由库负责(锚定输入框、向上展开、不占布局流)。
iter_attachment_files 是纯函数,直接复用。

关键设计: 继承 AutoComplete 重写 get_search_string / apply_completion，
使库内部 fuzzy-match 对准正确子串(而非全文)，避免 "看 @pic" 匹配 "pic.png" 失败。
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable

from textual.widgets import Input
from textual_autocomplete import AutoComplete, DropdownItem, TargetState

from agent_lg.cli import slash
from agent_lg.cli.completion import iter_attachment_files

if TYPE_CHECKING:
    from agent_lg.skills.registry import SkillRegistry


# ---------------------------------------------------------------------------
# 候选源工厂
# ---------------------------------------------------------------------------

def make_tui_candidates(
    root: Path, file_limit: int = 500, skill_registry: "SkillRegistry | None" = None
) -> Callable[[TargetState], list[DropdownItem]]:
    """返回 textual-autocomplete 候选源 callable。

    - text[:cursor] 去左空白后以 `/` 开头且无空格 → slash 命令候选（带 help prefix）
    - cursor 前存在 `@token`（无空格）→ 文件路径候选
    - 其余 → 空列表

    NOTE: 候选列表已按 prefix 过滤；库内 fuzzy-match 将对准 get_search_string 返回的
    子串（由 TuiAutoComplete 重写），不会用全文重新模糊过滤而把结果洗掉。
    """

    def _candidates(state: TargetState) -> list[DropdownItem]:
        text = state.text[: state.cursor_position]
        stripped = text.lstrip()
        if stripped.startswith("/") and " " not in stripped:
            prefix = stripped[1:]
            out: list[DropdownItem] = []
            builtin = set(slash.command_names())
            for name in slash.command_names():
                if name.startswith(prefix):
                    out.append(DropdownItem(main=f"/{name}", prefix=slash.help_for(name)))
            if skill_registry is not None:
                for spec in skill_registry.list_specs():
                    if not spec.user_invocable or spec.name in builtin:
                        continue
                    if spec.name.startswith(prefix):
                        out.append(DropdownItem(main=f"/{spec.name}", prefix=spec.description))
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


# ---------------------------------------------------------------------------
# 辅助:从 TargetState 解析当前 token 上下文
# ---------------------------------------------------------------------------

def _parse_context(state: TargetState) -> tuple[str, str, int]:
    """返回 (mode, search_token, at_pos) 三元组。

    mode:
      "slash"  — 整行(去左空白)以 / 开头且无空格
      "at"     — cursor 前存在 @token(无空格)
      "none"   — 其他

    search_token: 用于 fuzzy-match 的子串
      slash → "/prefix"(含斜杠,与候选 main "/help" 对齐)
      at    → token after @
      none  → 全文[:cursor]

    at_pos: @ 符号在原始 text 中的位置(at 模式);其余 -1
    """
    text = state.text[: state.cursor_position]
    stripped = text.lstrip()
    if stripped.startswith("/") and " " not in stripped:
        return "slash", stripped, -1
    at = text.rfind("@")
    if at != -1:
        token = text[at + 1 :]
        if " " not in token:
            return "at", token, at
    return "none", text, -1


# ---------------------------------------------------------------------------
# TuiAutoComplete — 修正 search_string 与 apply_completion
# ---------------------------------------------------------------------------

class TuiAutoComplete(AutoComplete):
    """AutoComplete 子类，修正 search_string 与补全插入逻辑。

    问题根因:
      AutoComplete.get_search_string 默认返回 text[:cursor]（全文），
      导致 "看 @pic" 对 "pic.png" fuzzy-match 得分为 0，候选不出现。

    修正:
      - slash 模式: search_string = "/prefix"（与候选 main "/help" 对齐）
      - at 模式:    search_string = token after @（与候选 main "pic.png" 对齐）
      - 其余:       保持默认行为

    apply_completion 同步修正:
      - slash 模式: 整行替换为选中值（补全是整条命令）
      - at 模式:    仅替换 @token 为 @selected_value，保留前缀文字
      - 其余:       保持默认行为（全文替换）
    """

    def get_search_string(self, target_state: TargetState) -> str:
        mode, token, _ = _parse_context(target_state)
        if mode == "slash":
            return token  # e.g. "/he"
        if mode == "at":
            return token  # e.g. "pic"
        return target_state.text[: target_state.cursor_position]

    def apply_completion(self, value: str, state: TargetState) -> None:
        """插入补全值到目标 Input。

        slash 模式: 整行替换（slash 命令是整条输入）。
        at 模式:    仅替换 @token 部分，保留 @ 前的文字。
        其余:       保持默认（整行替换）。
        """
        target: Input = self.target
        mode, token, at_pos = _parse_context(state)

        if mode == "at":
            # 保留 @ 之前的文字，替换 @token → @value
            prefix_text = state.text[:at_pos]  # "看 " 等
            target.value = f"{prefix_text}@{value}"
            # 移动光标到末尾
            target.cursor_position = len(target.value)
        else:
            # slash 或 none: 整行替换
            target.value = ""
            target.insert_text_at_cursor(value)
