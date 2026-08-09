"""ResumeModal：Textual 模态会话 picker（纯 UI，选择 → dismiss(thread_id|None)）。

纯 UI：import archive DTO + 时间格式化纯函数 + Textual，不碰 checkpointer/lock
（apply/锁切换由 app 侧回调做，保持模态可独立单测）。

thread_id 藏进 OptionList 的 Option.id；OptionSelected 时取回。escape=取消(None)。
"""
from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from agent_lg.archive.index import SessionIndexEntry
from agent_lg.cli.format import relative_time


class ResumeModal(ModalScreen[str | None]):
    """会话选择模态：上下选 + 回车确认 → dismiss(thread_id)；escape → dismiss(None)。"""

    CSS = """
    ResumeModal { align: center middle; }
    ResumeModal > Vertical {
        width: 80%; max-width: 100; height: auto; max-height: 80%;
        padding: 1 2; border: thick $accent; background: $surface;
    }
    ResumeModal .title { text-style: bold; color: $accent; }
    """

    BINDINGS = [("escape", "cancel", "取消")]

    def __init__(self, entries: list[SessionIndexEntry]) -> None:
        super().__init__()
        self._entries = entries

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static("切换到哪个会话？（↑↓ 选择，回车确认，ESC 取消）", classes="title")
            if not self._entries:
                yield Static("[dim]没有其他会话可恢复[/dim]")
            else:
                options = [
                    Option(
                        f"{e.thread_id[:8]}  {e.title or '(untitled)'}"
                        f"  ·  {e.part_count} msgs  ·  {relative_time(e.updated_at)}",
                        id=e.thread_id,
                    )
                    for e in self._entries
                ]
                yield OptionList(*options)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)
