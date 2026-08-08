"""_TuiSlashConsole:把 slash handler 的 rich console 输出转进 tui 会话区。

tui 绝不走 rich Console 打 stdout(撕裂 Textual 画面)。slash handler 调
ctx.console.print(renderable) → 这里挂进 VerticalScroll 会话区。
"""
from __future__ import annotations
import traceback
from typing import Any

from rich.markup import escape as _esc
from textual.containers import VerticalScroll
from textual.widgets import Static


class _TuiSlashConsole:
    def __init__(self, container: VerticalScroll) -> None:
        self._container = container

    def print(self, *args: Any, **kwargs: Any) -> None:
        # slash handler 传 rich renderable 或 markup 字符串。挂 Static。
        obj = args[0] if args else ""
        self._container.mount(Static(obj if not isinstance(obj, str) else obj))
        self._container.anchor()

    def print_exception(self, *args: Any, **kwargs: Any) -> None:
        tb = traceback.format_exc()
        self._container.mount(Static(f"[red]{_esc(tb)}[/red]"))
        self._container.anchor()
