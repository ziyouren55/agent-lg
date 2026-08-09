"""_TuiSlashConsole:把 slash handler 的 rich console 输出转进 tui 会话区。

tui 绝不走 rich Console 打 stdout(撕裂 Textual 画面)。slash handler 调
ctx.console.print(renderable) → 这里挂进 VerticalScroll 会话区。

Textual.App 也使用 self.console（rich Console）做内部渲染。为了让 SlashContext
要求的 ctx.console 不破坏 Textual 内部，_TuiSlashConsole 通过 __getattr__ 将
未知属性代理到原始的 rich Console，保持 Textual 内部调用正常工作。
"""
from __future__ import annotations
import traceback
from typing import Any

from rich.markup import escape as _esc
from rich.markup import render as _rich_render_markup
from rich.errors import MarkupError
from textual.containers import VerticalScroll
from textual.widgets import Static


class _TuiSlashConsole:
    """slash handler 的 console 实现，代理未知属性到原始 rich Console。

    Args:
        container: VerticalScroll 会话区，slash 输出挂在这里。
        rich_console: Textual 原始 rich Console（保留以代理内部调用）。
    """

    def __init__(self, container: VerticalScroll, rich_console: Any | None = None) -> None:
        self._container = container
        self._rich_console = rich_console

    def __getattr__(self, name: str) -> Any:
        """代理未知属性到 rich Console（Textual 内部如 .render/.options/.size 等）。"""
        if self._rich_console is not None:
            return getattr(self._rich_console, name)
        raise AttributeError(f"_TuiSlashConsole has no attribute {name!r}")

    def print(self, *args: Any, **kwargs: Any) -> None:
        # slash handler 传 rich renderable 或 markup 字符串。挂 Static。
        # 字符串按 rich markup 处理，但调用方常把动态文本（异常消息、含 [ ] 的
        # 文件内容/正则）插进 markup（如 f"[red]{exc}[/red]"）——非法 markup 会让
        # Textual Static 在渲染期抛 MarkupError 崩掉整个会话区。这里 eagerly 校验：
        # markup 合法则原样挂（保留装饰），非法则整串 escape 后挂（纯文本兜底）。
        obj = args[0] if args else ""
        if isinstance(obj, str):
            try:
                _rich_render_markup(obj)  # 校验：非法 markup 在此抛 MarkupError
            except MarkupError:
                obj = _esc(obj)
        self._container.mount(Static(obj))
        self._container.anchor()

    def print_exception(self, *args: Any, **kwargs: Any) -> None:
        tb = traceback.format_exc()
        self._container.mount(Static(f"[red]{_esc(tb)}[/red]"))
        self._container.anchor()
