"""会话区薄 widget：UserMessage / ToolCallLine。

都封装 Textual Static，构造时传文本，只负责呈现。会话区（VerticalScroll）
按事件顺序 mount 它们。
"""

from __future__ import annotations

from rich.markup import escape as markup_escape
from textual.widgets import Static


class UserMessage(Static):
    """用户输入回显：`你 › <text>`。"""

    def __init__(self, text: str) -> None:
        # escape：用户输入可能含 [ ] 等 rich markup 元字符，避免被解析。
        super().__init__(f"[bold]你 ›[/bold] {markup_escape(text)}")


class ToolCallLine(Static):
    """工具调用紧凑行：`▸ <tool_name> <summary>`。"""

    def __init__(self, tool_name: str, summary: str = "") -> None:
        body = f"[cyan]▸[/cyan] [bold]{markup_escape(tool_name)}[/bold]"
        if summary:
            body += f" [dim]{markup_escape(summary)}[/dim]"
        super().__init__(body)
