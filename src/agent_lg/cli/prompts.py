"""CLI 通用交互式 UX 原语:确认框 + 选择框。

纯 prompt_toolkit 封装,零 domain 耦合。domain 知识(怎么画一行、返哪个字段)
由 caller 通过 render_row 回调 + 取字段注入。

⚠️ tty 独占:confirm / pick 都是 pt 交互,独占 tty raw mode,与 REPL 主循环
stdin_source.read_line 抢同一 tty。只能在主循环 read_line 之外的时机调用
(如 slash dispatch,那时主 read_line 已返回);否则挂死。
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TypeVar

from prompt_toolkit import PromptSession
from prompt_toolkit.application import Application
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl

logger = logging.getLogger(__name__)

T = TypeVar("T")


async def confirm(prompt: str, *, default: bool = False) -> bool:
    """y/N 确认框。返 True=确认,False=否/取消。

    判定:输入 strip().lower() 为 "y"/"yes" → True;空输入 → default;
    其余任何非空输入(含 "n"/"no" 及乱敲)→ False。Esc/Ctrl+C(KeyboardInterrupt)
    / Ctrl+D(EOFError)→ default。

    危险操作传 default=False:任何手滑/逆境都安全落到"不执行"。

    ⚠️ tty 独占,见模块 docstring。
    """
    session: PromptSession[str] = PromptSession()
    suffix = " [Y/n] " if default else " [y/N] "
    try:
        answer = await session.prompt_async(prompt + suffix)
    except (KeyboardInterrupt, EOFError):
        return default
    text = answer.strip().lower()
    if not text:
        return default
    return text in ("y", "yes")


async def pick(
    items: Sequence[T],
    *,
    render_row: Callable[[T, bool], tuple[str, str]],
    header: str = "",
    footer: str = "↑↓ 选择   Enter 确认   Esc/q/Ctrl+C 取消",
) -> T | None:
    """↑↓ 选单。返选中的 item 本身(泛型 T)或 None(用户取消/空 items)。

    render_row(item, selected) -> (style_class, text):caller 注入,把一个 item
    画成一行 —— 唯一的 domain 注入点。text 需自带换行符 "\\n"。

    ⚠️ tty 独占,见模块 docstring。
    """
    if not items:
        return None

    selected = [0]  # list 包一层让闭包能改

    def render() -> list[tuple[str, str]]:
        lines: list[tuple[str, str]] = []
        if header:
            lines.append(("class:picker.header", header + "\n"))
            lines.append(("class:picker.header", "─" * 60 + "\n"))
        for i, item in enumerate(items):
            lines.append(render_row(item, i == selected[0]))
        lines.append(("class:picker.header", "─" * 60 + "\n"))
        lines.append(("class:picker.help", footer + "\n"))
        return lines

    kb = KeyBindings()

    @kb.add("up")
    def _(event) -> None:
        selected[0] = max(0, selected[0] - 1)

    @kb.add("down")
    def _(event) -> None:
        selected[0] = min(len(items) - 1, selected[0] + 1)

    @kb.add("enter")
    def _(event) -> None:
        event.app.exit(result=items[selected[0]])  # 返 item 本身

    @kb.add("escape")
    @kb.add("q")
    @kb.add("c-c")
    def _(event) -> None:
        event.app.exit(result=None)

    app: Application[T | None] = Application(
        layout=Layout(HSplit([Window(FormattedTextControl(render))])),
        key_bindings=kb,
        full_screen=False,
    )
    return await app.run_async()
