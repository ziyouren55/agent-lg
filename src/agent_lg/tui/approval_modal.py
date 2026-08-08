"""ApprovalModal：Textual 模态审批弹窗（纯 UI，按键 → dismiss(ApprovalReply)）。

纯 UI：只 import DTO + Textual，不碰 gate/pending。dismiss 把 reply 交回
push_screen 的 callback，resolve 由 app 侧回调做（保持模态可独立单测）。

ESC = 拒绝当前工具（模态吃掉这个键，不穿透到 turn 取消）——ModalScreen 是活动
screen 时其 escape binding 天然优先于 App 级 abort_turn binding。
"""
from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from agent_lg.permissions.models import ApprovalReply, ApprovalRequest


class ApprovalModal(ModalScreen[ApprovalReply]):
    """审批模态：显示工具名/参数/reason + 1/2/3 三选。"""

    CSS = """
    ApprovalModal {
        align: center middle;
    }
    ApprovalModal > Vertical {
        width: 70%;
        max-width: 90;
        height: auto;
        padding: 1 2;
        border: thick $warning;
        background: $surface;
    }
    ApprovalModal .title {
        text-style: bold;
        color: $warning;
    }
    ApprovalModal .options {
        margin-top: 1;
        text-style: bold;
    }
    """

    BINDINGS = [
        ("1", "reply_once", "允许一次"),
        ("2", "reply_session", "本会话允许"),
        ("3", "reply_deny", "拒绝"),
        ("escape", "reply_deny", "拒绝"),
    ]

    def __init__(self, request: ApprovalRequest) -> None:
        super().__init__()
        self._request = request

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(f"⚠ 审批请求：{self._request.tool_name}", classes="title")
            yield Static(self._request.args_summary)
            yield Static(f"原因：{self._request.reason}")
            yield Static("[1] 允许一次   [2] 本会话允许   [3] 拒绝", classes="options")

    def action_reply_once(self) -> None:
        self.dismiss(ApprovalReply(decision="allow", scope="once"))

    def action_reply_session(self) -> None:
        self.dismiss(ApprovalReply(decision="allow", scope="session"))

    def action_reply_deny(self) -> None:
        self.dismiss(ApprovalReply(decision="deny"))
