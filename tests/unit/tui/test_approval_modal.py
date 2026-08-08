"""ApprovalModal 单测：按键 → dismiss(ApprovalReply) 映射 + 卡片展示。

被测契约 = 模态按键→reply 映射 + tool_name/args/reason 展示，不 mock 它。
用一个宿主 App push_screen 并读 dismiss 结果（wait_for_dismiss）。
"""
import pytest
from textual.app import App

from agent_lg.permissions.models import ApprovalReply, ApprovalRequest
from agent_lg.tui.approval_modal import ApprovalModal


def _req() -> ApprovalRequest:
    return ApprovalRequest(
        request_id="rid1",
        tool_name="run_shell",
        args_summary="command=rm -rf /tmp/x",
        reason="敏感命令",
        options=["once", "session", "deny"],
    )


class _Host(App):
    """宿主 App：把 push_screen 的 dismiss 结果存到 self.result。"""

    def __init__(self) -> None:
        super().__init__()
        self.result: ApprovalReply | None = None

    def show(self) -> None:
        def _cb(reply: ApprovalReply) -> None:
            self.result = reply
        self.push_screen(ApprovalModal(_req()), callback=_cb)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key,expected",
    [
        ("1", ApprovalReply(decision="allow", scope="once")),
        ("2", ApprovalReply(decision="allow", scope="session")),
        ("3", ApprovalReply(decision="deny")),
        ("escape", ApprovalReply(decision="deny")),
    ],
)
async def test_key_to_reply(key, expected):
    app = _Host()
    async with app.run_test() as pilot:
        app.call_after_refresh(app.show)
        await pilot.pause()
        await pilot.press(key)
        await pilot.pause()
        assert app.result == expected


@pytest.mark.asyncio
async def test_card_shows_request_fields():
    app = _Host()
    async with app.run_test() as pilot:
        app.call_after_refresh(app.show)
        await pilot.pause()
        modal = app.screen
        assert isinstance(modal, ApprovalModal)
        # 收集模态内所有 Static 文本
        from textual.widgets import Static
        texts = " ".join(str(w.render()) for w in modal.query(Static))
        assert "run_shell" in texts
        assert "rm -rf /tmp/x" in texts
        assert "敏感命令" in texts
