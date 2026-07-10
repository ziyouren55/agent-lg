"""cli/prompts.py confirm + pick 单测。

pt Application 交互本身(↑↓ 实际按键)沿用 session_picker 策略:辅助逻辑单测
+ 交互留手测。confirm 走 mock PromptSession.prompt_async。
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from agent_lg.cli.prompts import confirm


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_input, default, expected",
    [
        ("y", False, True),
        ("Y", False, True),
        ("yes", False, True),
        ("YES", False, True),
        ("n", False, False),
        ("no", False, False),
        ("x", False, False),      # 乱敲非空 → False
        ("", False, False),       # 空 → default(False)
        ("", True, True),         # 空 → default(True)
        ("n", True, False),       # 显式 n 覆盖 default=True
        ("  y  ", False, True),   # strip
    ],
)
async def test_confirm_parses_input(user_input, default, expected) -> None:
    with patch("agent_lg.cli.prompts.PromptSession") as mock_cls:
        mock_session = mock_cls.return_value
        mock_session.prompt_async = AsyncMock(return_value=user_input)
        result = await confirm("continue?", default=default)
    assert result is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [KeyboardInterrupt, EOFError])
async def test_confirm_cancel_returns_default(exc) -> None:
    """Ctrl+C(KeyboardInterrupt)/ Ctrl+D(EOFError)→ 返 default。"""
    with patch("agent_lg.cli.prompts.PromptSession") as mock_cls:
        mock_session = mock_cls.return_value
        mock_session.prompt_async = AsyncMock(side_effect=exc())
        # default=False → False
        assert await confirm("continue?", default=False) is False
        # default=True → True
        assert await confirm("continue?", default=True) is True
