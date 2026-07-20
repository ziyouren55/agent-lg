"""integration/web 共享 fixtures。

web_state_factory：构造含真实字段的 WebState，graph/blob_store 用占位对象
（monkeypatch 测不会跑到 run_turn 内部，不需要真 graph）。e2e 测可在
web_state_factory() 调用后换真 app。
"""

from __future__ import annotations

from typing import Callable
from unittest.mock import MagicMock

import pytest

from agent_lg.archive.store import NullSessionStore
from agent_lg.config.settings import Settings
from agent_lg.web.deps import WebState


def _make_settings() -> Settings:
    return Settings(
        _env_file=None,
        LLM_API_KEY="k",
        LLM_BASE_URL="http://test",
        LLM_MODEL_ID="m",
        LLM_API_PROVIDER="litellm",
        LLM_MODEL_PROVIDER="openai",
    )


@pytest.fixture
def web_state_factory() -> Callable[[], WebState]:
    """返回一个工厂函数，每次调用产生独立的 WebState（占位 graph + NullSessionStore）。

    monkeypatch 测中 run_turn 被替换，graph 只是占位；e2e 测可在拿到
    WebState 后再换 .app 字段。
    """

    def factory() -> WebState:
        return WebState(
            app=MagicMock(),  # monkeypatch 测不走 run_turn，graph 为占位
            blob_store=MagicMock(),
            session_store=NullSessionStore(),
            settings=_make_settings(),
        )

    return factory
