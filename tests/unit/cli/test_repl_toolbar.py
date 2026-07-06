"""tests for REPL bottom_toolbar wiring (context_status integration)."""

from __future__ import annotations

import asyncio
from io import StringIO
from typing import Any

import pytest
from rich.console import Console

from agent_lg.cli.context_status import ContextStatus
from agent_lg.cli.repl import Repl
from agent_lg.config.settings import Settings
from langchain_core.tools import BaseTool


# -- fakes -------------------------------------------------------------------


class _StatefulApp:
    """支持 aget_state 返指定 last_input_tokens + transcript 的 fake graph app。"""

    def __init__(
        self,
        *,
        last_input_tokens: int = 0,
        transcript: list[Any] | None = None,
    ) -> None:
        self._last_input_tokens = last_input_tokens
        self._transcript: list[Any] = list(transcript) if transcript else []

    def set_tokens(self, n: int) -> None:
        self._last_input_tokens = n

    async def aget_state(self, config: Any) -> Any:
        snap_tokens = self._last_input_tokens
        snap_transcript = list(self._transcript)

        class _Snap:
            values = {
                "last_input_tokens": snap_tokens,
                "transcript": snap_transcript,
            }

        return _Snap()

    async def aupdate_state(self, config: Any, values: Any) -> None:
        return None


class _NullSource:
    def __init__(self) -> None:
        self.cancel_event = asyncio.Event()

    async def read_line(self) -> str:
        raise EOFError

    async def close(self) -> None:
        pass


def _renderer_factory() -> Any:
    class _R:
        async def render(self, events: Any) -> None:
            pass

        async def finalize(self) -> None:
            pass

    return _R()


def _make_settings(monkeypatch: pytest.MonkeyPatch, *, ctx: int = 200_000) -> Settings:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    return Settings(  # type: ignore[call-arg]
        model_context_window=ctx,
        compact_buffer_tokens=20_000,
    )


def _make_repl(
    app: _StatefulApp,
    settings: Settings | None,
    *,
    tools: list[BaseTool] | None = None,
) -> Repl:
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    return Repl(
        app=app,  # type: ignore[arg-type]
        console=console,
        renderer_factory=_renderer_factory,
        source=_NullSource(),  # type: ignore[arg-type]
        settings=settings,
        tools=tools,
    )


# -- tests -------------------------------------------------------------------


def test_initial_last_input_tokens_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """新 Repl 的 _last_input_tokens 默认为 0 (首轮 0% 占比的契约)。"""
    app = _StatefulApp(last_input_tokens=999)
    repl = _make_repl(app, _make_settings(monkeypatch))
    # 还没调 _refresh_context_status
    assert repl._last_input_tokens == 0


def test_context_status_uses_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _make_settings(monkeypatch, ctx=200_000)
    repl = _make_repl(_StatefulApp(), settings)
    repl._last_input_tokens = 12_453
    status = repl.context_status()
    assert status.used_tokens == 12_453
    assert status.total_tokens == 200_000
    assert status.threshold_tokens == 200_000 - 20_000  # 180k
    # 真 input_tokens 路径,不该标记估算
    assert status.is_estimated is False


def test_context_status_no_settings_returns_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    """settings=None 兜底: 不抛, 返全 0 ContextStatus, format_toolbar 能跑。"""
    repl = _make_repl(_StatefulApp(), settings=None)
    status = repl.context_status()
    assert status == ContextStatus(used_tokens=0, total_tokens=0, threshold_tokens=0)
    assert status.is_estimated is False


def test_context_status_falls_back_to_chars_estimate_when_tokens_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """provider 不返 usage → last_input_tokens=0 → toolbar 应走 chars/4 估算
    + is_estimated=True,而不是骗人的 0%。"""
    from agent_lg.transcript.parts import UserText

    settings = _make_settings(monkeypatch, ctx=200_000)
    transcript = [UserText(content="x" * 4_000)]  # 4000 字符 → ~1000 tokens
    app = _StatefulApp(last_input_tokens=0, transcript=transcript)
    repl = _make_repl(app, settings)
    # 模拟 _refresh_context_status 之后 transcript 已被读到 (但 tokens 仍为 0)
    repl._last_transcript = transcript  # 缓存 transcript 用于估算
    status = repl.context_status()
    assert status.is_estimated is True
    assert status.used_tokens > 0  # 估算出来必须 > 0
    assert status.used_tokens <= 3_000  # transcript ~1000 + system_prompt ~1113, 留余量


def test_context_status_uses_real_tokens_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """last_input_tokens > 0 时优先用真值,即使 transcript 也很大。"""
    from agent_lg.transcript.parts import UserText

    settings = _make_settings(monkeypatch, ctx=200_000)
    transcript = [UserText(content="x" * 100_000)]  # 估算会很大
    app = _StatefulApp(last_input_tokens=42_000, transcript=transcript)
    repl = _make_repl(app, settings)
    repl._last_input_tokens = 42_000
    repl._last_transcript = transcript
    status = repl.context_status()
    assert status.is_estimated is False
    assert status.used_tokens == 42_000  # 真值,不是估算


@pytest.mark.asyncio
async def test_refresh_context_status_caches_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_refresh_context_status 同时缓存 transcript,供 chars/4 降级路径用。"""
    from agent_lg.transcript.parts import UserText

    transcript = [UserText(content="hello")]
    app = _StatefulApp(last_input_tokens=0, transcript=transcript)
    repl = _make_repl(app, _make_settings(monkeypatch))
    await repl._refresh_context_status()
    assert repl._last_input_tokens == 0
    assert len(repl._last_transcript) == 1


@pytest.mark.asyncio
async def test_refresh_context_status_reads_from_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_refresh_context_status 应从 app.aget_state 读 last_input_tokens 写缓存。"""
    app = _StatefulApp(last_input_tokens=42_000)
    repl = _make_repl(app, _make_settings(monkeypatch))
    assert repl._last_input_tokens == 0
    await repl._refresh_context_status()
    assert repl._last_input_tokens == 42_000


@pytest.mark.asyncio
async def test_refresh_context_status_swallows_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """state 读取异常时保留旧值, 不抛 (toolbar UI 不该让 REPL 崩)。"""
    class _BoomApp:
        async def aget_state(self, config: Any) -> Any:
            raise RuntimeError("checkpointer down")

    repl = _make_repl(_BoomApp(), _make_settings(monkeypatch))  # type: ignore[arg-type]
    repl._last_input_tokens = 5_000  # 假装上一次成功读到的值
    await repl._refresh_context_status()
    assert repl._last_input_tokens == 5_000  # 旧值保留


@pytest.mark.asyncio
async def test_refresh_ignores_invalid_token_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """state 中 last_input_tokens 类型不对 / 负数 → 保留旧值。"""
    class _WeirdApp:
        async def aget_state(self, config: Any) -> Any:
            class _Snap:
                values = {"last_input_tokens": -1}
            return _Snap()

    repl = _make_repl(_WeirdApp(), _make_settings(monkeypatch))  # type: ignore[arg-type]
    repl._last_input_tokens = 8_888
    await repl._refresh_context_status()
    assert repl._last_input_tokens == 8_888


def test_stdin_source_accepts_bottom_toolbar_kwarg() -> None:
    """StdinInputSource 构造接受 bottom_toolbar callable 而不抛 TypeError。

    实际 SIGINT guard 在 macOS / Linux 才装得上,这里我们只关心
    构造签名兼容; 用 monkeypatch 屏掉 guard 部分。
    """
    from unittest.mock import patch

    from agent_lg.cli.stdin_source import StdinInputSource

    loop = asyncio.new_event_loop()
    try:
        with patch(
            "agent_lg.cli.stdin_source._install_sigint_guard",
            return_value=(lambda: None, lambda: None),
        ):
            source = StdinInputSource(
                loop=loop,
                has_current_turn=lambda: False,
                bottom_toolbar=lambda: [("", "test")],
            )
            assert source._session.bottom_toolbar is not None
    finally:
        loop.close()


def test_repl_stores_tools_schema_text_when_tools_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repl 构造时传 tools 应算出非空 _tools_schema_text。"""
    from langchain_core.tools import tool

    @tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    settings = _make_settings(monkeypatch)
    repl = _make_repl(_StatefulApp(), settings, tools=[add])
    assert repl._tools_schema_text is not None
    assert "add" in repl._tools_schema_text

def test_repl_tools_schema_text_none_when_no_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未传 tools 时 _tools_schema_text 应为 None(不含 tools schema)。"""
    settings = _make_settings(monkeypatch)
    repl = _make_repl(_StatefulApp(), settings)
    assert repl._tools_schema_text is None
