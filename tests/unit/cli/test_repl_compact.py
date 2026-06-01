# tests/unit/cli/test_repl_compact.py
"""Repl._run_compact_now 行为测试。

策略：
- 用 _AsyncStatefulFakeApp 替代真 graph，支持 aget_state / aupdate_state。
- 用 FakeMessagesListChatModel 替代真 LLM。
- 用 monkeypatch.setenv 注入假 LLM_API_KEY 以满足 Settings 校验。
- 直接构造 Repl，传入 llm= 和 settings=，跳过 run_repl 工厂。
"""

from __future__ import annotations

from io import StringIO
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from rich.console import Console

from agent_lg.cli.repl import Repl
from agent_lg.config.settings import Settings
from agent_lg.transcript import AssistantText, Compaction, UserText


# ---------------------------------------------------------------------------
# Fake app with async aget_state / aupdate_state
# ---------------------------------------------------------------------------


class _AsyncStatefulFakeApp:
    """fake LangGraph app：支持 aget_state / aupdate_state。"""

    def __init__(self, initial_transcript: list) -> None:
        self._transcript: list = list(initial_transcript)
        self.update_calls: list[dict] = []

    async def aget_state(self, config: Any) -> Any:
        class _Snap:
            def __init__(self, transcript: list) -> None:
                self.values = {"transcript": list(transcript)}

        return _Snap(self._transcript)

    async def aupdate_state(self, config: Any, values: Any) -> None:
        self.update_calls.append(dict(values))
        new_parts = values.get("transcript", [])
        self._transcript.extend(new_parts)

    # not used in _run_compact_now, but keep stubs to be safe
    def get_state(self, config: Any) -> Any:  # noqa: D401
        class _Snap:
            def __init__(self, transcript: list) -> None:
                self.values = {"transcript": list(transcript)}

        return _Snap(self._transcript)

    def update_state(self, config: Any, values: Any) -> None:
        return None


# ---------------------------------------------------------------------------
# Fake input source + renderer stubs
# ---------------------------------------------------------------------------


class _NullInputSource:
    def __init__(self) -> None:
        import asyncio
        self.cancel_event = asyncio.Event()

    async def read_line(self) -> str:
        raise EOFError

    async def close(self) -> None:
        pass


class _NullRenderer:
    async def render(self, events: Any) -> None:
        pass

    async def finalize(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _make_test_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """注入假 LLM_API_KEY 并构造一个最小 Settings。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
    return Settings(  # type: ignore[call-arg]
        compact_enabled=True,
        compact_trigger_chars=2_000,
        compact_preserve_recent_chars=800,
        compact_summary_max_chars=4_000,
    )


def _make_repl(
    app: _AsyncStatefulFakeApp,
    llm: Any,
    settings: Settings,
) -> tuple[Repl, StringIO]:
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    source = _NullInputSource()

    renderer = _NullRenderer()

    repl = Repl(
        app=app,  # type: ignore[arg-type]
        console=console,
        renderer_factory=lambda: renderer,  # type: ignore[return-value]
        source=source,  # type: ignore[arg-type]
        llm=llm,
        settings=settings,
    )
    return repl, out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_compact_now_appends_summary_and_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """成功路径：compact_transcript 返回 [summary, anchor]，追加到 transcript，
    compact_events 也写入一条成功记录。"""
    settings = _make_test_settings(monkeypatch)

    # 足够长的 transcript，保证 pick_split_point 返回 > 0
    def _make_big_transcript(n: int = 20) -> list:
        out = []
        for i in range(n):
            out.append(UserText(content=f"q{i}-" + "x" * 100))
            out.append(AssistantText(content=f"a{i}-" + "y" * 100))
        return out

    initial = _make_big_transcript()
    app = _AsyncStatefulFakeApp(initial_transcript=initial)

    fake_llm = FakeMessagesListChatModel(
        responses=[AIMessage(content="## 目标\n做事\n## 关键上下文\n无")]
    )
    repl, out = _make_repl(app, fake_llm, settings)

    await repl._run_compact_now()

    # aupdate_state が呼ばれたこと
    assert len(app.update_calls) == 1
    update = app.update_calls[0]

    # transcript には summary + anchor の 2 件が追加されている
    appended = update["transcript"]
    assert len(appended) == 2
    summary, anchor = appended
    assert isinstance(summary, AssistantText)
    assert summary.metadata.get("is_summary") is True
    assert isinstance(anchor, Compaction)
    assert anchor.trigger == "manual"

    # compact_events が 1 件追加されている
    events = update["compact_events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["success"] is True
    assert ev["trigger"] == "manual"

    # console に成功メッセージが出力されている
    text = out.getvalue()
    assert "压缩完成" in text or "complete" in text.lower() or "字" in text


@pytest.mark.asyncio
async def test_run_compact_now_swallows_llm_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LLM が例外を投げても _run_compact_now は例外を伝播しない。
    compact_transcript が失敗記録を返すため aupdate_state は呼ばれる。"""
    settings = _make_test_settings(monkeypatch)

    def _make_big_transcript(n: int = 20) -> list:
        out = []
        for i in range(n):
            out.append(UserText(content=f"q{i}-" + "x" * 100))
            out.append(AssistantText(content=f"a{i}-" + "y" * 100))
        return out

    initial = _make_big_transcript()
    app = _AsyncStatefulFakeApp(initial_transcript=initial)

    class _BrokenLLM:
        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("network error")

    repl, out = _make_repl(app, _BrokenLLM(), settings)

    # should NOT raise
    await repl._run_compact_now()

    # LLM failure means compact_transcript returns ([], stats(success=False))
    # new_parts is [], so transcript update gets []
    # compact_events gets [failure stats]
    assert len(app.update_calls) == 1
    update = app.update_calls[0]
    appended = update["transcript"]
    assert appended == []  # no new parts

    events = update["compact_events"]
    assert len(events) == 1
    assert events[0]["success"] is False
    assert "network error" in events[0]["error_message"]

    # console に失敗メッセージが出力されている
    text = out.getvalue()
    assert "失败" in text or "error" in text.lower()


@pytest.mark.asyncio
async def test_run_compact_now_skips_when_not_enough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """transcript が短くて pick_split_point が 0 を返すとき LLM を呼ばず skip する。"""
    settings = _make_test_settings(monkeypatch)

    # とても短い transcript（preserve_recent_chars=800 に対して余裕で収まる）
    initial = [
        UserText(content="hi"),
        AssistantText(content="hello"),
    ]
    app = _AsyncStatefulFakeApp(initial_transcript=initial)

    llm_called: list[bool] = []

    class _TrackingLLM:
        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            llm_called.append(True)
            return AIMessage(content="should not be called")

    repl, out = _make_repl(app, _TrackingLLM(), settings)

    await repl._run_compact_now()

    assert llm_called == [], "LLM should not be called when skip"
    assert app.update_calls == [], "aupdate_state should not be called when skip"
    text = out.getvalue()
    assert "跳过" in text or "skip" in text.lower() or "不足" in text


@pytest.mark.asyncio
async def test_run_compact_now_skips_empty_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """transcript が空のとき何もしない。"""
    settings = _make_test_settings(monkeypatch)

    app = _AsyncStatefulFakeApp(initial_transcript=[])

    class _TrackingLLM:
        async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("LLM should not be called")

    repl, out = _make_repl(app, _TrackingLLM(), settings)

    await repl._run_compact_now()

    assert app.update_calls == []
    text = out.getvalue()
    assert "为空" in text or "skip" in text.lower() or "空" in text


@pytest.mark.asyncio
async def test_run_compact_now_no_llm_prints_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """llm=None のとき圧縮を実行せずエラーメッセージを表示する。"""
    settings = _make_test_settings(monkeypatch)

    app = _AsyncStatefulFakeApp(initial_transcript=[UserText(content="hi")])
    repl, out = _make_repl(app, None, settings)

    await repl._run_compact_now()

    assert app.update_calls == []
    text = out.getvalue()
    assert "llm" in text.lower() or "未初始化" in text


@pytest.mark.asyncio
async def test_run_compact_now_no_settings_prints_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """settings=None のとき圧縮を実行せずエラーメッセージを表示する。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    app = _AsyncStatefulFakeApp(initial_transcript=[UserText(content="hi")])
    fake_llm = FakeMessagesListChatModel(responses=[AIMessage(content="noop")])

    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    source = _NullInputSource()
    renderer = _NullRenderer()

    repl = Repl(
        app=app,  # type: ignore[arg-type]
        console=console,
        renderer_factory=lambda: renderer,  # type: ignore[return-value]
        source=source,  # type: ignore[arg-type]
        llm=fake_llm,
        settings=None,
    )

    await repl._run_compact_now()

    assert app.update_calls == []
    text = out.getvalue()
    assert "settings" in text.lower() or "未初始化" in text
