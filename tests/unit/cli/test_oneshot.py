"""oneshot 流程测试：mock run_turn 替代真 graph runtime + FakeRenderer 替代
PanelRenderer，验证流程串联正确、异常自然冒泡。

策略：spec 决策 #5——CLI 测不再走 graph runtime 协议（astream_events），
只 mock 上游的 run_turn，断言 oneshot 把它接进 renderer + 处理异常的方式正确。
"""

from __future__ import annotations

from argparse import Namespace
from typing import AsyncIterator, NoReturn
from types import SimpleNamespace

import pytest

from agent_lg.cli import oneshot as oneshot_mod
from agent_lg.errors import ConfigError


def _make_fake_settings() -> SimpleNamespace:
    """只需满足 RuntimeRecursionConfig.from_settings + Settings.mcp_enabled 所需的字段。"""
    return SimpleNamespace(
        react_soft_limit=50,
        react_extension_grants=3,
        react_extension_size=50,
        react_hard_ceiling=500,
        mcp_enabled=False,  # 单元测试禁用 MCP,避免依赖外部进程
        mcp_debug=False,
        archive_enabled=False,  # 单元测试不需要归档
        archive_dir="",  # resolve_archive_dir fallback → cwd/.agent-lg/archive
        subagent_timeout_default_sec=300.0,
    )


class _FakeRenderer:
    """记录 render() 是否被调以及消费了多少事件 / finalize 调用次数。"""

    def __init__(self) -> None:
        self.consumed: list[dict] = []
        self.finalize_calls = 0

    async def render(self, events: AsyncIterator[dict]) -> None:
        async for ev in events:
            self.consumed.append(ev)

    async def finalize(self) -> None:
        self.finalize_calls += 1


def _make_fake_run_turn(
    events: list[dict] | None = None,
    *,
    raise_exc: Exception | None = None,
) -> tuple:
    """造一个假的 run_turn + 暴露 calls 列表。

    - events: 要 yield 的事件序列；None / [] 时不 yield 直接结束
    - raise_exc: 设了就在 yield 前 raise（模拟 graph / LLM 抛错）
    """
    calls: list[dict] = []
    seq = events or []

    async def fake_run_turn(app, user_input, *, thread_id=None, recursion_config=None, session_store=None):
        calls.append({"app": app, "user_input": user_input, "thread_id": thread_id})
        if raise_exc is not None:
            raise raise_exc
        for ev in seq:
            yield ev

    return fake_run_turn, calls


async def test_oneshot_runs_to_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    """正常路径：run_turn 正确接收 prompt + thread_id=None；事件流落到 renderer；finalize 被调。"""
    sentinel_app = object()
    fake_renderer = _FakeRenderer()
    fake_run_turn, calls = _make_fake_run_turn(
        events=[{"event": "on_chat_model_end", "data": {"output": None}}]
    )

    async def _build_app(settings, tools, blob_store=None, **kwargs) -> object:
        return sentinel_app

    async def _fake_assemble_tools(settings, blob_store=None, mcp_manager=None):
        return [], [], None

    monkeypatch.setattr(oneshot_mod, "_build_oneshot_app", _build_app)
    monkeypatch.setattr(oneshot_mod, "_build_oneshot_renderer", lambda console, debug: fake_renderer)
    monkeypatch.setattr(oneshot_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(oneshot_mod, "get_settings", _make_fake_settings)
    monkeypatch.setattr(oneshot_mod, "assemble_tools", _fake_assemble_tools)
    monkeypatch.setattr(oneshot_mod, "run_turn", fake_run_turn)

    await oneshot_mod.run_oneshot(Namespace(prompt="hello", debug=False))

    assert len(calls) == 1
    assert calls[0]["app"] is sentinel_app
    assert calls[0]["user_input"] == "hello"
    assert calls[0]["thread_id"] is None
    assert len(fake_renderer.consumed) == 1
    assert fake_renderer.finalize_calls == 1


def _make_fake_settings_mcp_on() -> SimpleNamespace:
    """fake settings with mcp_enabled=True to exercise manager construction."""
    ns = _make_fake_settings()
    ns.mcp_enabled = True
    return ns


async def test_run_oneshot_starts_manager_before_assemble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: mcp_manager.start() must fire BEFORE assemble_tools.

    If the order is reversed, McpSource.load() calls manager.list_tools()
    on an unconnected manager and gets [], freezing the graph with no MCP
    tools visible to the LLM.
    """
    calls: list[str] = []

    class FakeManager:
        async def start(self, progress_cb=None) -> None:
            calls.append("start")

        async def stop(self) -> None:
            calls.append("stop")

    fake_manager = FakeManager()

    async def _fake_assemble(settings, blob_store=None, mcp_manager=None):
        calls.append("assemble")
        return ([], [], None)

    sentinel_app = object()

    async def _fake_build_app(settings, tools, blob_store=None, **kwargs):
        return sentinel_app

    async def _fake_run_turn(app, prompt, *, recursion_config=None, session_store=None):
        calls.append("run_turn")
        return
        yield  # make it an async generator

    monkeypatch.setattr(oneshot_mod, "McpManager", lambda *a, **kw: fake_manager)
    monkeypatch.setattr(oneshot_mod, "assemble_tools", _fake_assemble)
    monkeypatch.setattr(oneshot_mod, "get_settings", _make_fake_settings_mcp_on)
    monkeypatch.setattr(oneshot_mod, "_build_oneshot_app", _fake_build_app)
    monkeypatch.setattr(oneshot_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(oneshot_mod, "run_turn", _fake_run_turn)

    fake_renderer = _FakeRenderer()
    monkeypatch.setattr(
        oneshot_mod, "_build_oneshot_renderer", lambda console, debug: fake_renderer
    )

    await oneshot_mod.run_oneshot(
        Namespace(prompt="hello", debug=False, no_mcp=False, mcp_config=None, mcp_debug=False)
    )

    assert "start" in calls, f"manager.start() was never called: {calls}"
    assert "assemble" in calls, f"assemble_tools was never called: {calls}"
    assert "stop" in calls, f"manager.stop() was never called: {calls}"

    start_i = calls.index("start")
    assemble_i = calls.index("assemble")
    stop_i = calls.index("stop")
    assert start_i < assemble_i, (
        f"start() must precede assemble_tools(); got order: {calls}"
    )
    assert stop_i > assemble_i, (
        f"stop() must come after assemble_tools(); got order: {calls}"
    )
    """决策 #12：app 组装阶段抛 ConfigError 必须冒泡（env 缺 key 等）。"""

    async def _boom(settings, tools, blob_store=None, **kwargs) -> NoReturn:
        raise ConfigError("missing LLM_API_KEY")

    async def _fake_assemble_tools(settings, blob_store=None, mcp_manager=None):
        return [], [], None

    monkeypatch.setattr(oneshot_mod, "_build_oneshot_app", _boom)
    monkeypatch.setattr(oneshot_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(oneshot_mod, "get_settings", _make_fake_settings)
    monkeypatch.setattr(oneshot_mod, "assemble_tools", _fake_assemble_tools)

    with pytest.raises(ConfigError, match="missing LLM_API_KEY"):
        await oneshot_mod.run_oneshot(Namespace(prompt="hello", debug=False))


async def test_oneshot_propagates_error_from_run_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """决策 #12：runtime 抛异常也必须冒泡，不被 oneshot 吃掉。

    同时 finalize 仍要被调（try/finally 保证收尾）。
    """
    sentinel_app = object()
    fake_renderer = _FakeRenderer()
    fake_run_turn, _ = _make_fake_run_turn(raise_exc=ConfigError("LLM rejected"))

    async def _build_app(settings, tools, blob_store=None, **kwargs) -> object:
        return sentinel_app

    async def _fake_assemble_tools(settings, blob_store=None, mcp_manager=None):
        return [], [], None

    monkeypatch.setattr(oneshot_mod, "_build_oneshot_app", _build_app)
    monkeypatch.setattr(oneshot_mod, "_build_oneshot_renderer", lambda console, debug: fake_renderer)
    monkeypatch.setattr(oneshot_mod, "load_dotenv", lambda: None)
    monkeypatch.setattr(oneshot_mod, "get_settings", _make_fake_settings)
    monkeypatch.setattr(oneshot_mod, "assemble_tools", _fake_assemble_tools)
    monkeypatch.setattr(oneshot_mod, "run_turn", fake_run_turn)

    with pytest.raises(ConfigError, match="LLM rejected"):
        await oneshot_mod.run_oneshot(Namespace(prompt="hello", debug=False))

    assert fake_renderer.finalize_calls == 1

