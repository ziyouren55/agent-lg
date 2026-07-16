"""run_turn 接 archive 的端到端集成测试。

钉死契约：
1. enabled + thread_id：跑完一轮后 .jsonl 存在，里面 Part 流可读
2. disabled：不创建任何文件
3. 无 thread_id（oneshot）：不创建任何文件
4. archive 写失败：只 warn，不影响 agent 输出
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.archive import load_session, list_sessions
from agent_lg.archive.store import JsonlSessionStore
from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript import AssistantText, UserText


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


def _make_app(*, with_checkpointer: bool = True) -> Any:
    return build_react_graph(
        llm=_FakeLLM(responses=[AIMessage(content="hi back")]),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde())
        if with_checkpointer
        else None,
    )


async def _drain(gen: Any) -> list[dict[str, Any]]:
    return [ev async for ev in gen]


@pytest.mark.asyncio
async def test_archive_enabled_writes_jsonl_and_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """enabled + thread_id：跑一轮后能从 jsonl 读回 transcript。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    await _drain(run_turn(app, "你好", thread_id="archive-it-1",
                          session_store=JsonlSessionStore(tmp_path)))

    # jsonl 存在
    jsonl = tmp_path / "threads" / "archive-it-1.jsonl"
    assert jsonl.exists(), f"应有 {jsonl}"

    # 反序列化 transcript：至少要有 UserText 和 AssistantText
    parts = load_session(tmp_path, "archive-it-1")
    types = [type(p).__name__ for p in parts]
    assert "UserText" in types, f"缺 UserText, types={types}"
    assert "AssistantText" in types, f"缺 AssistantText, types={types}"

    # 索引 entry 存在且 part_count 与文件一致
    entries = list_sessions(tmp_path)
    assert len(entries) == 1
    e = entries[0]
    assert e.thread_id == "archive-it-1"
    assert e.part_count == len(parts)
    assert e.title  # title 应非空


@pytest.mark.asyncio
async def test_archive_disabled_creates_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """archive_enabled=false：跑一轮也不创建文件。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "false")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    await _drain(run_turn(app, "你好", thread_id="archive-it-2"))

    # 整个目录应为空
    assert not (tmp_path / "threads").exists()
    assert not (tmp_path / "sessions.json").exists()


@pytest.mark.asyncio
async def test_archive_no_thread_id_creates_no_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """oneshot 模式（无 thread_id）：即使注入 store 也不写文件。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app(with_checkpointer=False)
    # 不传 thread_id：archive_tid is None → NullWriter，即便注入 store 也不落盘
    await _drain(run_turn(app, "你好", session_store=JsonlSessionStore(tmp_path)))

    assert not (tmp_path / "threads").exists()
    assert not (tmp_path / "sessions.json").exists()


@pytest.mark.asyncio
async def test_archive_write_failure_does_not_break_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """归档写失败只 warn，agent 流照常吐事件、状态照常更新。"""
    import logging

    from agent_lg.archive import writer as writer_mod

    def _boom(path: Path, lines: list[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setattr(writer_mod, "_append_lines", _boom)

    app = _make_app()
    with caplog.at_level(logging.WARNING):
        events = await _drain(run_turn(app, "你好", thread_id="archive-it-3",
                                       session_store=JsonlSessionStore(tmp_path)))

    # agent 流照常出事件
    assert any(ev.get("event") == "on_chain_end" for ev in events)

    # state 里 transcript 仍正常
    snapshot = await app.aget_state({"configurable": {"thread_id": "archive-it-3"}})
    transcript = snapshot.values.get("transcript", []) or []
    has_user = any(isinstance(p, UserText) for p in transcript)
    has_ai = any(isinstance(p, AssistantText) for p in transcript)
    assert has_user and has_ai

    # warning 已记录
    assert any(
        "archive append_diff failed" in rec.message for rec in caplog.records
    ), f"应记录 archive 失败 warning, records={[r.message for r in caplog.records]}"


@pytest.mark.asyncio
async def test_archive_user_text_persists_when_cancelled_before_first_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """中断打在第一个 superstep commit 之前：UserText 仍要落到 .jsonl。

    模拟方式：拉到第一个事件就 close 生成器，模拟 Ctrl+C 极早期击中。
    此时 checkpoint 还没 commit，aget_state 是空——靠入口预写救。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    gen = run_turn(app, "被中断的输入", thread_id="archive-it-cancel",
                   session_store=JsonlSessionStore(tmp_path))
    # 拉一个事件就退（模拟超快手 Ctrl+C）
    async for _ in gen:
        break
    await gen.aclose()

    # UserText 必须已经落盘（来自入口预写）
    parts = load_session(tmp_path, "archive-it-cancel")
    assert len(parts) >= 1
    assert isinstance(parts.parts[0], UserText)
    assert parts.parts[0].content == "被中断的输入"
