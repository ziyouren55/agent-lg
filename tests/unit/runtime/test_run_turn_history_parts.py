"""run_turn 的 history_parts / archive_thread_id 可选参数。

守护:①向后兼容(CLI 不传新参数逐字等价原行为)②web 新语义(历史拼接 +
archive 只写本轮新 Part,不重写历史)。
"""

from __future__ import annotations

from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.archive.store import JsonlSessionStore
from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript.parts import AssistantText, UserText


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _settings(tmp_path):
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="k", LLM_BASE_URL="http://t",
        LLM_MODEL_ID="m", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
        AGENT_LG_ARCHIVE_ENABLED=True, AGENT_LG_ARCHIVE_DIR=str(tmp_path / "archive"),
    )


def _build_app(llm):
    return build_react_graph(
        llm=llm, tools=[], checkpointer=InMemorySaver(serde=make_repl_serde()),
    )


@pytest.mark.asyncio
async def test_history_parts_none_uses_initial_state(tmp_path, monkeypatch) -> None:
    """CLI 路径:history_parts=None → inputs.transcript 只含本轮 UserText。"""
    monkeypatch.setattr("agent_lg.runtime.turn.get_settings", lambda: _settings(tmp_path))
    captured: dict = {}

    import agent_lg.runtime.turn as turn_mod
    orig = turn_mod.run_agent_stream

    async def _spy(app, inputs, config, **kw):
        captured["inputs"] = inputs
        async for ev in orig(app, inputs, config, **kw):
            yield ev

    monkeypatch.setattr(turn_mod, "run_agent_stream", _spy)

    llm = _FakeLLM(responses=[AIMessage(content="hi")])
    async for _ in run_turn(_build_app(llm), "hello", thread_id="t1"):
        pass

    transcript = captured["inputs"]["transcript"]
    assert len(transcript) == 1
    assert isinstance(transcript[0], UserText)
    assert transcript[0].content == "hello"


@pytest.mark.asyncio
async def test_history_parts_prepended_before_new_user_text(tmp_path, monkeypatch) -> None:
    """web 路径:history_parts=[...] → inputs.transcript = [*history, UserText(本轮)]。"""
    monkeypatch.setattr("agent_lg.runtime.turn.get_settings", lambda: _settings(tmp_path))
    captured: dict = {}

    import agent_lg.runtime.turn as turn_mod
    orig = turn_mod.run_agent_stream

    async def _spy(app, inputs, config, **kw):
        captured["inputs"] = inputs
        async for ev in orig(app, inputs, config, **kw):
            yield ev

    monkeypatch.setattr(turn_mod, "run_agent_stream", _spy)

    history = [UserText(content="旧问题"), AssistantText(content="旧回答")]
    llm = _FakeLLM(responses=[AIMessage(content="新回答")])
    async for _ in run_turn(
        _build_app(llm), "新问题",
        thread_id="ckpt-tmp", archive_thread_id="sess1", history_parts=history,
    ):
        pass

    transcript = captured["inputs"]["transcript"]
    # 历史 2 条 + 本轮 UserText 1 条
    assert len(transcript) == 3
    assert transcript[0].content == "旧问题"
    assert transcript[1].content == "旧回答"
    assert isinstance(transcript[2], UserText)
    assert transcript[2].content == "新问题"


@pytest.mark.asyncio
async def test_archive_only_writes_new_part_not_replayed_history(tmp_path, monkeypatch) -> None:
    """web 路径 archive 只写本轮新 UserText,不重写 history_parts(防二次增长)。"""
    monkeypatch.setattr("agent_lg.runtime.turn.get_settings", lambda: _settings(tmp_path))

    captured_writes: list[list] = []

    from agent_lg.archive.writer import ArchiveWriter

    orig_append_new = ArchiveWriter.append_new

    # spy 依赖 JsonlSessionStore.writer() 返回 ArchiveWriter 实例；
    # 若将来 SessionWriter 实现换掉，这里会失灵而暴露。
    def _spy_append_new(self, parts):
        captured_writes.append(list(parts))
        return orig_append_new(self, parts)

    monkeypatch.setattr(ArchiveWriter, "append_new", _spy_append_new)

    history = [UserText(content="旧问题"), AssistantText(content="旧回答")]
    llm = _FakeLLM(responses=[AIMessage(content="新回答")])
    archive_dir = tmp_path / "archive"
    async for _ in run_turn(
        _build_app(llm), "新问题",
        thread_id="ckpt-tmp", archive_thread_id="sess1", history_parts=history,
        session_store=JsonlSessionStore(archive_dir),
    ):
        pass

    # 入口 append_new 只应写本轮 UserText(1 条),不含 history 的 2 条
    entry_write = captured_writes[0]
    assert len(entry_write) == 1
    assert isinstance(entry_write[0], UserText)
    assert entry_write[0].content == "新问题"
    # 绝不能出现历史内容
    assert all(getattr(p, "content", None) not in ("旧问题", "旧回答") for p in entry_write)


@pytest.mark.asyncio
async def test_archive_thread_id_overrides_filename(tmp_path, monkeypatch) -> None:
    """archive_thread_id 决定 archive 文件名;None 时回退 thread_id。"""
    monkeypatch.setattr("agent_lg.runtime.turn.get_settings", lambda: _settings(tmp_path))

    captured_ids: list[str] = []
    from agent_lg.archive.writer import ArchiveWriter
    orig_init = ArchiveWriter.__init__

    # spy 依赖 JsonlSessionStore.writer() 返回 ArchiveWriter 实例；
    # 若将来 SessionWriter 实现换掉，这里会失灵而暴露。
    def _spy_init(self, *, thread_id, archive_dir):
        captured_ids.append(thread_id)
        orig_init(self, thread_id=thread_id, archive_dir=archive_dir)

    monkeypatch.setattr(ArchiveWriter, "__init__", _spy_init)

    llm = _FakeLLM(responses=[AIMessage(content="a"), AIMessage(content="b")])
    archive_dir = tmp_path / "archive"
    store = JsonlSessionStore(archive_dir)
    # web: 传 archive_thread_id → 用它
    async for _ in run_turn(
        _build_app(llm), "q", thread_id="ckpt-tmp",
        archive_thread_id="sess1", history_parts=[],
        session_store=store,
    ):
        pass
    assert captured_ids[-1] == "sess1"

    # CLI: 不传 archive_thread_id → 回退 thread_id
    async for _ in run_turn(_build_app(llm), "q2", thread_id="cli-thread",
                            session_store=store):
        pass
    assert captured_ids[-1] == "cli-thread"
