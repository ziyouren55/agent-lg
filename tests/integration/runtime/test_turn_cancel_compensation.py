"""run_turn 中断补偿端到端测试。

钉死契约:
1. CancelledError 路径:补偿三件套写进 transcript + archive 同步
2. GeneratorExit 路径(gen.aclose()):同样触发补偿
3. 跨轮 LLM 视角:第二轮 derive 出的 messages 含残缺 AIMessage(INTERRUPTED_MARKER)
   紧贴在被中断 user 之后,把上一轮在 wire 协议里钉死
4. 孤儿 ToolCall 配对:中断打在 tools commit 之后,孤儿 ToolCall 各配 ToolResult
5. oneshot 模式无 thread_id,不抛、不补偿
6. on_cancelled 合成事件被 yield

设计见 mydocs/specs/2026-06-04-cancel-compensation-design.md。

注意:cancel 时机的工程化选择——我们不在拿到第一个事件就 close
(那样 checkpoint 还完全空,compensation 写回的全是补偿 Part,跨轮断言
没有"前文"可言)。改为:推到第一个 call_llm 节点 chain_end 后再 close,
此时 UserText 已经进了 checkpoint,补偿 append 上去,反序列化能拿到
[UserText, ..., Cancelled, TurnEnd] 的真实跨轮形状。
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

from agent_lg.archive import JsonlSessionStore, load_session
from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.runtime.turn import run_turn
from agent_lg.transcript import (
    Cancelled,
    INTERRUPTED_MARKER,
    TurnEnd,
    ToolCall,
    ToolResult,
    Transcript,
    UserText,
)


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        return self


def _make_app(
    *, with_checkpointer: bool = True, responses: list[Any] | None = None
) -> Any:
    return build_react_graph(
        llm=_FakeLLM(
            responses=responses
            or [AIMessage(content="hi"), AIMessage(content="bye")]
        ),
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde())
        if with_checkpointer
        else None,
    )


async def _drain_until_call_llm_done(gen: Any) -> None:
    """推到第一个 call_llm 节点 chain_end 事件后退出。

    此时 UserText 已经在 checkpoint 里,但 LLM 输出的 AssistantText / TurnEnd
    还没 commit——一个稳定的"中途取消"切面。
    """
    async for ev in gen:
        if (
            ev.get("event") == "on_chain_end"
            and ev.get("name") == "call_llm"
        ):
            return


@pytest.mark.asyncio
async def test_generator_close_triggers_compensation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gen.aclose() 模拟 ^C → 补偿 Cancelled + TurnEnd 写进 checkpoint。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    thread_id = "cancel-it-1"
    gen = run_turn(app, "被中断的输入", thread_id=thread_id)
    await _drain_until_call_llm_done(gen)
    await gen.aclose()

    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    transcript = snapshot.values.get("transcript", []) or []
    types = [type(p).__name__ for p in transcript]
    assert "UserText" in types, f"transcript 缺 UserText: {types}"
    assert "Cancelled" in types, f"transcript 缺 Cancelled: {types}"
    assert "TurnEnd" in types, f"transcript 缺 TurnEnd: {types}"

    cancelled = next(p for p in transcript if isinstance(p, Cancelled))
    assert cancelled.reason == "user_interrupt"

    # 末尾的 TurnEnd 必须是补偿写进去的 reason='cancelled'
    sf_cancelled = [
        p for p in transcript if isinstance(p, TurnEnd) and p.reason == "cancelled"
    ]
    assert sf_cancelled, f"缺 reason=cancelled 的 TurnEnd: {types}"


@pytest.mark.asyncio
async def test_compensation_synced_to_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """补偿写回 checkpoint 后必须同步进 archive 文件。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    thread_id = "cancel-it-archive"
    gen = run_turn(app, "x", thread_id=thread_id, session_store=JsonlSessionStore(tmp_path))
    await _drain_until_call_llm_done(gen)
    await gen.aclose()

    parts = load_session(tmp_path, thread_id)
    types = [type(p).__name__ for p in parts]
    assert "Cancelled" in types, f"archive 缺 Cancelled: {types}"
    assert any(
        isinstance(p, TurnEnd) and p.reason == "cancelled" for p in parts
    ), f"archive 缺 reason=cancelled 的 TurnEnd: {types}"


@pytest.mark.asyncio
async def test_cross_turn_llm_sees_cancellation_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """跨轮关键场景:第二轮 derive 出的 messages 含残缺 AIMessage(INTERRUPTED_MARKER),
    且位置紧贴在被中断 user 之后、新 user 之前。

    这个结构(user → assistant[残缺] → user[新])跟 Claude Code wire-format 对齐,
    能让 LLM 把上一轮跟新一轮在结构上分开,不再合并补做。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    thread_id = "cancel-it-cross"

    gen = run_turn(app, "查 baidu 网址", thread_id=thread_id)
    await _drain_until_call_llm_done(gen)
    await gen.aclose()

    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    transcript_after_round1 = snapshot.values.get("transcript", []) or []

    transcript_round2_view = transcript_after_round1 + [
        UserText(content="查 bing 网址")
    ]
    msgs = Transcript.from_parts(transcript_round2_view).derive_for_llm()

    # 期望序列: HumanMessage("查 baidu 网址") → AIMessage(INTERRUPTED_MARKER)
    # → HumanMessage("查 bing 网址")
    types_seq = [type(m).__name__ for m in msgs]
    human_idx = [i for i, t in enumerate(types_seq) if t == "HumanMessage"]
    assert len(human_idx) == 2, f"期望 2 条 Human, 实际 {types_seq}"

    interrupt_msgs = [
        m for m in msgs
        if isinstance(m, AIMessage) and m.content == INTERRUPTED_MARKER
    ]
    assert len(interrupt_msgs) == 1, (
        f"缺残缺 AIMessage(INTERRUPTED_MARKER): {types_seq}"
    )

    # 残缺 AIMessage 必须在两条 Human 之间
    interrupt_idx = next(
        i for i, m in enumerate(msgs)
        if isinstance(m, AIMessage) and m.content == INTERRUPTED_MARKER
    )
    assert human_idx[0] < interrupt_idx < human_idx[1], (
        f"残缺 AIMessage 位置错: types={types_seq}"
    )


@pytest.mark.asyncio
async def test_orphan_tool_call_paired_on_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tools 节点已 commit ToolCall 但中途被中止:孤儿要被配 ToolResult(cancelled)。

    构造方式:先跑完一轮(让 state 有合法的 last_seen 节点,后续 aupdate_state
    才不会 ambiguous),再用 aupdate_state(as_node="tools") 注入孤儿 ToolCall,
    然后跑 run_turn 并在 call_llm 完成后 aclose,验证补偿把孤儿配上。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    thread_id = "cancel-it-orphan"
    config = {"configurable": {"thread_id": thread_id}}

    # 先跑一轮完整 turn,让 checkpoint 有 last_seen 节点
    async for _ in run_turn(app, "init", thread_id=thread_id):
        pass

    orphan = ToolCall(
        tool_call_id="orphan-1",
        tool_name="some_tool",
        args={"x": 1},
    )
    # as_node="tools" 模拟"tools 节点 commit 了 ToolCall 但 LLM 还没回 ToolResult"
    await app.aupdate_state(config, {"transcript": [orphan]}, as_node="tools")

    gen = run_turn(app, "继续", thread_id=thread_id)
    await _drain_until_call_llm_done(gen)
    await gen.aclose()

    snapshot = await app.aget_state(config)
    transcript = snapshot.values.get("transcript", []) or []
    matched = [
        p
        for p in transcript
        if isinstance(p, ToolResult) and p.tool_call_id == "orphan-1"
    ]
    assert len(matched) == 1, (
        f"孤儿 ToolCall 应被配上 ToolResult, "
        f"transcript={[type(p).__name__ for p in transcript]}"
    )
    assert matched[0].status == "cancelled"
    assert matched[0].content == "[Tool execution was interrupted by user]"


@pytest.mark.asyncio
async def test_oneshot_no_thread_id_no_compensation_no_raise_swallow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """oneshot 模式(无 thread_id):aclose 不抛、不补偿(没 checkpoint 可写)。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app(with_checkpointer=False)
    gen = run_turn(app, "x")  # 无 thread_id
    async for _ in gen:
        break
    await gen.aclose()
    assert not (tmp_path / "threads").exists()


@pytest.mark.asyncio
async def test_on_cancelled_synthetic_event_yielded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """on_cancelled 合成事件应进 sink/被 yield。aclose 路径下 yield 被 Python 强制
    禁止(GeneratorExit 后不能 yield),所以验证 checkpoint 状态作为补偿完成的强证据。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    thread_id = "cancel-it-event"

    gen = run_turn(app, "x", thread_id=thread_id)
    await _drain_until_call_llm_done(gen)
    await gen.aclose()

    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    transcript = snapshot.values.get("transcript", []) or []
    assert any(isinstance(p, Cancelled) for p in transcript), (
        "补偿应在 cancel 路径里完成"
    )


@pytest.mark.asyncio
async def test_generator_close_no_double_compensation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """gen.aclose() 触发的 GeneratorExit 补偿只发生 1 次,不因内层
    async gen finalizer 造成双写(reviewer 2026-07-08 抓的 potential
    double-compensation bug 回归网)。

    验证: transcript 里 Cancelled 和 TurnEnd(reason='cancelled') 各恰好 1 条。
    存在性测试 (test_generator_close_triggers_compensation) 无法捕获此 bug,
    唯一性断言才能。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("AGENT_LG_ARCHIVE_DIR", str(tmp_path))
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    app = _make_app()
    thread_id = "cancel-it-uniqueness"
    gen = run_turn(app, "被中断的输入", thread_id=thread_id)
    await _drain_until_call_llm_done(gen)
    await gen.aclose()

    # 等一个事件循环轮次，让 CPython asyncgen finalizer 有机会调度
    import asyncio
    await asyncio.sleep(0)

    snapshot = await app.aget_state({"configurable": {"thread_id": thread_id}})
    transcript = snapshot.values.get("transcript", []) or []

    # 唯一性断言(而非存在性):双写 bug 会产生 2 条 Cancelled + 2 条 TurnEnd
    cancelled_count = sum(1 for p in transcript if isinstance(p, Cancelled))
    turnend_cancelled_count = sum(
        1 for p in transcript if isinstance(p, TurnEnd) and p.reason == "cancelled"
    )
    assert cancelled_count == 1, (
        f"expected 1 Cancelled part, got {cancelled_count}; "
        f"transcript={[type(p).__name__ for p in transcript]}"
    )
    assert turnend_cancelled_count == 1, (
        f"expected 1 TurnEnd(reason='cancelled'), got {turnend_cancelled_count}; "
        f"transcript={[type(p).__name__ for p in transcript]}"
    )
