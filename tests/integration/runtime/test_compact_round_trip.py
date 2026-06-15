"""跨轮 compact round-trip 集成测试。

钉死三条链路：
  1. transcript 超阈值时自动触发 compact，transcript 里出现 Compaction 锚点
  2. 压缩后 derive_for_llm 只看 tail + summary（q0 那条早期消息消失）
  3. Compaction Part 经 checkpoint 反序列化后不退化成 dict

测试结构：用 monkeypatch.setenv 注入小阈值（2000 chars trigger），
build_react_graph 之前 cache_clear() 让新 env 生效。
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.transcript import (
    AssistantText,
    Compaction,
    UserText,
)
from agent_lg.transcript import Transcript


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args, **kwargs):  # type: ignore[override]
        return self


def _long_transcript(n_pairs: int, content_chars: int = 200) -> list:
    """生成 n_pairs × 2 条 transcript，每条内容约 content_chars 字符。"""
    out = []
    blob = "x" * content_chars
    for i in range(n_pairs):
        out.append(UserText(content=f"q{i} {blob}"))
        out.append(AssistantText(content=f"a{i} {blob}"))
    return out


def _make_app(monkeypatch, responses: list[AIMessage], thread_id: str):
    """公共构建逻辑：注入小窗口 + 小 buffer 让 chars/4 降级路径触发,清缓存,构建图。

    threshold_tokens = MODEL_CONTEXT_WINDOW - COMPACT_BUFFER_TOKENS = 2010 - 10 = 2000。
    种入的 transcript ~8K chars,首轮 last_input_tokens=0 走 chars/4 → 8000//4=2000 >=
    2000 → 触发 (与旧 COMPACT_TRIGGER_CHARS=2000 等价)。
    """
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("MODEL_CONTEXT_WINDOW", "2010")
    monkeypatch.setenv("COMPACT_BUFFER_TOKENS", "10")
    monkeypatch.setenv("COMPACT_PRESERVE_RECENT_CHARS", "800")
    monkeypatch.setenv("COMPACT_SUMMARY_MAX_CHARS", "4000")
    monkeypatch.setenv("COMPACT_ENABLED", "true")

    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    fake = _FakeLLM(responses=responses)
    app = build_react_graph(
        llm=fake,
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )
    config = {"configurable": {"thread_id": thread_id}}
    return app, config


@pytest.mark.asyncio
async def test_auto_compact_triggers_when_over_threshold(monkeypatch) -> None:
    """transcript 超过 2000 chars 阈值时，图自动走 compact 节点。

    断言：
    - transcript 中出现至少一个 Compaction 锚点
    - transcript 中恰好有一个 AssistantText 带 is_summary=True
    """
    summary_response = AIMessage(content="这是历史对话的摘要。")
    final_response = AIMessage(content="好的，明白了。")

    app, config = _make_app(
        monkeypatch,
        responses=[summary_response, final_response],
        thread_id="compact-it-1",
    )

    # 种入 ~20 对 × ~202 chars = ~8080 chars >> 2000 threshold
    initial = _long_transcript(n_pairs=20, content_chars=200)
    await app.aupdate_state(
        config,
        {
            "transcript": initial,
            "reflection_count": 0,
            "reflection_events": [],
            "prune_events": [],
            "compact_events": [],
        },
    )

    # ainvoke 追加一条新 UserText，触发 route_compact → compact → call_llm
    await app.ainvoke(
        {"transcript": [UserText(content="再来")]},
        config=config,
    )

    snapshot = await app.aget_state(config)
    transcript = snapshot.values["transcript"]

    # 断言 1：存在 Compaction 锚点
    compactions = [p for p in transcript if isinstance(p, Compaction)]
    assert len(compactions) >= 1, (
        f"compact 节点应向 transcript 写入 Compaction，但未找到。"
        f"transcript types: {[type(p).__name__ for p in transcript]}"
    )

    # 断言 2：恰好有一条 is_summary=True 的 AssistantText
    summaries = [
        p
        for p in transcript
        if isinstance(p, AssistantText) and p.metadata.get("is_summary") is True
    ]
    assert len(summaries) == 1, (
        f"期望恰好 1 条 is_summary=True AssistantText，实际找到 {len(summaries)} 条。"
        f"transcript types: {[type(p).__name__ for p in transcript]}"
    )

    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_after_compact_derive_only_sees_tail(monkeypatch) -> None:
    """压缩后 derive_for_llm 只看 summary + tail，早期消息（q0）消失。

    断言：
    - filter_compacted 后的列表长度 < 原始 transcript 长度
    - filtered[0] 是 is_summary=True 的 AssistantText
    - derive_for_llm 渲染成字符串后，"q0" 不在其中（第一条用户消息被压缩掉）
    """
    summary_response = AIMessage(content="这是历史对话的摘要。")
    final_response = AIMessage(content="好的，明白了。")

    app, config = _make_app(
        monkeypatch,
        responses=[summary_response, final_response],
        thread_id="compact-it-2",
    )

    initial = _long_transcript(n_pairs=20, content_chars=200)
    await app.aupdate_state(
        config,
        {
            "transcript": initial,
            "reflection_count": 0,
            "reflection_events": [],
            "prune_events": [],
            "compact_events": [],
        },
    )
    await app.ainvoke(
        {"transcript": [UserText(content="再来")]},
        config=config,
    )

    snapshot = await app.aget_state(config)
    full_transcript = snapshot.values["transcript"]

    # 确保有 Compaction（前提条件）
    compactions = [p for p in full_transcript if isinstance(p, Compaction)]
    assert len(compactions) >= 1, "前提失败：没有触发 compact，无法验证 derive 逻辑"

    # 断言 1：filter_compacted 之后更短
    filtered = Transcript.from_parts(full_transcript).filter_compacted().parts
    assert len(filtered) < len(full_transcript), (
        f"filter_compacted 后应更短，full={len(full_transcript)}, filtered={len(filtered)}"
    )

    # 断言 2：filtered[0] 是 summary
    assert isinstance(filtered[0], AssistantText), (
        f"filtered[0] 应是 AssistantText，实际是 {type(filtered[0]).__name__}"
    )
    assert filtered[0].metadata.get("is_summary") is True, (
        f"filtered[0].metadata 应有 is_summary=True，实际是 {filtered[0].metadata}"
    )

    # 断言 3：derive_for_llm 渲染后不含 q0（最早一条用户消息）
    messages = Transcript.from_parts(full_transcript).derive_for_llm()
    rendered = " ".join(
        m.content if isinstance(m.content, str) else str(m.content)
        for m in messages
    )
    assert "q0 " not in rendered, (
        f"q0（第一条用户消息）经压缩后不应出现在 derive_for_llm 视图里，"
        f"但在渲染结果中发现了。rendered[:200]={rendered[:200]}"
    )

    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_compact_round_trip_through_checkpoint(monkeypatch) -> None:
    """Compaction Part 经 InMemorySaver(make_repl_serde()) round-trip 不退化成 dict。

    断言：
    - transcript 中至少找到 1 个 Compaction 实例（非 dict）
    - 最后一个 Compaction 的 tail_start_id 是 str
    """
    summary_response = AIMessage(content="这是历史对话的摘要。")
    final_response = AIMessage(content="好的，明白了。")

    app, config = _make_app(
        monkeypatch,
        responses=[summary_response, final_response],
        thread_id="compact-it-3",
    )

    initial = _long_transcript(n_pairs=20, content_chars=200)
    await app.aupdate_state(
        config,
        {
            "transcript": initial,
            "reflection_count": 0,
            "reflection_events": [],
            "prune_events": [],
            "compact_events": [],
        },
    )
    await app.ainvoke(
        {"transcript": [UserText(content="再来")]},
        config=config,
    )

    snapshot = await app.aget_state(config)
    transcript = snapshot.values["transcript"]

    # 断言 1：至少有 1 个 Compaction（真实类型，不是 dict）
    compactions = [p for p in transcript if isinstance(p, Compaction)]
    assert len(compactions) >= 1, (
        f"期望 transcript 里有 Compaction 实例，但未找到。"
        f"transcript types: {[type(p).__name__ for p in transcript]}"
    )

    # 额外检查：没有 Compaction 退化成 dict 的情况
    dict_compactions = [
        p
        for p in transcript
        if isinstance(p, dict) and p.get("type") == "compaction"
    ]
    assert len(dict_compactions) == 0, (
        f"发现 {len(dict_compactions)} 个 Compaction 退化成 dict——"
        "make_repl_serde() 白名单缺 Compaction 类型？"
    )

    # 断言 2：最后一个 Compaction 的 tail_start_id 是 str（非损坏）
    assert isinstance(compactions[-1].tail_start_id, str), (
        f"Compaction.tail_start_id 应是 str，实际是 {type(compactions[-1].tail_start_id)}"
    )

    from agent_lg.config.settings import get_settings
    get_settings.cache_clear()
