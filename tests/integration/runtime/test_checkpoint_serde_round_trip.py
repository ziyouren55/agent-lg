"""端到端回归：跨轮 checkpoint 真的能 round-trip 所有 Part 类型。

模拟 REPL 场景——用 build_react_graph + InMemorySaver(make_repl_serde()) +
同一 thread_id 跑两轮，断言：
  1. 第二轮入口能看到第一轮的 transcript Parts
  2. 这些 Parts 仍是原来的 pydantic 类（不是 dict / None）
  3. content 字段值无损

历史上这条 bug 表现为"REPL 跨轮失忆"——LLM 看不到上一轮 transcript，因为
JsonPlusSerializer 在白名单模式下对未注册类型反序列化时默默回成 dict/None。
单元层 test_checkpoint.py 钉住白名单类型集，这条钉住"白名单+saver+graph
组合在真实跨轮路径下确实 round-trip 成功"。
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.graphs.state import initial_react_state
from agent_lg.runtime.checkpoint import make_repl_serde
from agent_lg.transcript import (
    AssistantText,
    UserText,
)


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, *args, **kwargs):  # type: ignore[override]
        return self


@pytest.mark.asyncio
async def test_repl_serde_round_trips_transcript_across_turns(monkeypatch) -> None:
    """两轮 REPL 模拟：第二轮 snapshot 里能看到第一轮的 UserText/AssistantText
    pydantic 实例（不是 dict）。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    from agent_lg.config.settings import get_settings

    get_settings.cache_clear()

    fake = _FakeLLM(
        responses=[
            AIMessage(content="第一轮答复"),
            AIMessage(content="第二轮答复"),
        ]
    )
    app = build_react_graph(
        llm=fake,
        tools=[],
        checkpointer=InMemorySaver(serde=make_repl_serde()),
    )
    config = {"configurable": {"thread_id": "round-trip-test"}}

    # Turn 1
    async for _ in app.astream_events(
        initial_react_state("用户第一轮问题"), config=config, version="v2"
    ):
        pass

    # Turn 2 — 同一 thread_id，新 UserText append 进去
    async for _ in app.astream_events(
        initial_react_state("用户第二轮问题"), config=config, version="v2"
    ):
        pass

    snapshot = await app.aget_state(config)
    transcript = snapshot.values["transcript"]

    # 关键断言 1：第二轮 snapshot 必须看得见第一轮的 UserText
    user_texts = [p for p in transcript if isinstance(p, UserText)]
    user_contents = [p.content for p in user_texts]
    assert "用户第一轮问题" in user_contents, (
        f"第一轮 UserText 在第二轮 snapshot 里丢了——白名单 serde 没注册 UserText？"
        f"实际 transcript types: {[type(p).__name__ for p in transcript]}"
    )
    assert "用户第二轮问题" in user_contents

    # 关键断言 2：所有 transcript 项都是 pydantic 实例，没退化成 dict/None
    for i, part in enumerate(transcript):
        assert not isinstance(part, dict), (
            f"transcript[{i}] 反序列化退化成 dict（白名单缺类型）：{part}"
        )
        assert part is not None, f"transcript[{i}] 反序列化丢成 None"

    # 关键断言 3：AssistantText 也得 round-trip 成功（call_llm 写回的）
    assistant_texts = [p for p in transcript if isinstance(p, AssistantText)]
    assert len(assistant_texts) >= 1, (
        f"AssistantText 没在 snapshot 里——可能 round-trip 退化成 dict。"
        f"transcript types: {[type(p).__name__ for p in transcript]}"
    )


def test_cancelled_part_round_trips_through_serde():
    """Cancelled 必须能跨 checkpoint round-trip,不能默默丢成 None / dict。"""
    from agent_lg.runtime.checkpoint import make_repl_serde
    from agent_lg.transcript import Cancelled

    serde = make_repl_serde()
    original = Cancelled(reason="user_interrupt")

    type_tag, blob = serde.dumps_typed(original)
    restored = serde.loads_typed((type_tag, blob))

    assert isinstance(restored, Cancelled), (
        f"Cancelled 反序列化失败 -> {type(restored).__name__}"
    )
    assert restored.reason == "user_interrupt"
    assert restored.id == original.id
