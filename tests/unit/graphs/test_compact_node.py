"""compact 节点：闭包注入 client + settings，调 runner 返回追加 Part 和事件。"""
from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from agent_lg.config.settings import Settings
from agent_lg.graphs.react import _make_compact_node
from agent_lg.llm.client import DefaultLLMClient
from agent_lg.llm.factory import resolve_client_protocol
from agent_lg.transcript import AssistantText, Compaction, UserText


def _make_settings(**kwargs) -> Settings:
    """构造 Settings，绕开磁盘 .env，提供必填的 api key + 默认走 anthropic 直连。"""
    base: dict[str, object] = {
        "LLM_API_KEY": "sk-test",
        "LLM_API_PROVIDER": "anthropic",
    }
    base.update(kwargs)
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        **base,
    )


def _long(n: int) -> list:
    return [UserText(content=f"q{i}-" + "x" * 50) for i in range(n)]


@pytest.mark.asyncio
async def test_compact_node_returns_append_parts_and_event() -> None:
    fake = FakeMessagesListChatModel(responses=[AIMessage(content="## 目标\n继续")])
    settings = _make_settings(
        compact_enabled=True,
        compact_buffer_tokens=20_000,
        compact_preserve_recent_chars=100,
        compact_summary_max_chars=4000,
    )
    client = DefaultLLMClient(fake, provider=resolve_client_protocol(settings))
    node = _make_compact_node(client=client, settings=settings)

    transcript = _long(20)
    state = {"transcript": transcript}
    out = await node(state)

    assert "transcript" in out
    new_parts = out["transcript"]
    assert len(new_parts) == 2
    assert isinstance(new_parts[0], AssistantText)
    assert new_parts[0].metadata.get("is_summary") is True
    assert isinstance(new_parts[1], Compaction)

    assert "compact_events" in out
    events = out["compact_events"]
    assert len(events) == 1
    assert events[0]["success"] is True
    assert events[0]["trigger"] == "auto"


@pytest.mark.asyncio
async def test_compact_node_failure_returns_event_only() -> None:
    """LLM 失败 → 不追加 Part，只追加 failure 事件。"""
    class BoomLLM:
        async def ainvoke(self, *args, **kwargs):
            raise RuntimeError("LLM down")

    settings = _make_settings(
        compact_buffer_tokens=20_000,
        compact_preserve_recent_chars=100,
    )
    client = DefaultLLMClient(BoomLLM(), provider=resolve_client_protocol(settings))  # type: ignore[arg-type]
    node = _make_compact_node(client=client, settings=settings)

    state = {"transcript": _long(20)}
    out = await node(state)
    assert out.get("transcript", []) == []
    assert len(out["compact_events"]) == 1
    assert out["compact_events"][0]["success"] is False
    assert "LLM down" in out["compact_events"][0]["error_message"]
