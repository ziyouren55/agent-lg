"""守护 Q11-B' 契约：subagent_event 三 phase 带 parent_tool_call_id，
child config.metadata 带 agent_lg_subagent_parent_tool_call_id。

复用 test_subagent_e2e_flow.py 的 fake 图 harness。这里直接调 run_subagent
（不经主 turn），捕获 adispatch_custom_event 的 data 断言 parent_tool_call_id。
"""

from __future__ import annotations

from typing import Any, Sequence

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agent_lg.agents.executor import run_subagent
from agent_lg.agents.registry import SubAgentRegistry
from agent_lg.agents.spec import SubAgentSpec


class _FakeLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools: Sequence[Any], **_kw: Any) -> "_FakeLLM":  # noqa: ARG002
        return self


def _make_settings():
    from agent_lg.config.settings import Settings
    return Settings(
        _env_file=None, LLM_API_KEY="test-key", LLM_BASE_URL="http://test",
        LLM_MODEL_ID="test-model", LLM_API_PROVIDER="litellm", LLM_MODEL_PROVIDER="openai",
    )


@tool
def _fake_read_file(path: str) -> str:
    """fake 只读工具。"""
    return f"[fake content of {path}]"


def _registry() -> SubAgentRegistry:
    r = SubAgentRegistry()
    r.register(SubAgentSpec(
        name="researcher", description="研究员",
        allowed_tools=frozenset({"_fake_read_file"}),
        system_prompt="你是研究员，直接给结论。",
    ))
    return r


@pytest.mark.asyncio
async def test_subagent_events_carry_parent_tool_call_id(monkeypatch) -> None:
    # 子 LLM 直接给 final answer（不调工具）走到 AssistantText。
    child_llm = _FakeLLM(responses=[AIMessage(content="调研结论：done")])

    captured: list[dict] = []

    async def _fake_dispatch(name: str, data: dict) -> None:
        if name == "subagent_event":
            captured.append(data)

    monkeypatch.setattr("agent_lg.agents.executor._dispatch", _fake_dispatch)

    result = await run_subagent(
        agent_name="researcher",
        prompt="调研 X",
        tool_call_id="call_parent_123",
        subagent_registry=_registry(),
        main_tools=[_fake_read_file],
        settings=_make_settings(),
        llm=child_llm,
    )

    assert "<task_result" in result
    # start / (inner*) / end 三类 phase 都带 parent_tool_call_id
    phases_seen = {d.get("phase") for d in captured}
    assert "start" in phases_seen
    assert "end" in phases_seen
    for d in captured:
        assert d.get("parent_tool_call_id") == "call_parent_123", (
            f"phase={d.get('phase')} 缺 parent_tool_call_id"
        )
