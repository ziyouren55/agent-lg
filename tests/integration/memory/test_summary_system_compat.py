"""集成测：含 is_summary AssistantText 的 Transcript 经 call_structured 路径无 SystemMessage。

根因：对话压缩产生 is_summary 的 AssistantText → transcript.to_messages() 转成
中间 SystemMessage → call_structured prepend judge_prompt 成第二个 system →
Anthropic 400 "multiple non-consecutive system messages"。

修复：ensure_protocol_legal 步骤 0 (_normalize_system_to_human) 把中间
SystemMessage 归一成 HumanMessage。

本测验证修复在**真实调用链**上生效：
- Transcript.from_parts(...).to_messages() 真实产出中间 SystemMessage（不 mock）
- DefaultLLMClient.call_structured 内部真实调用 prepare_messages / ensure_protocol_legal
  （被测契约，不 mock）
- 外部协作者 LLM 用 FakeWithStructured 替换（fake 仅在 LLM 边界）
- 断言：到达 LLM 前的 prepared messages 里不含中间 SystemMessage

红线①遵从：被测层（compat/ensure_protocol_legal/prepare_messages）用真实实现；
只有 LLM 这个外部协作者用 fake。
"""
from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import Runnable

from agent_lg.llm.client import DefaultLLMClient
from agent_lg.memory.models import ExtractResult
from agent_lg.transcript import UserText
from agent_lg.transcript.parts import AssistantText
from agent_lg.transcript.transcript import Transcript


# ---------------------------------------------------------------------------
# Fake LLM — only replaces the external LLM collaborator (not the tested layers)
# ---------------------------------------------------------------------------


class _FakeStructuredLLM:
    """最小 fake 替换 LLM 调用边界，捕获 call_structured 实际发出的 messages。

    不替换 prepare_messages / ensure_protocol_legal（被测契约保持真实）。
    """

    def __init__(self) -> None:
        self.captured_input: list[BaseMessage] | None = None

    def bind(self, **_kw: Any) -> "_FakeStructuredLLM":
        return self

    def with_structured_output(self, schema: Any, **_kw: Any) -> Runnable:
        owner = self

        class _Stub(Runnable):
            async def ainvoke(self, messages: Any, config: Any = None, **kw: Any) -> Any:
                owner.captured_input = list(messages)
                return {
                    "raw": AIMessage(content="ok"),
                    "parsed": ExtractResult(),
                    "parsing_error": None,
                }

            def invoke(self, messages: Any, config: Any = None, **kw: Any) -> Any:
                owner.captured_input = list(messages)
                return {
                    "raw": AIMessage(content="ok"),
                    "parsed": ExtractResult(),
                    "parsing_error": None,
                }

        return _Stub()


class _FakeChatModelForDefaultLLMClient:
    """DefaultLLMClient 要求 BaseChatModel 接口的最小 fake。

    只实现 with_structured_output，捕获 prepared messages。
    """

    def __init__(self) -> None:
        self._structured = _FakeStructuredLLM()

    @property
    def captured_input(self) -> list[BaseMessage] | None:
        return self._structured.captured_input

    def bind_tools(self, *_a: Any, **_kw: Any) -> "_FakeChatModelForDefaultLLMClient":
        return self

    def with_structured_output(self, schema: Any, **kw: Any) -> Runnable:
        return self._structured.with_structured_output(schema, **kw)


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_summary_transcript_no_system_in_call_structured_path() -> None:
    """含 is_summary 的 Transcript → call_structured 路径无中间 SystemMessage。

    场景还原：
    1. Transcript 含一条 is_summary=True 的 AssistantText（对话压缩产物）。
    2. to_messages() 真实产出中间 SystemMessage（含 _SUMMARY_WRAPPER 文案）。
    3. 走 DefaultLLMClient.call_structured（真实，不 mock prepare_messages）。
    4. fake LLM 捕获最终 messages。
    5. 断言：到达 LLM 的 messages 里无任何 SystemMessage 处于非首位
       （即无中间 system）。修复前此断言失败并触发 Anthropic 400。
    """
    # Step 1: 构造含 is_summary 的 Transcript（模拟压缩后产物）
    summary_part = AssistantText(
        content="用户之前讨论了代码格式化偏好，喜欢用 ruff。",
        metadata={"is_summary": True},
    )
    user_part = UserText(content="帮我格式化这段代码")
    assistant_part = AssistantText(content="好的，我来帮你格式化。")
    transcript = Transcript.from_parts([summary_part, user_part, assistant_part])

    # Step 2: 真实 to_messages() — 产出中间 SystemMessage
    raw_messages = transcript.to_messages()

    # 验证测试前提：to_messages 确实产出了 SystemMessage（否则此测失去意义）
    system_positions = [i for i, m in enumerate(raw_messages) if isinstance(m, SystemMessage)]
    assert system_positions, (
        "测试前提：to_messages() 应产出至少一条 SystemMessage（is_summary 的 AssistantText），"
        f"但实际产出: {[type(m).__name__ for m in raw_messages]}"
    )

    # Step 3: 用 fake LLM 走真实 DefaultLLMClient.call_structured
    fake_chat = _FakeChatModelForDefaultLLMClient()
    client = DefaultLLMClient(fake_chat, provider="anthropic")  # type: ignore[arg-type]

    await client.call_structured(
        schema=ExtractResult,
        system="你是 memory extract judge",
        messages=raw_messages,
    )

    # Step 4: 检查 fake LLM 捕获到的 messages
    captured = fake_chat.captured_input
    assert captured is not None, "fake LLM 应捕获到 messages"

    # Step 5: 断言无中间 SystemMessage（第一条允许是 system，其余不允许）
    #   - client.call_structured prepend SystemMessage(system) → 第 0 条是 system，这合法
    #   - 其余位置不得有 SystemMessage
    mid_systems = [
        (i, m) for i, m in enumerate(captured)
        if isinstance(m, SystemMessage) and i > 0
    ]
    assert not mid_systems, (
        f"prepare_messages 归一后 messages[1:] 不应含 SystemMessage，"
        f"但在以下位置发现: {[(i, m.content[:50]) for i, m in mid_systems]}\n"
        f"全部 messages 类型: {[type(m).__name__ for m in captured]}"
    )
