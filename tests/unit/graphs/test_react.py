"""ReAct 图行为测试。

零联网：用 FakeMessagesListChatModel 控制 LLM 第 N 轮吐什么。
零文件 IO：用 @tool 装饰的内存 fake_tool，不依赖 read_file。
"""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph


class FakeChatModelWithTools(FakeMessagesListChatModel):
    """FakeMessagesListChatModel 默认不实现 bind_tools。

    ReAct 工厂内部要 chat.bind_tools(tools)，所以测试 fake 必须覆写
    bind_tools 为 no-op：fake 本来就脚本化回放消息，绑不绑工具不影响输出。
    """

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FakeChatModelWithTools":
        return self


class _CapturingFake(FakeChatModelWithTools):
    """记录每次 _agenerate 收到的 messages，便于断言 system prompt 装配。

    pydantic v2 模型默认不允许动态属性赋值，用 object.__setattr__ 绕过。
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "captured_messages", [])

    async def _agenerate(self, messages, *args, **kwargs):  # type: ignore[override]
        self.captured_messages.append(list(messages))
        return await super()._agenerate(messages, *args, **kwargs)


@tool
def echo(text: str) -> str:
    """回显 text。测试用 fake 工具。"""
    return f"echo:{text}"


@tool
def boom(x: str) -> str:
    """永远抛 RuntimeError 的 fake 工具。"""
    raise RuntimeError(f"boom on {x}")


def _ai_with_tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    """造一个带 tool_calls 的 AIMessage（OpenAI 协议字段齐全）。"""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": call_id, "type": "tool_call"}
        ],
    )


async def test_react_no_tool_call_finishes_immediately() -> None:
    fake = FakeChatModelWithTools(
        responses=[AIMessage(content="direct answer, no tool needed")]
    )
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke(
        {"messages": [HumanMessage(content="hi")]}
    )

    msgs = result["messages"]
    assert len(msgs) == 2
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage)
    assert msgs[1].content == "direct answer, no tool needed"


async def test_react_tool_call_then_finish() -> None:
    fake = FakeChatModelWithTools(
        responses=[
            _ai_with_tool_call("echo", {"text": "ping"}),
            AIMessage(content="final after tool"),
        ]
    )
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke(
        {"messages": [HumanMessage(content="please call echo")]}
    )

    msgs = result["messages"]
    # Human -> AI(tool_call) -> Tool -> AI(final)
    assert len(msgs) == 4
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage) and msgs[1].tool_calls
    assert isinstance(msgs[2], ToolMessage) and msgs[2].content == "echo:ping"
    assert isinstance(msgs[3], AIMessage) and msgs[3].content == "final after tool"


async def test_react_tool_error_returned_as_tool_message() -> None:
    fake = FakeChatModelWithTools(
        responses=[
            _ai_with_tool_call("boom", {"x": "kaboom"}),
            AIMessage(content="recovered after error"),
        ]
    )
    app = build_react_graph(llm=fake, tools=[boom])

    result = await app.ainvoke(
        {"messages": [HumanMessage(content="trigger boom")]}
    )

    msgs = result["messages"]
    # 错误也走 ToolMessage 不中断图
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "boom on kaboom" in str(tool_msgs[0].content)
    # 第二轮 LLM 看到错误后给的最终回复
    final = msgs[-1]
    assert isinstance(final, AIMessage)
    assert final.content == "recovered after error"


async def test_react_graph_compiles_with_checkpointer() -> None:
    """checkpointer 注入后，跨 ainvoke 共享同一 thread_id 的 messages。"""
    fake = FakeChatModelWithTools(
        responses=[
            AIMessage(content="first reply"),
            AIMessage(content="second reply, sees prior turn"),
        ]
    )
    app = build_react_graph(llm=fake, tools=[echo], checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}}

    # 第一轮
    r1 = await app.ainvoke({"messages": [HumanMessage(content="hi 1")]}, config=cfg)
    assert any(isinstance(m, HumanMessage) and m.content == "hi 1" for m in r1["messages"])

    # 第二轮：只传新 HumanMessage，老 messages 应被 checkpointer 自动恢复
    r2 = await app.ainvoke({"messages": [HumanMessage(content="hi 2")]}, config=cfg)
    contents = [m.content for m in r2["messages"]]
    assert "hi 1" in contents
    assert "hi 2" in contents
    assert "first reply" in contents
    assert "second reply, sees prior turn" in contents


async def test_build_react_graph_uses_default_system_prompt() -> None:
    from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT

    fake = _CapturingFake(responses=[AIMessage(content="ok")])
    app = build_react_graph(llm=fake, tools=[echo])

    await app.ainvoke({"messages": [HumanMessage(content="hi")]})

    assert len(fake.captured_messages) == 1
    first_call_msgs = fake.captured_messages[0]
    assert isinstance(first_call_msgs[0], SystemMessage)
    assert first_call_msgs[0].content == DEFAULT_REACT_SYSTEM_PROMPT


async def test_build_react_graph_accepts_custom_system_prompt() -> None:
    fake = _CapturingFake(responses=[AIMessage(content="ok")])
    app = build_react_graph(
        llm=fake, tools=[echo], system_prompt="你只会回 ok"
    )

    await app.ainvoke({"messages": [HumanMessage(content="hi")]})

    first_call_msgs = fake.captured_messages[0]
    assert isinstance(first_call_msgs[0], SystemMessage)
    assert first_call_msgs[0].content == "你只会回 ok"


async def test_build_react_graph_empty_string_falls_back_to_default() -> None:
    """脚枪保护：拼字符串拼出空串不应静默禁掉 prompt。"""
    from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT

    fake = _CapturingFake(responses=[AIMessage(content="ok")])
    app = build_react_graph(llm=fake, tools=[echo], system_prompt="")

    await app.ainvoke({"messages": [HumanMessage(content="hi")]})

    first_call_msgs = fake.captured_messages[0]
    assert isinstance(first_call_msgs[0], SystemMessage)
    assert first_call_msgs[0].content == DEFAULT_REACT_SYSTEM_PROMPT


async def test_system_message_not_persisted_in_state() -> None:
    """SystemMessage 是图的固有属性，不该出现在 final state 的 messages 里。"""
    fake = _CapturingFake(responses=[AIMessage(content="answer")])
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke({"messages": [HumanMessage(content="hi")]})

    msgs = result["messages"]
    assert all(not isinstance(m, SystemMessage) for m in msgs)
    # 仍然只有 Human + AI 两条
    assert len(msgs) == 2
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage)
