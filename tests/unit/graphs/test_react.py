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
from langchain_core.runnables import Runnable as _Runnable
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.graphs.reflection.node import make_reflect_node as _make_reflect_node  # noqa: F401  保留以便后续 fixture 用
from agent_lg.graphs.reflection.schema import ReflectionVerdict as _ReflectionVerdict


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


class _FakeWithStructured(FakeChatModelWithTools):
    """ReAct 集成测试用：覆写 with_structured_output 让 reflect 节点也能跑。"""

    def __init__(self, *args: Any, structured_responses: list | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        object.__setattr__(self, "_structured_responses", list(structured_responses or []))

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _Runnable:  # noqa: ARG002
        responses = self._structured_responses

        class _Stub(_Runnable):
            async def ainvoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                return responses.pop(0)

            def invoke(self, input: Any, config: Any = None, **kw: Any) -> Any:  # noqa: ARG002
                return responses.pop(0)

        return _Stub()


async def test_react_no_tool_call_finishes_immediately() -> None:
    fake = FakeChatModelWithTools(
        responses=[AIMessage(content="direct answer, no tool needed")]
    )
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content="hi")],
            "reflection_count": 0,
            "reflection_events": [],
        }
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
        {
            "messages": [HumanMessage(content="please call echo")],
            "reflection_count": 0,
            "reflection_events": [],
        }
    )

    msgs = result["messages"]
    # Human -> AI(tool_call) -> Tool -> AI(final)
    assert len(msgs) == 4
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage) and msgs[1].tool_calls
    assert isinstance(msgs[2], ToolMessage) and msgs[2].content == "echo:ping"
    assert isinstance(msgs[3], AIMessage) and msgs[3].content == "final after tool"


async def test_react_tool_error_returned_as_tool_message() -> None:
    # 这条测试在 Phase 2A 之后变多事件：boom 抛错 → AI 无 tool_calls 收尾 →
    # 触发 finishing_after_recent_failures 进 reflect → continue 不动 messages →
    # call_llm 再来一轮 → 又触发 reflect 直到 HARD_LIMIT=2 后 router 走 END。
    # 用 _FakeWithStructured 备 2 条 continue verdict + 足够的 chat 响应。
    fake = _FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "kaboom"}),
            AIMessage(content="recovered after error"),
            AIMessage(content="still recovered"),
            AIMessage(content="final"),
        ],
        structured_responses=[
            _ReflectionVerdict(
                judgment="on_track",
                reasoning="错误已知，继续",
                suggested_action="continue",
            ),
            _ReflectionVerdict(
                judgment="on_track",
                reasoning="再判一次",
                suggested_action="continue",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content="trigger boom")],
            "reflection_count": 0,
            "reflection_events": [],
        }
    )

    msgs = result["messages"]
    # 错误也走 ToolMessage 不中断图
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "boom on kaboom" in str(tool_msgs[0].content)
    # 第二轮 LLM 看到错误后给的"recovered after error"应在历史里
    contents = [m.content for m in msgs if isinstance(m, AIMessage)]
    assert "recovered after error" in contents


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
    r1 = await app.ainvoke(
        {
            "messages": [HumanMessage(content="hi 1")],
            "reflection_count": 0,
            "reflection_events": [],
        },
        config=cfg,
    )
    assert any(isinstance(m, HumanMessage) and m.content == "hi 1" for m in r1["messages"])

    # 第二轮：只传新 HumanMessage，老 messages 应被 checkpointer 自动恢复
    r2 = await app.ainvoke(
        {
            "messages": [HumanMessage(content="hi 2")],
            "reflection_count": 0,
            "reflection_events": [],
        },
        config=cfg,
    )
    contents = [m.content for m in r2["messages"]]
    assert "hi 1" in contents
    assert "hi 2" in contents
    assert "first reply" in contents
    assert "second reply, sees prior turn" in contents


async def test_build_react_graph_uses_default_system_prompt() -> None:
    from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT

    fake = _CapturingFake(responses=[AIMessage(content="ok")])
    app = build_react_graph(llm=fake, tools=[echo])

    await app.ainvoke({
        "messages": [HumanMessage(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
    })

    assert len(fake.captured_messages) == 1
    first_call_msgs = fake.captured_messages[0]
    assert isinstance(first_call_msgs[0], SystemMessage)
    assert first_call_msgs[0].content == DEFAULT_REACT_SYSTEM_PROMPT


async def test_build_react_graph_accepts_custom_system_prompt() -> None:
    fake = _CapturingFake(responses=[AIMessage(content="ok")])
    app = build_react_graph(
        llm=fake, tools=[echo], system_prompt="你只会回 ok"
    )

    await app.ainvoke({
        "messages": [HumanMessage(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
    })

    first_call_msgs = fake.captured_messages[0]
    assert isinstance(first_call_msgs[0], SystemMessage)
    assert first_call_msgs[0].content == "你只会回 ok"


async def test_build_react_graph_empty_string_falls_back_to_default() -> None:
    """脚枪保护：拼字符串拼出空串不应静默禁掉 prompt。"""
    from agent_lg.prompts import DEFAULT_REACT_SYSTEM_PROMPT

    fake = _CapturingFake(responses=[AIMessage(content="ok")])
    app = build_react_graph(llm=fake, tools=[echo], system_prompt="")

    await app.ainvoke({
        "messages": [HumanMessage(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
    })

    first_call_msgs = fake.captured_messages[0]
    assert isinstance(first_call_msgs[0], SystemMessage)
    assert first_call_msgs[0].content == DEFAULT_REACT_SYSTEM_PROMPT


async def test_system_message_not_persisted_in_state() -> None:
    """SystemMessage 是图的固有属性，不该出现在 final state 的 messages 里。"""
    fake = _CapturingFake(responses=[AIMessage(content="answer")])
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke({
        "messages": [HumanMessage(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
    })

    msgs = result["messages"]
    assert all(not isinstance(m, SystemMessage) for m in msgs)
    # 仍然只有 Human + AI 两条
    assert len(msgs) == 2
    assert isinstance(msgs[0], HumanMessage)
    assert isinstance(msgs[1], AIMessage)


async def test_route_after_agent_with_tool_calls_routes_to_tools() -> None:
    """LLM 输出 tool_calls → 路由到 tools 节点（ReAct 主路径，不变）。"""
    fake = FakeChatModelWithTools(
        responses=[
            _ai_with_tool_call("echo", {"text": "hi"}),
            AIMessage(content="done"),
        ]
    )
    app = build_react_graph(llm=fake, tools=[echo])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="say hi")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    # 路径：Human → AI(tool_call) → Tool → AI(done) ⇒ 4 条
    assert len(result["messages"]) == 4


async def test_route_after_agent_no_tool_calls_clean_state_routes_to_end() -> None:
    """无 tool_calls + reflection_count=0 + 无失败 → 直接 END。"""
    fake = FakeChatModelWithTools(
        responses=[AIMessage(content="直接答")]
    )
    app = build_react_graph(llm=fake, tools=[echo])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="hi")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    # 路径：Human → AI(answer) ⇒ 2 条；reflection_count 不变
    assert len(result["messages"]) == 2
    assert result["reflection_count"] == 0
    assert result["reflection_events"] == []


async def test_route_after_agent_no_tool_calls_with_failures_routes_to_reflect() -> None:
    """末尾连续失败 + LLM 无 tool_calls → 走 reflect 节点。"""
    fake = _FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "1"}, call_id="c1"),
            _ai_with_tool_call("boom", {"x": "2"}, call_id="c2"),
            # reflect 之后 call_llm 看到 hint，给最终答
            AIMessage(content="放弃，给文字答案"),
            # 第二次 reflect 后又来一轮（recent 仍有 error → 还会触发；
            # HARD_LIMIT=2 之后 router 才走 END）
            AIMessage(content="再确认一次答案"),
        ],
        structured_responses=[
            _ReflectionVerdict(
                judgment="stuck",
                reasoning="boom 反复抛错",
                suggested_action="inject_hint",
                hint_message="不要再调 boom 了，给文字答案",
            ),
            _ReflectionVerdict(
                judgment="on_track",
                reasoning="已经决定了",
                suggested_action="continue",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="run boom twice")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    assert result["reflection_count"] >= 1
    assert len(result["reflection_events"]) >= 1
    assert result["reflection_events"][0]["suggested_action"] == "inject_hint"
    # 最后应该有 SystemMessage(source=reflection) 出现在 messages 里
    sources = [
        m.additional_kwargs.get("source")
        for m in result["messages"]
        if hasattr(m, "additional_kwargs")
    ]
    assert "reflection" in sources


async def test_full_loop_with_reflection_inject_hint() -> None:
    """完整 inject_hint 路径：失败工具 → reflect → SystemMessage 注入 → call_llm → END。"""
    fake = _FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "a"}, call_id="c1"),
            _ai_with_tool_call("boom", {"x": "b"}, call_id="c2"),
            AIMessage(content="基于错误信息我已经知道答案了"),
            # 第二次 reflect 后再 call_llm 一次（recent 仍含 error → 又触发；
            # HARD_LIMIT=2 之后才 END）
            AIMessage(content="重申答案"),
        ],
        structured_responses=[
            _ReflectionVerdict(
                judgment="stuck",
                reasoning="工具不可用",
                suggested_action="inject_hint",
                hint_message="boom 工具不可用，改用纯文字回答",
            ),
            _ReflectionVerdict(
                judgment="on_track",
                reasoning="已经在收尾了",
                suggested_action="continue",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="x")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    # 验证：reflection_count >= 1（至少触发一次 inject_hint），最后一条无 tool_calls
    assert result["reflection_count"] >= 1
    assert len(result["reflection_events"]) >= 1
    assert isinstance(result["messages"][-1], AIMessage)
    assert not result["messages"][-1].tool_calls


async def test_full_loop_force_finish_terminates() -> None:
    """force_finish 路径：reflect 给 force_finish → 写无 tool_calls AIMessage。

    force_finish 之后 router 看到末尾 AI 无 tool_calls，但 finishing_after_recent_failures
    仍可能命中（recent[-5:] 含历史 boom error），会再触发一次 reflect 直到
    reflection_count >= REFLECTION_HARD_LIMIT=2。所以备 2 条 verdict。
    """
    fake = _FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "a"}, call_id="c1"),
            _ai_with_tool_call("boom", {"x": "b"}, call_id="c2"),
        ],
        structured_responses=[
            _ReflectionVerdict(
                judgment="should_finish",
                reasoning="工具一直不可用，给最终答案",
                suggested_action="force_finish",
                hint_message="放弃使用工具，直接回答原问题",
            ),
            _ReflectionVerdict(
                judgment="should_finish",
                reasoning="还是放弃",
                suggested_action="force_finish",
                hint_message="同上",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="x")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    from agent_lg.graphs.reflection.policy import REFLECTION_HARD_LIMIT
    assert result["reflection_count"] >= 1
    # 不应抛 GraphRecursionError；reflection_count 终止在 HARD_LIMIT
    assert result["reflection_count"] <= REFLECTION_HARD_LIMIT
    # 最后一条不是 tool_calls AIMessage
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
