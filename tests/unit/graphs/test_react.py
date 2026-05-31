"""ReAct 图行为测试。

零联网：用 FakeMessagesListChatModel 控制 LLM 第 N 轮吐什么。
零文件 IO：用 @tool 装饰的内存 fake_tool，不依赖 read_file。
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agent_lg.graphs import build_react_graph
from agent_lg.graphs.react import _make_call_llm
from agent_lg.graphs.reflection.policy import REFLECTION_HARD_LIMIT
from agent_lg.graphs.reflection.schema import ReflectionVerdict
from tests.unit.graphs._fakes import FakeChatModelWithTools, FakeWithStructured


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
    # 用 FakeWithStructured 备 2 条 continue verdict + 足够的 chat 响应。
    fake = FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "kaboom"}),
            AIMessage(content="recovered after error"),
            AIMessage(content="still recovered"),
            AIMessage(content="final"),
        ],
        structured_responses=[
            ReflectionVerdict(
                judgment="on_track",
                reasoning="错误已知，继续",
                suggested_action="continue",
            ),
            ReflectionVerdict(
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
    msgs = result["messages"]
    assert len(msgs) == 4
    assert isinstance(msgs[1], AIMessage) and msgs[1].tool_calls
    assert isinstance(msgs[2], ToolMessage)
    assert isinstance(msgs[3], AIMessage) and not msgs[3].tool_calls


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
    """末尾是 final AIMessage 且历史里有连续失败 → router_after_agent 走 reflect。

    inject_hint 已在 schema 移除，reflect 给 continue 后 router_after_reflect
    无条件 → END，让 final 流出去；不会回 call_llm 让 LLM 重写答案。

    序列：boom1 → tool(error) → boom2 → tool(error) → AI(放弃，无 tool_calls)
    → route_after_agent 看末尾 final + policy._consecutive_tool_failures 命中
    → reflect → continue → END。
    """
    fake = FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "1"}, call_id="c1"),
            _ai_with_tool_call("boom", {"x": "2"}, call_id="c2"),
            AIMessage(content="放弃，给文字答案"),
        ],
        structured_responses=[
            ReflectionVerdict(
                judgment="on_track",
                reasoning="reviewer 也认可这个 final",
                suggested_action="continue",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="run boom")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    # reflect 触发恰好一次然后无条件 END
    assert result["reflection_count"] == 1
    assert len(result["reflection_events"]) == 1
    assert result["reflection_events"][0]["suggested_action"] == "continue"
    assert result["reflection_events"][0]["triggered_by"] == "consecutive_tool_failures"
    # final answer 保留为最后一条（reflect continue 不动 messages）
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert last.content == "放弃，给文字答案"


async def test_full_loop_force_finish_terminates() -> None:
    """force_finish 路径：reflect 给 force_finish → 写带 source=reflection-finish 标记
    的无 tool_calls AIMessage → router_after_reflect 走 END。
    """
    fake = FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "a"}, call_id="c1"),
            _ai_with_tool_call("boom", {"x": "b"}, call_id="c2"),
            AIMessage(content="agent 自给的不太靠谱的 final"),
        ],
        structured_responses=[
            ReflectionVerdict(
                judgment="should_finish",
                reasoning="工具一直不可用，给最终答案",
                suggested_action="force_finish",
                hint_message="放弃使用工具，直接回答原问题",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="x")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    # 一次 reflect 即终止
    assert result["reflection_count"] == 1
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert last.content == "放弃使用工具，直接回答原问题"
    assert last.additional_kwargs.get("source") == "reflection-finish"


async def test_force_finish_without_hint_still_terminates() -> None:
    """边界：reflect 给 force_finish 但 hint_message=None → node 写占位 AIMessage
    （仍带 source=reflection-finish），router_after_reflect 走 END。
    """
    fake = FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "a"}, call_id="c1"),
            _ai_with_tool_call("boom", {"x": "b"}, call_id="c2"),
            AIMessage(content="agent final"),
        ],
        structured_responses=[
            ReflectionVerdict(
                judgment="should_finish",
                reasoning="放弃",
                suggested_action="force_finish",
                hint_message=None,
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])
    result = await app.ainvoke({
        "messages": [HumanMessage(content="x")],
        "reflection_count": 0,
        "reflection_events": [],
    })
    assert result["reflection_count"] == 1
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.additional_kwargs.get("source") == "reflection-finish"


# ---------------------------------------------------------------------------
# call_llm 入口断言（Task 4）
# ---------------------------------------------------------------------------
# 防御断言：路由层正常工作时 call_llm 永远看不到末尾是无 tool_calls 的
# AIMessage（final answer）。一旦未来谁加了新规则把这条边引回来，断言
# 立刻 RuntimeError 暴露 bug，不让 ensure_user_terminal 静默追加伪
# HumanMessage 让 LLM 演下去（即"自作主张第 N 轮"症状）。


async def test_call_llm_raises_on_final_aimessage_input() -> None:
    """末尾是无 tool_calls 的 AIMessage（final answer）→ 立刻 RuntimeError。"""
    fake = FakeChatModelWithTools(responses=[AIMessage(content="ignored")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [
            HumanMessage(content="x"),
            AIMessage(content="final answer", tool_calls=[]),
        ],
        "reflection_count": 0,
        "reflection_events": [],
    }
    with pytest.raises(RuntimeError, match="final AIMessage"):
        await call_llm(state)


async def test_call_llm_accepts_human_message_terminal() -> None:
    """末尾是 HumanMessage（首轮入口形态）→ 不 raise。"""
    fake = FakeChatModelWithTools(responses=[AIMessage(content="reply")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [HumanMessage(content="x")],
        "reflection_count": 0,
        "reflection_events": [],
    }
    update = await call_llm(state)
    assert "messages" in update


async def test_call_llm_accepts_tool_message_terminal() -> None:
    """末尾是 ToolMessage（mid-loop 工具回参后）→ 不 raise。"""
    fake = FakeChatModelWithTools(responses=[AIMessage(content="reply")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [
            HumanMessage(content="x"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "t", "args": {}, "id": "1", "type": "tool_call"}
                ],
            ),
            ToolMessage(content="ok", tool_call_id="1", name="t"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
    }
    update = await call_llm(state)
    assert "messages" in update


async def test_call_llm_accepts_aimessage_with_tool_calls_terminal() -> None:
    """末尾是带 tool_calls 的 AIMessage（理论上路由会去 tools，不到 call_llm；
    断言保险：此处也算"非 final"，不 raise）。"""
    fake = FakeChatModelWithTools(responses=[AIMessage(content="reply")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [
            HumanMessage(content="x"),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "t", "args": {}, "id": "1", "type": "tool_call"}
                ],
            ),
        ],
        "reflection_count": 0,
        "reflection_events": [],
    }
    update = await call_llm(state)
    assert "messages" in update
