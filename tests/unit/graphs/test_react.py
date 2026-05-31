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
from langgraph.graph import END

from agent_lg.graphs import build_react_graph
from agent_lg.graphs.react import _make_call_llm
from agent_lg.graphs.reflection.schema import ReflectionVerdict
from agent_lg.transcript import ToolResult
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
    from agent_lg.transcript import UserText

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
            "transcript": [UserText(content="hi 1")],
            "reflection_count": 0,
            "reflection_events": [],
        },
        config=cfg,
    )
    assert any(isinstance(m, HumanMessage) and m.content == "hi 1" for m in r1["messages"])

    # 第二轮：传新 HumanMessage + 新 UserText（appended via transcript reducer），
    # 老 messages / transcript 应被 checkpointer 自动恢复
    r2 = await app.ainvoke(
        {
            "messages": [HumanMessage(content="hi 2")],
            "transcript": [UserText(content="hi 2")],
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
# call_llm 入口断言（Step 5：扫 transcript 末尾）
# ---------------------------------------------------------------------------
# 防御断言：路由层正常工作时 call_llm 永远看不到 transcript 末尾形如
# "AssistantText（无后续 ToolCall）"的形态（即 final answer）。一旦未来谁
# 加了新规则把这条边引回来，断言立刻 RuntimeError 暴露 bug，不让
# ensure_protocol_legal 静默追加伪 HumanMessage 让 LLM 演下去（即"自作主张
# 第 N 轮"症状）。


async def test_call_llm_raises_on_final_assistant_text_at_transcript_tail() -> None:
    """transcript 末尾是 AssistantText（final answer 形态）→ 立刻 RuntimeError。"""
    from agent_lg.transcript import AssistantText, UserText

    fake = FakeChatModelWithTools(responses=[AIMessage(content="ignored")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            AssistantText(content="final answer"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    with pytest.raises(RuntimeError, match="final AssistantText"):
        await call_llm(state)


async def test_call_llm_raises_when_step_finish_follows_assistant_text() -> None:
    """transcript 末尾是 AssistantText + StepFinish → 仍被识别为 final，raise。"""
    from agent_lg.transcript import AssistantText, StepFinish, UserText

    fake = FakeChatModelWithTools(responses=[AIMessage(content="ignored")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            AssistantText(content="final"),
            StepFinish(reason="normal"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    with pytest.raises(RuntimeError, match="final AssistantText"):
        await call_llm(state)


async def test_call_llm_accepts_user_text_terminal() -> None:
    """transcript 末尾是 UserText（首轮入口形态）→ 不 raise。"""
    from agent_lg.transcript import UserText

    fake = FakeChatModelWithTools(responses=[AIMessage(content="reply")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [],
        "transcript": [UserText(content="x")],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    update = await call_llm(state)
    assert "messages" in update


async def test_call_llm_accepts_tool_result_terminal() -> None:
    """transcript 末尾是 ToolResult（mid-loop 工具回参后）→ 不 raise。"""
    from agent_lg.transcript import ToolCall, ToolResult, UserText

    fake = FakeChatModelWithTools(responses=[AIMessage(content="reply")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            ToolCall(tool_call_id="1", tool_name="t", args={}),
            ToolResult(tool_call_id="1", tool_name="t", content="ok", status="ok"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    update = await call_llm(state)
    assert "messages" in update


async def test_call_llm_accepts_mixed_assistant_with_tool_calls_terminal() -> None:
    """transcript 末尾是 AssistantText + ToolCall（mixed reply，未结束）→ 不 raise。

    理论上路由会去 tools；这里测断言不会误伤还在执行中的 step。
    """
    from agent_lg.transcript import AssistantText, ToolCall, UserText

    fake = FakeChatModelWithTools(responses=[AIMessage(content="reply")])
    chat = fake.bind_tools([])
    call_llm = _make_call_llm(chat, "test prompt")
    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="t", args={}),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    update = await call_llm(state)
    assert "messages" in update


# ---------------------------------------------------------------------------
# tools 节点双写 ToolResult Parts (Step 4b)
# ---------------------------------------------------------------------------
# tools 节点包了一层 ToolNode：除原有 messages 输出外，还把每个 ToolMessage
# 镜像成 ToolResult Part 写入 transcript。messages 仍是真理来源；transcript
# 是与 call_llm 对称的镜像。Step 5+ 才会切 derive 让 LLM 直接读 transcript。


def _ai_with_two_tool_calls() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "echo", "args": {"text": "a"}, "id": "c1", "type": "tool_call"},
            {"name": "echo", "args": {"text": "b"}, "id": "c2", "type": "tool_call"},
        ],
    )


async def test_tools_node_writes_tool_result_part_for_single_call() -> None:
    """单工具调用：transcript 含一条 ToolResult，tool_call_id/name 对得上。"""
    fake = FakeChatModelWithTools(
        responses=[
            _ai_with_tool_call("echo", {"text": "ping"}, call_id="c1"),
            AIMessage(content="final"),
        ]
    )
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content="x")],
            "transcript": [],
            "reflection_count": 0,
            "reflection_events": [],
        }
    )

    transcript = result["transcript"]
    tool_results = [p for p in transcript if isinstance(p, ToolResult)]
    assert len(tool_results) == 1
    tr = tool_results[0]
    assert tr.tool_call_id == "c1"
    assert tr.tool_name == "echo"
    assert tr.status == "ok"
    assert tr.content == "echo:ping"


async def test_tools_node_writes_tool_result_parts_for_parallel_calls() -> None:
    """多工具并行：一个 AIMessage 带 2 个 tool_calls → transcript 含 2 条
    ToolResult，tool_call_id 一一对应。"""
    fake = FakeChatModelWithTools(
        responses=[
            _ai_with_two_tool_calls(),
            AIMessage(content="final after both"),
        ]
    )
    app = build_react_graph(llm=fake, tools=[echo])

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content="x")],
            "transcript": [],
            "reflection_count": 0,
            "reflection_events": [],
        }
    )

    transcript = result["transcript"]
    tool_results = [p for p in transcript if isinstance(p, ToolResult)]
    assert len(tool_results) == 2
    ids = {p.tool_call_id for p in tool_results}
    assert ids == {"c1", "c2"}
    # 都是成功调用
    assert all(p.status == "ok" for p in tool_results)
    assert all(p.tool_name == "echo" for p in tool_results)


async def test_tools_node_reads_tool_calls_from_transcript_not_messages() -> None:
    """Read-source pin-down (Step 7): tools 节点从 transcript 派工具，不读 messages。

    构造 state 让 messages 和 transcript 不一致：
      - state["messages"] 末尾的 AIMessage 带 tool_call args={text:"FROM_MSGS"}
      - state["transcript"] 末尾 ToolCall args={text:"FROM_TRANS"}（同 call_id）

    若节点改成从 transcript 派 messages 喂 ToolNode，执行的会是 FROM_TRANS，
    transcript 里新增的 ToolResult.content 就是 "echo:FROM_TRANS"；若仍然
    读 state["messages"]，结果会是 "echo:FROM_MSGS"。

    通过 mock ToolNode 的 ainvoke 而不是真跑——这样既不依赖 ToolNode 的
    LangGraph runtime config，又能直接检查节点喂给 ToolNode 的输入。
    """
    from agent_lg.graphs.react import _make_tools_node
    from agent_lg.transcript import AssistantText, ToolCall, UserText

    captured: dict = {}

    class _FakeToolNode:
        async def ainvoke(self, input_dict, config=None):  # noqa: ARG002
            captured["input"] = input_dict
            # 模拟 ToolNode：找 messages 末尾的 AIMessage 的 tool_calls 跑工具
            msgs = input_dict["messages"]
            ai = next(m for m in reversed(msgs) if isinstance(m, AIMessage))
            tc = ai.tool_calls[0]
            tm = ToolMessage(
                content=f"echo:{tc['args']['text']}",
                tool_call_id=tc["id"],
                name=tc["name"],
                status="success",
            )
            return {"messages": [tm]}

    wrapped = _make_tools_node(_FakeToolNode())

    state = {
        "messages": [
            HumanMessage(content="x"),
            _ai_with_tool_call("echo", {"text": "FROM_MSGS"}, call_id="c1"),
        ],
        "transcript": [
            UserText(content="x"),
            AssistantText(content=""),
            ToolCall(tool_call_id="c1", tool_name="echo", args={"text": "FROM_TRANS"}),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }

    update = await wrapped(state)

    # 关键断言：节点喂给 ToolNode 的 messages 末尾 AIMessage 的 args 来自 transcript
    fed_msgs = captured["input"]["messages"]
    fed_ai = next(m for m in reversed(fed_msgs) if isinstance(m, AIMessage))
    assert fed_ai.tool_calls[0]["args"] == {"text": "FROM_TRANS"}, (
        "tools node should derive messages from transcript, not read state['messages']"
    )

    # 双写仍然把 ToolResult 写进 transcript
    tool_results = [p for p in update["transcript"] if isinstance(p, ToolResult)]
    assert len(tool_results) == 1
    assert tool_results[0].tool_call_id == "c1"
    assert tool_results[0].content == "echo:FROM_TRANS"


async def test_tools_node_writes_error_status_for_tool_exception() -> None:
    """工具抛异常：handle_tool_errors=True 把异常包成 ToolMessage(status="error")，
    tools 节点应映射到 ToolResult(status="error")。"""
    # boom 一直失败 → AI 给 final → 末尾 final + 历史失败触发 reflect → continue → END。
    fake = FakeWithStructured(
        responses=[
            _ai_with_tool_call("boom", {"x": "kaboom"}, call_id="cb"),
            AIMessage(content="放弃"),
        ],
        structured_responses=[
            ReflectionVerdict(
                judgment="on_track",
                reasoning="错误已知",
                suggested_action="continue",
            ),
        ],
    )
    app = build_react_graph(llm=fake, tools=[boom])

    result = await app.ainvoke(
        {
            "messages": [HumanMessage(content="x")],
            "transcript": [],
            "reflection_count": 0,
            "reflection_events": [],
        }
    )

    transcript = result["transcript"]
    tool_results = [p for p in transcript if isinstance(p, ToolResult)]
    assert len(tool_results) == 1
    tr = tool_results[0]
    assert tr.tool_call_id == "cb"
    assert tr.tool_name == "boom"
    assert tr.status == "error"
    assert "boom on kaboom" in tr.content


# ---------------------------------------------------------------------------
# route_after_agent 直接派给 transcript（Step 8.1）
# ---------------------------------------------------------------------------
# 8.1 起 router 不再读 state["messages"]——直接对 transcript 末尾派路由。
# 这里用最小 state dict 喂 route_after_agent 函数本体，钉死三条路径。


def test_route_after_agent_routes_to_tools_when_transcript_tail_is_tool_call() -> None:
    """transcript 末尾是 ToolCall（跳过 StepStart/StepFinish 标记）→ tools。"""
    from agent_lg.graphs.react import route_after_agent
    from agent_lg.transcript import (
        AssistantText,
        StepFinish,
        StepStart,
        ToolCall,
        UserText,
    )

    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            StepStart(),
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="c1", tool_name="echo", args={"text": "hi"}),
            # 模拟 step 结束标记不影响路由（仍视为待执行的 ToolCall）
            StepFinish(reason="normal"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    assert route_after_agent(state) == "tools"


def test_route_after_agent_routes_to_end_when_tail_is_assistant_text_clean() -> None:
    """末尾 AssistantText（无后续 ToolCall）+ policy 不触发 → END。"""
    from agent_lg.graphs.react import route_after_agent
    from agent_lg.transcript import AssistantText, UserText

    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            AssistantText(content="final answer"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    assert route_after_agent(state) == END


def test_route_after_agent_routes_to_reflect_on_consecutive_failures() -> None:
    """末尾 AssistantText + 历史 ToolResult 全 error → reflect。"""
    from agent_lg.graphs.react import route_after_agent
    from agent_lg.transcript import AssistantText, ToolCall, ToolResult, UserText

    state = {
        "messages": [],
        "transcript": [
            UserText(content="x"),
            ToolCall(tool_call_id="1", tool_name="boom", args={"x": "a"}),
            ToolResult(
                tool_call_id="1", tool_name="boom", content="err", status="error"
            ),
            ToolCall(tool_call_id="2", tool_name="boom", args={"x": "b"}),
            ToolResult(
                tool_call_id="2", tool_name="boom", content="err", status="error"
            ),
            AssistantText(content="放弃"),
        ],
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
    }
    assert route_after_agent(state) == "reflect"
