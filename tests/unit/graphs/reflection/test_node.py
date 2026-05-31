"""Reflect 节点单元测试。

reflect_node 是纯函数：输入 state，输出 update dict。LLM 调用通过
FakeWithStructured stub 出来（在 tests/unit/graphs/_fakes.py）；
no live LLM、no console、no IO。
"""

from __future__ import annotations

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_lg.graphs.reflection.node import make_reflect_node
from agent_lg.graphs.reflection.schema import ReflectionVerdict
from tests.unit.graphs._fakes import FakeWithStructured


def _state(messages: list, reflection_count: int = 0) -> dict:
    return {
        "messages": messages,
        "reflection_count": reflection_count,
        "reflection_events": [],
    }


def _ai_with_tool(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


def _tool_error(content: str, tool_call_id: str, name: str = "read_file") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id=tool_call_id, name=name, status="error")


def _make_node(verdict: ReflectionVerdict):
    """工厂助手：起一个 reflect_node，stub LLM 返回指定 verdict。"""
    fake = FakeWithStructured(
        responses=[],  # ainvoke 走 with_structured_output stub，原始 responses 不会被消费
        structured_responses=[verdict],
    )
    return make_reflect_node(fake)


async def test_reflect_node_increments_count() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="on_track",
        reasoning="ok",
        suggested_action="continue",
    ))
    state = _state([HumanMessage(content="x")], reflection_count=0)
    update = await node(state)
    assert update["reflection_count"] == 1


async def test_reflect_node_appends_event() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="stuck",
        reasoning="连续失败",
        suggested_action="inject_hint",
        hint_message="换个工具",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    events = update["reflection_events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["judgment"] == "stuck"
    assert ev["suggested_action"] == "inject_hint"
    assert ev["hint_message"] == "换个工具"
    assert ev["triggered_by"] == "consecutive_tool_failures"


async def test_reflect_node_inject_hint_appends_system_message() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="stuck",
        reasoning="x",
        suggested_action="inject_hint",
        hint_message="请改用 glob_search",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    new_msgs = update["messages"]
    assert len(new_msgs) == 1
    sm = new_msgs[0]
    assert isinstance(sm, SystemMessage)
    assert sm.content == "请改用 glob_search"
    assert sm.additional_kwargs.get("source") == "reflection"


async def test_reflect_node_force_finish_appends_ai_message_no_tool_calls() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="should_finish",
        reasoning="任务已经做完了",
        suggested_action="force_finish",
        hint_message="基于现有信息已能给出答案",
    ))
    # 用临近 recursion limit 触发，让 should_reflect 重跑能拿到 rule
    msgs = [HumanMessage(content="x")] + [
        AIMessage(content=f"step{i}", tool_calls=[]) for i in range(20)
    ]
    update = await node(_state(msgs))
    new_msgs = update["messages"]
    assert len(new_msgs) == 1
    am = new_msgs[0]
    assert isinstance(am, AIMessage)
    assert not am.tool_calls
    assert am.content == "基于现有信息已能给出答案"
    assert am.additional_kwargs.get("source") == "reflection-finish"


async def test_reflect_node_inject_hint_without_hint_message_falls_back() -> None:
    """模型说要 inject_hint 但没给 hint_message：仍写一条占位 SystemMessage，
    避免 reflection 静默失踪。"""
    node = _make_node(ReflectionVerdict(
        judgment="stuck",
        reasoning="x",
        suggested_action="inject_hint",
        hint_message=None,
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    new_msgs = update["messages"]
    assert len(new_msgs) == 1
    sm = new_msgs[0]
    assert isinstance(sm, SystemMessage)
    assert sm.content == "[reflection: 建议调整但未提供 hint]"
    assert sm.additional_kwargs.get("source") == "reflection"


async def test_reflect_node_continue_does_not_touch_messages() -> None:
    node = _make_node(ReflectionVerdict(
        judgment="on_track",
        reasoning="还能继续",
        suggested_action="continue",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))
    # continue 分支：不应包含 messages 键
    assert "messages" not in update


async def test_reflect_node_event_carries_triggered_by() -> None:
    """模拟末尾 AI 无 tool_calls + 近期失败，期望 triggered_by 是
    finishing_after_recent_failures。"""
    node = _make_node(ReflectionVerdict(
        judgment="should_finish",
        reasoning="x",
        suggested_action="continue",
    ))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "y"}, "2"),
        ToolMessage(content="ok", tool_call_id="2", name="read_file"),
        AIMessage(content="提前总结", tool_calls=[]),
    ]
    update = await node(_state(msgs))
    ev = update["reflection_events"][0]
    assert ev["triggered_by"] == "finishing_after_recent_failures"


async def test_reflect_node_appends_user_message_for_provider_compat() -> None:
    """跨 provider 兼容：reflect 调 LLM 前必须在 messages 末尾追加一条 HumanMessage。

    Anthropic 协议要求 conversation 必须以 user message 结尾，否则报
    "model does not support assistant message prefill"。OpenAI 协议宽松不要求，
    所以追加一条 user 提示 prompt 在两种 provider 下都安全（且让 reflect
    要 LLM 干嘛更显式）。
    """
    fake = FakeWithStructured(
        responses=[],
        structured_responses=[ReflectionVerdict(
            judgment="should_finish",
            reasoning="x",
            suggested_action="continue",
        )],
    )
    node = make_reflect_node(fake)
    # 末尾是 AIMessage（最常踩坑的形态：agent 给完 final answer 后被
    # _finishing_after_recent_failures 触发 reflect）
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        AIMessage(content="放弃了", tool_calls=[]),
    ]
    await node(_state(msgs))
    sent = getattr(fake, "last_structured_input", None)
    assert isinstance(sent, list)
    # 原 messages 全部保留
    assert sent[: len(msgs)] == msgs
    # 末尾追加了一条 HumanMessage
    assert len(sent) == len(msgs) + 1
    assert isinstance(sent[-1], HumanMessage)
    assert sent[-1].content


async def test_reflect_node_falls_back_when_parsing_error() -> None:
    """include_raw 兜底：langchain 解析失败时 result["parsing_error"] 非 None，
    节点应降级成 continue verdict 而非抛 OutputParserException。

    复现 bug A：主 history 里有 task_write 调用，LLM 模仿历史输出
    name=task_write 的 tool_call，langchain 在 with_structured_output 模式下
    挑不出 ReflectionVerdict 抛 OutputParserException。include_raw=True 时
    异常被打包进 parsing_error 字段，节点应识别并降级。
    """
    fake_error = OutputParserException(
        "Unknown tool type: 'task_write'. Available tools: ReflectionVerdict"
    )
    fake = FakeWithStructured(
        responses=[],
        # 直接传 dict 模拟 include_raw 的失败形态：parsed=None + parsing_error 非 None
        structured_responses=[{
            "raw": AIMessage(content="", tool_calls=[
                {"name": "task_write", "args": {"tasks": []}, "id": "x", "type": "tool_call"}
            ]),
            "parsed": None,
            "parsing_error": fake_error,
        }],
    )
    node = make_reflect_node(fake)
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))

    # 不抛异常 + reflection_count 仍 +1
    assert update["reflection_count"] == 1
    # 写了一条降级事件，judgment=on_track / action=continue
    events = update["reflection_events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["judgment"] == "on_track"
    assert ev["suggested_action"] == "continue"
    assert ev["hint_message"] is None
    # reasoning 里有失败原因摘要，方便 debug 模式看到
    assert "解析失败" in ev["reasoning"]
    assert "task_write" in ev["reasoning"]  # raw 摘要带上了
    # continue 分支不动 messages
    assert "messages" not in update


async def test_reflect_node_falls_back_when_parsed_is_none() -> None:
    """复现 bug B：LLM 输出纯文本（没调任何 tool_call），langchain 拿不到 schema
    实例返回 parsed=None、parsing_error=None。节点应同样降级而非访问 None.judgment。
    """
    fake = FakeWithStructured(
        responses=[],
        structured_responses=[{
            "raw": AIMessage(content="我觉得继续就好"),
            "parsed": None,
            "parsing_error": None,
        }],
    )
    node = make_reflect_node(fake)
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))

    assert update["reflection_count"] == 1
    events = update["reflection_events"]
    assert len(events) == 1
    ev = events[0]
    assert ev["judgment"] == "on_track"
    assert ev["suggested_action"] == "continue"
    # raw 摘要带上原始文本
    assert "继续" in ev["reasoning"]
    assert "messages" not in update


async def test_reflect_node_truncates_long_raw_in_reasoning() -> None:
    """raw response 很长时摘要要截断，避免 reasoning 字段爆。"""
    long_text = "x" * 1000
    fake = FakeWithStructured(
        responses=[],
        structured_responses=[{
            "raw": AIMessage(content=long_text),
            "parsed": None,
            "parsing_error": None,
        }],
    )
    node = make_reflect_node(fake)
    update = await node(_state([HumanMessage(content="x")]))
    reasoning = update["reflection_events"][0]["reasoning"]
    # 整个 reasoning（含前缀）不应超过 ~300 字（前缀 ~80 + raw 上限 200 = ~280）
    assert len(reasoning) < 400
    assert "..." in reasoning  # 截断标记
