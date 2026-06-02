"""Reflect 节点单元测试。

reflect_node 是纯函数：输入 state，输出 update dict。LLM 调用通过
FakeWithStructured stub 出来（在 tests/unit/graphs/_fakes.py）；
no live LLM、no console、no IO。
"""

from __future__ import annotations

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_lg.graphs.reflection.node import make_reflect_node
from agent_lg.graphs.reflection.schema import ReflectionVerdict
from agent_lg.llm.client import DefaultLLMClient
from agent_lg.transcript import (
    AssistantText,
    Part,
    StepFinish,
    ToolCall,
    ToolResult,
    UserText,
)
from tests.unit.graphs._fakes import FakeWithStructured


def _state(
    messages: list,
    reflection_count: int = 0,
    transcript: list[Part] | None = None,
) -> dict:
    """state 助手。

    reflect_node 从 state["transcript"] 派生 LLM 视图。Step 8.3 起 state 不再
    保留 messages 字段——`messages` 入参仅作为构造 transcript 的便利输入；
    若 transcript 未传，自动从 messages 推导一个等价 transcript（够 derive 用）。
    """
    if transcript is None:
        transcript = _messages_to_transcript(messages)
    return {
        "transcript": transcript,
        "reflection_count": reflection_count,
        "reflection_events": [],
    }


def _messages_to_transcript(messages: list) -> list[Part]:
    """测试辅助：把 hand-built messages 翻成等价 transcript Parts。

    只覆盖 reflect 测试用到的形态：HumanMessage / AIMessage(tool_calls) /
    AIMessage(text) / ToolMessage。derive_for_reflect 会把它们投影回等价 messages。
    """
    parts: list[Part] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            parts.append(UserText(content=str(m.content)))
        elif isinstance(m, AIMessage):
            if m.content:
                parts.append(AssistantText(content=str(m.content)))
            for tc in m.tool_calls or []:
                parts.append(ToolCall(
                    tool_call_id=tc["id"],
                    tool_name=tc["name"],
                    args=dict(tc.get("args") or {}),
                ))
        elif isinstance(m, ToolMessage):
            status = "error" if getattr(m, "status", None) == "error" else "ok"
            parts.append(ToolResult(
                tool_call_id=m.tool_call_id,
                tool_name=getattr(m, "name", None) or "unknown",
                content=str(m.content),
                status=status,
            ))
    return parts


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
    client = DefaultLLMClient(fake, provider="anthropic")
    return make_reflect_node(client)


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
        suggested_action="continue",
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
    assert ev["suggested_action"] == "continue"
    assert ev["triggered_by"] == "consecutive_tool_failures"


async def test_reflect_node_force_finish_writes_assistant_text_and_step_finish() -> None:
    """force_finish 应写 transcript = [AssistantText(content=hint), StepFinish(normal)]。

    Step 8.3 起 reflect 节点不再写 legacy messages 键；transcript 是唯一表达。
    StepFinish.reason 用 "normal"——这是"被 reflect 收尾的正常完结"，不属于
    interrupted / recursion_limit。
    """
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

    transcript_update = update.get("transcript")
    assert transcript_update is not None
    assert len(transcript_update) == 2
    at, sf = transcript_update
    assert isinstance(at, AssistantText)
    assert at.content == "基于现有信息已能给出答案"
    assert isinstance(sf, StepFinish)
    assert sf.reason == "normal"
    # 不写 legacy messages 键
    assert "messages" not in update


async def test_reflect_node_force_finish_uses_placeholder_when_no_hint() -> None:
    """hint_message=None → AssistantText 用占位字符串。"""
    node = _make_node(ReflectionVerdict(
        judgment="should_finish",
        reasoning="放弃",
        suggested_action="force_finish",
        hint_message=None,
    ))
    msgs = [HumanMessage(content="x")] + [
        AIMessage(content=f"step{i}", tool_calls=[]) for i in range(20)
    ]
    update = await node(_state(msgs))

    transcript_update = update.get("transcript")
    assert transcript_update is not None
    assert isinstance(transcript_update[0], AssistantText)
    assert transcript_update[0].content == "[reflection: 强制收尾]"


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
    # continue 分支也不写 transcript
    assert "transcript" not in update


async def test_reflect_node_reads_from_transcript_not_messages() -> None:
    """钉死 Step 6 行为：reflect_node 把 LLM 输入派生自 state["transcript"]。

    构造让 messages 与 transcript 内容明显不同：messages 只放兜底 HumanMessage，
    transcript 里放一段真实历史。assert LLM 收到的 messages 来自 transcript。
    """
    node_factory_verdict = ReflectionVerdict(
        judgment="on_track", reasoning="ok", suggested_action="continue",
    )
    fake = FakeWithStructured(
        responses=[],
        structured_responses=[node_factory_verdict],
    )
    node = make_reflect_node(DefaultLLMClient(fake, provider="anthropic"))

    transcript: list[Part] = [
        UserText(content="找一下 README"),
        AssistantText(content="先列一下目录"),
        ToolCall(tool_call_id="t1", tool_name="ls", args={"path": "."}),
        ToolResult(
            tool_call_id="t1",
            tool_name="ls",
            content="README.md\nsrc/",
            status="ok",
        ),
    ]
    state = {
        "transcript": transcript,
        "reflection_count": 0,
        "reflection_events": [],
    }
    await node(state)

    sent = getattr(fake, "last_structured_input", None)
    assert isinstance(sent, list)
    assert sent, "LLM 收到了空 messages，说明仍在读 state['messages']"
    # 第一条应该是来自 UserText 的 HumanMessage
    assert isinstance(sent[0], HumanMessage)
    assert sent[0].content == "找一下 README"


async def test_reflect_node_legacy_inject_hint_falls_back_to_continue() -> None:
    """schema 收窄 inject_hint 后，LLM 万一仍输出 inject_hint：pydantic
    在 with_structured_output 路径下抛 ValidationError 被 include_raw 打包成
    parsing_error；node 应走兜底降级成 continue verdict、不动 messages。

    这条测试钉死"schema 收窄+include_raw 兜底"的协同：旧 LLM 行为残留时
    系统不写 mid-stream SystemMessage、不复发 B 问题。
    """
    fake_error = OutputParserException(
        "value is not a valid enumeration member; permitted: 'continue', 'force_finish'"
    )
    fake = FakeWithStructured(
        responses=[],
        structured_responses=[{
            "raw": AIMessage(content="", tool_calls=[
                {"name": "ReflectionVerdict",
                 "args": {"judgment": "stuck", "reasoning": "x",
                          "suggested_action": "inject_hint", "hint_message": "换个工具"},
                 "id": "x", "type": "tool_call"}
            ]),
            "parsed": None,
            "parsing_error": fake_error,
        }],
    )
    node = make_reflect_node(DefaultLLMClient(fake, provider="anthropic"))
    msgs = [
        _ai_with_tool("read_file", {"path": "x"}, "1"),
        _tool_error("not found", "1"),
        _ai_with_tool("read_file", {"path": "x"}, "2"),
        _tool_error("not found", "2"),
    ]
    update = await node(_state(msgs))

    # 不抛异常 + reflection_count +1
    assert update["reflection_count"] == 1
    # 写了一条降级事件，judgment=on_track / action=continue
    ev = update["reflection_events"][0]
    assert ev["judgment"] == "on_track"
    assert ev["suggested_action"] == "continue"
    # continue 分支：不动 messages，杜绝 mid-stream SystemMessage
    assert "messages" not in update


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
    node = make_reflect_node(DefaultLLMClient(fake, provider="anthropic"))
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
    node = make_reflect_node(DefaultLLMClient(fake, provider="anthropic"))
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
    node = make_reflect_node(DefaultLLMClient(fake, provider="anthropic"))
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
    node = make_reflect_node(DefaultLLMClient(fake, provider="anthropic"))
    update = await node(_state([HumanMessage(content="x")]))
    reasoning = update["reflection_events"][0]["reasoning"]
    # 整个 reasoning（含前缀）不应超过 ~300 字（前缀 ~80 + raw 上限 200 = ~280）
    assert len(reasoning) < 400
    assert "..." in reasoning  # 截断标记
