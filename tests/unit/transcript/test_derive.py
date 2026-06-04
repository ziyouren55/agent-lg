"""derive 层的单元测试：parts_to_messages / ensure_protocol_legal / derive_for_llm。"""

from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.transcript import (
    AssistantText,
    Cancelled,
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
    derive_for_llm,
    derive_for_reflect,
    parts_to_messages,
)


def _tc_msg(name: str, tc_id: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": tc_id, "type": "tool_call"}


# =====================================================================
# A. parts_to_messages — 投影 + 分组规则
# =====================================================================


class TestPartsToMessages:
    def test_empty_transcript(self) -> None:
        assert parts_to_messages([]) == []

    def test_single_user_text(self) -> None:
        out = parts_to_messages([UserText(content="hello")])
        assert len(out) == 1
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "hello"

    def test_user_then_assistant_text(self) -> None:
        out = parts_to_messages([
            UserText(content="q"),
            AssistantText(content="a"),
        ])
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "q"
        assert isinstance(out[1], AIMessage)
        assert out[1].content == "a"
        assert out[1].tool_calls == []

    def test_assistant_text_with_one_tool_call_merges(self) -> None:
        out = parts_to_messages([
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={"path": "x"}),
        ])
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == "thinking"
        assert len(ai.tool_calls) == 1
        assert ai.tool_calls[0]["id"] == "1"
        assert ai.tool_calls[0]["name"] == "read_file"
        assert ai.tool_calls[0]["args"] == {"path": "x"}
        assert ai.tool_calls[0]["type"] == "tool_call"

    def test_assistant_text_with_multiple_tool_calls_merges(self) -> None:
        out = parts_to_messages([
            AssistantText(content="parallel"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
            ToolCall(tool_call_id="3", tool_name="run_shell", args={}),
        ])
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == "parallel"
        assert [tc["id"] for tc in ai.tool_calls] == ["1", "2", "3"]

    def test_tool_call_without_preceding_assistant_text(self) -> None:
        out = parts_to_messages([
            ToolCall(tool_call_id="x", tool_name="grep", args={}),
        ])
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == ""
        assert len(ai.tool_calls) == 1
        assert ai.tool_calls[0]["id"] == "x"

    def test_tool_result_projects_to_tool_message(self) -> None:
        out = parts_to_messages([
            ToolResult(tool_call_id="1", tool_name="read_file", content="hello", status="ok"),
        ])
        assert len(out) == 1
        tm = out[0]
        assert isinstance(tm, ToolMessage)
        assert tm.tool_call_id == "1"
        assert tm.name == "read_file"
        assert tm.content == "hello"
        assert tm.status == "success"

    def test_tool_result_error_status(self) -> None:
        out = parts_to_messages([
            ToolResult(tool_call_id="1", tool_name="read_file", content="oops", status="error"),
        ])
        assert isinstance(out[0], ToolMessage)
        assert out[0].status == "error"

    def test_tool_result_cancelled_maps_to_error(self) -> None:
        out = parts_to_messages([
            ToolResult(tool_call_id="1", tool_name="read_file", content="x", status="cancelled"),
        ])
        assert isinstance(out[0], ToolMessage)
        assert out[0].status == "error"

    def test_step_start_finish_not_emitted(self) -> None:
        out = parts_to_messages([
            StepStart(),
            StepFinish(),
        ])
        assert out == []

    def test_step_start_transparent_inside_group(self) -> None:
        """UserText + StepStart + AssistantText + ToolCall → [Human, AI(content+tool_calls)]"""
        out = parts_to_messages([
            UserText(content="q"),
            StepStart(),
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
        ])
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        ai = out[1]
        assert isinstance(ai, AIMessage)
        assert ai.content == "thinking"
        assert len(ai.tool_calls) == 1
        assert ai.tool_calls[0]["id"] == "1"

    def test_step_start_between_assistant_and_tool_call(self) -> None:
        """AssistantText + StepStart + ToolCall → 仍合并成一个 AIMessage（StepStart 透明）"""
        out = parts_to_messages([
            AssistantText(content="thinking"),
            StepStart(),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
        ])
        assert len(out) == 1
        ai = out[0]
        assert isinstance(ai, AIMessage)
        assert ai.content == "thinking"
        assert len(ai.tool_calls) == 1

    def test_step_finish_closes_group(self) -> None:
        """AssistantText + ToolCall + StepFinish + ToolCall → 两个 AIMessage"""
        out = parts_to_messages([
            AssistantText(content="step1"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            StepFinish(),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
        ])
        assert len(out) == 2
        ai1 = out[0]
        ai2 = out[1]
        assert isinstance(ai1, AIMessage)
        assert ai1.content == "step1"
        assert [tc["id"] for tc in ai1.tool_calls] == ["1"]
        assert isinstance(ai2, AIMessage)
        assert ai2.content == ""
        assert [tc["id"] for tc in ai2.tool_calls] == ["2"]

    def test_tool_result_closes_group(self) -> None:
        """AssistantText + ToolCall + ToolResult + ToolCall → 第二个 ToolCall 起新组"""
        out = parts_to_messages([
            AssistantText(content="step1"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            ToolResult(tool_call_id="1", tool_name="read_file", content="ok", status="ok"),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
        ])
        assert len(out) == 3
        ai1, tm, ai2 = out
        assert isinstance(ai1, AIMessage)
        assert [tc["id"] for tc in ai1.tool_calls] == ["1"]
        assert isinstance(tm, ToolMessage)
        assert tm.tool_call_id == "1"
        assert isinstance(ai2, AIMessage)
        assert ai2.content == ""
        assert [tc["id"] for tc in ai2.tool_calls] == ["2"]

    def test_user_text_closes_group(self) -> None:
        out = parts_to_messages([
            AssistantText(content="step1"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            UserText(content="next"),
            ToolCall(tool_call_id="2", tool_name="write_file", args={}),
        ])
        assert len(out) == 3
        ai1, hm, ai2 = out
        assert isinstance(ai1, AIMessage)
        assert [tc["id"] for tc in ai1.tool_calls] == ["1"]
        assert isinstance(hm, HumanMessage)
        assert hm.content == "next"
        assert isinstance(ai2, AIMessage)
        assert [tc["id"] for tc in ai2.tool_calls] == ["2"]


# =====================================================================
# C. derive_for_llm — 端到端 + 幂等
# =====================================================================


class TestDeriveForLLM:
    def test_full_conversation_shape(self) -> None:
        transcript = [
            UserText(content="hello"),
            StepStart(),
            AssistantText(content="let me check"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={"path": "a"}),
            ToolResult(tool_call_id="1", tool_name="read_file", content="data", status="ok"),
            StepFinish(),
            AssistantText(content="done"),
        ]
        out = derive_for_llm(transcript)
        # 纯投影：Human → AI(content+tool_calls=[1]) → Tool(1) → AI("done")
        # derive 不做协议合法化，末尾不追加占位 HumanMessage
        assert len(out) == 4
        assert isinstance(out[0], HumanMessage)
        assert out[0].content == "hello"
        assert isinstance(out[1], AIMessage)
        assert out[1].content == "let me check"
        assert [tc["id"] for tc in out[1].tool_calls] == ["1"]
        assert isinstance(out[2], ToolMessage)
        assert out[2].tool_call_id == "1"
        assert out[2].content == "data"
        assert isinstance(out[3], AIMessage)
        assert out[3].content == "done"

    def test_empty_transcript(self) -> None:
        assert derive_for_llm([]) == []

    def test_idempotent_equal_outputs(self) -> None:
        transcript = [
            UserText(content="q"),
            AssistantText(content="thinking"),
            ToolCall(tool_call_id="1", tool_name="read_file", args={}),
            ToolResult(tool_call_id="1", tool_name="read_file", content="x", status="ok"),
        ]
        a = derive_for_llm(transcript)
        b = derive_for_llm(transcript)
        c = derive_for_llm(transcript)
        # 同一组输入，多次调用结果稳定（不要求 is 相等）
        assert _messages_equal(a, b)
        assert _messages_equal(b, c)

    def test_derive_repairs_orphan_from_aborted_step(self) -> None:
        """transcript 里 ToolCall 没有匹配的 ToolResult（被中止）→ derive 纯投影不补占位。

        协议合法化（孤儿修补）已移至 llm/compat/anthropic.py，derive 只做投影。
        """
        transcript = [
            UserText(content="q"),
            AssistantText(content="trying"),
            ToolCall(tool_call_id="orphan", tool_name="read_file", args={}),
            StepFinish(reason="interrupted"),
        ]
        out = derive_for_llm(transcript)
        # 纯投影：Human → AI(content + tool_calls=[orphan])
        # derive 不合成 fake ToolMessage，那是 prepare_messages 的职责
        assert len(out) == 2
        assert isinstance(out[0], HumanMessage)
        assert isinstance(out[1], AIMessage)
        assert [tc["id"] for tc in out[1].tool_calls] == ["orphan"]


# =====================================================================
# D. derive_for_reflect — 占位别名 = derive_for_llm
# =====================================================================


def test_derive_for_reflect_equals_derive_for_llm() -> None:
    transcript = [
        UserText(content="hello"),
        StepStart(),
        AssistantText(content="let me check"),
        ToolCall(tool_call_id="1", tool_name="read_file", args={}),
        ToolResult(tool_call_id="1", tool_name="read_file", content="data", status="ok"),
        StepFinish(),
    ]
    a = derive_for_llm(transcript)
    b = derive_for_reflect(transcript)
    assert _messages_equal(a, b)


# ---- helpers ----


def _messages_equal(a: list[BaseMessage], b: list[BaseMessage]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if type(x) is not type(y):
            return False
        if x.content != y.content:
            return False
        if isinstance(x, AIMessage) and isinstance(y, AIMessage):
            if x.tool_calls != y.tool_calls:
                return False
        if isinstance(x, ToolMessage) and isinstance(y, ToolMessage):
            if x.tool_call_id != y.tool_call_id:
                return False
            if x.name != y.name:
                return False
            if x.status != y.status:
                return False
    return True


def test_derive_for_llm_uses_filter_compacted() -> None:
    """derive_for_llm 头部串了 filter_compacted：压缩后的 transcript 投影只看尾巴。"""
    from agent_lg.transcript import (
        AssistantText, Compaction, UserText, derive_for_llm,
    )

    old_user = UserText(content="头部 q0")
    tail_user = UserText(content="尾部 q1")
    summary = AssistantText(content="## 目标\nx", metadata={"is_summary": True})
    anchor = Compaction(tail_start_id=tail_user.id)
    transcript = [old_user, tail_user, summary, anchor]

    msgs = derive_for_llm(transcript)
    rendered = "\n".join(str(getattr(m, "content", "")) for m in msgs)
    assert "头部 q0" not in rendered
    assert "尾部 q1" in rendered


def test_summary_assistant_text_projects_to_system_message() -> None:
    """is_summary=True 的 AssistantText 应投影成 SystemMessage，不是 AIMessage。"""
    from agent_lg.transcript import AssistantText, UserText
    from agent_lg.transcript.derive import parts_to_messages

    summary = AssistantText(content="## 目标\nfoo", metadata={"is_summary": True})
    user = UserText(content="继续")
    msgs = parts_to_messages([summary, user])

    assert len(msgs) == 2
    assert isinstance(msgs[0], SystemMessage)
    assert "## 目标" in msgs[0].content
    assert isinstance(msgs[1], HumanMessage)


def test_normal_assistant_text_still_projects_to_ai_message() -> None:
    """没有 is_summary 标记的 AssistantText 仍然投影成 AIMessage。"""
    from agent_lg.transcript import AssistantText
    from agent_lg.transcript.derive import parts_to_messages

    at = AssistantText(content="normal reply")
    msgs = parts_to_messages([at])

    assert len(msgs) == 1
    assert isinstance(msgs[0], AIMessage)
    assert msgs[0].content == "normal reply"


def test_cancelled_part_translates_to_neutral_system_message() -> None:
    """Cancelled(reason="user_interrupt") 翻成中性 SystemMessage。
    措辞只陈述事实,不下"放弃/继续"判断,把消歧权留给 LLM 看下一条 UserText。"""
    transcript = [
        UserText(content="帮我看看baidu网址"),
        Cancelled(reason="user_interrupt"),
        StepFinish(reason="cancelled"),
        UserText(content="帮我看看bing网址"),
    ]
    msgs = derive_for_llm(transcript)

    assert len(msgs) == 3, [type(m).__name__ for m in msgs]
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "帮我看看baidu网址"
    assert isinstance(msgs[1], SystemMessage)
    # 中性措辞:只讲"被中止、未完成"
    assert "中止" in msgs[1].content
    assert "未完成" in msgs[1].content
    # 不能含强制性判断词
    assert "放弃" not in msgs[1].content
    assert "请勿" not in msgs[1].content
    assert isinstance(msgs[2], HumanMessage)
    assert msgs[2].content == "帮我看看bing网址"


def test_cancelled_with_unknown_reason_still_translates() -> None:
    """未来扩展的 reason 值(timeout 等),翻译时也走兜底文案,不抛异常。"""
    msgs = derive_for_llm([Cancelled(reason="some_future_reason")])
    assert len(msgs) == 1
    assert isinstance(msgs[0], SystemMessage)
    assert msgs[0].content  # 非空兜底文案
