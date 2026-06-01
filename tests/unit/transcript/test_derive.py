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
    StepFinish,
    StepStart,
    ToolCall,
    ToolResult,
    UserText,
    derive_for_llm,
    derive_for_reflect,
    ensure_protocol_legal,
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
# B. ensure_protocol_legal — 直接传 messages 测协议兜底
#    （Anthropic 协议两条契约：孤儿 tool_calls 修补 + user-side 终止）
# =====================================================================


# ---- ensure_user_terminal 子逻辑（5 个 case） ----


class TestEnsureProtocolLegalUserTerminal:
    def test_no_op_when_ends_with_human(self) -> None:
        msgs: list[BaseMessage] = [AIMessage(content="hi"), HumanMessage(content="user")]
        out = ensure_protocol_legal(msgs)
        assert out is msgs

    def test_no_op_when_ends_with_tool(self) -> None:
        msgs: list[BaseMessage] = [
            AIMessage(content="", tool_calls=[_tc_msg("read_file", "1")]),
            ToolMessage(content="ok", tool_call_id="1"),
        ]
        out = ensure_protocol_legal(msgs)
        assert out is msgs

    def test_appends_when_ends_with_ai(self) -> None:
        msgs: list[BaseMessage] = [HumanMessage(content="q"), AIMessage(content="answer")]
        out = ensure_protocol_legal(msgs)
        assert out is not msgs
        assert len(out) == len(msgs) + 1
        assert isinstance(out[-1], HumanMessage)
        assert out[-1].content
        # 原列表未被改动
        assert len(msgs) == 2

    def test_appends_when_ends_with_system(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            SystemMessage(content="reflection hint"),
        ]
        out = ensure_protocol_legal(msgs)
        assert isinstance(out[-1], HumanMessage)
        assert len(out) == 3

    def test_passes_through_empty(self) -> None:
        out = ensure_protocol_legal([])
        assert out == []


# ---- repair_orphan_tool_calls 子逻辑（6 个 case） ----


class TestEnsureProtocolLegalRepair:
    def test_no_op_when_all_tool_calls_paired(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            AIMessage(
                content="",
                tool_calls=[_tc_msg("read_file", "1"), _tc_msg("write_file", "2")],
            ),
            ToolMessage(content="ok1", tool_call_id="1", name="read_file"),
            ToolMessage(content="ok2", tool_call_id="2", name="write_file"),
        ]
        out = ensure_protocol_legal(msgs)
        # 末尾是 ToolMessage（合法 user-side），无追加
        assert len(out) == len(msgs)
        tool_ids = [m.tool_call_id for m in out if isinstance(m, ToolMessage)]
        assert tool_ids == ["1", "2"]

    def test_synthesizes_missing_tool_messages(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[_tc_msg("read_file", "orphan-1")]),
            AIMessage(content="warn: aborted"),
        ]
        out = ensure_protocol_legal(msgs)
        # 中间插入合成 ToolMessage；末尾是 AIMessage 所以再追加 HumanMessage
        # 顺序：Human → AI(call) → 合成 Tool → AI(warn) → 占位 Human
        assert len(out) == 5
        inserted = out[2]
        assert isinstance(inserted, ToolMessage)
        assert inserted.tool_call_id == "orphan-1"
        assert inserted.name == "read_file"
        assert inserted.status == "error"
        assert "中止" in inserted.content or "未执行" in inserted.content
        assert isinstance(out[3], AIMessage)
        assert isinstance(out[4], HumanMessage)

    def test_handles_multiple_orphans_in_one_ai_message(self) -> None:
        msgs: list[BaseMessage] = [
            AIMessage(content="", tool_calls=[
                _tc_msg("read_file", "a"),
                _tc_msg("write_file", "b"),
                _tc_msg("run_shell", "c"),
            ]),
        ]
        out = ensure_protocol_legal(msgs)
        # 原 1 条 AI + 3 条合成 ToolMessage（末尾 ToolMessage 合法，无 Human 追加）
        assert len(out) == 4
        tool_msgs = [m for m in out if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["a", "b", "c"]
        assert all(m.status == "error" for m in tool_msgs)

    def test_partial_match_only_fills_missing(self) -> None:
        msgs: list[BaseMessage] = [
            AIMessage(content="", tool_calls=[
                _tc_msg("read_file", "1"),
                _tc_msg("write_file", "2"),
                _tc_msg("run_shell", "3"),
            ]),
            ToolMessage(content="r1", tool_call_id="1", name="read_file"),
            ToolMessage(content="r3", tool_call_id="3", name="run_shell"),
        ]
        out = ensure_protocol_legal(msgs)
        tool_ids = [m.tool_call_id for m in out if isinstance(m, ToolMessage)]
        assert sorted(tool_ids) == ["1", "2", "3"]
        synth = next(
            m for m in out if isinstance(m, ToolMessage) and m.tool_call_id == "2"
        )
        assert synth.status == "error"

    def test_doesnt_touch_ai_without_tool_calls(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            AIMessage(content="hello"),
            HumanMessage(content="q2"),
        ]
        out = ensure_protocol_legal(msgs)
        assert len(out) == len(msgs)
        assert all(type(a) is type(b) for a, b in zip(out, msgs))

    def test_handles_consecutive_ai_with_orphans(self) -> None:
        msgs: list[BaseMessage] = [
            AIMessage(content="", tool_calls=[_tc_msg("read_file", "x")]),
            AIMessage(content="", tool_calls=[_tc_msg("write_file", "y")]),
        ]
        out = ensure_protocol_legal(msgs)
        # 顺序：AI(x) → 合成 Tool(x) → AI(y) → 合成 Tool(y) （末尾 ToolMessage 合法）
        assert len(out) == 4
        assert isinstance(out[0], AIMessage)
        assert out[0].tool_calls[0]["id"] == "x"
        assert isinstance(out[1], ToolMessage)
        assert out[1].tool_call_id == "x"
        assert isinstance(out[2], AIMessage)
        assert out[2].tool_calls[0]["id"] == "y"
        assert isinstance(out[3], ToolMessage)
        assert out[3].tool_call_id == "y"


def test_ensure_protocol_legal_does_not_mutate_input() -> None:
    msgs: list[BaseMessage] = [
        AIMessage(content="", tool_calls=[_tc_msg("read_file", "1")]),
        AIMessage(content="warn"),
    ]
    original_len = len(msgs)
    ensure_protocol_legal(msgs)
    assert len(msgs) == original_len


# ---- ensure_protocol_legal 端到端（4 个 case） ----


class TestEnsureProtocolLegalEndToEnd:
    def test_repairs_orphans_then_no_terminal_append_when_tool_msg_at_end(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[_tc_msg("read_file", "1")]),
        ]
        out = ensure_protocol_legal(msgs)
        assert isinstance(out[-1], ToolMessage)
        assert out[-1].tool_call_id == "1"
        # 没有占位 HumanMessage 追加
        assert len([m for m in out if isinstance(m, HumanMessage)]) == 1

    def test_appends_terminal_when_orphan_followed_by_ai(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[_tc_msg("read_file", "1")]),
            AIMessage(content="warn: aborted"),
        ]
        out = ensure_protocol_legal(msgs)
        assert len(out) == 5
        assert isinstance(out[2], ToolMessage)
        assert isinstance(out[3], AIMessage)
        assert isinstance(out[4], HumanMessage)

    def test_idempotent_on_clean_history(self) -> None:
        msgs: list[BaseMessage] = [
            HumanMessage(content="q"),
            AIMessage(content="", tool_calls=[_tc_msg("read_file", "1")]),
            ToolMessage(content="ok", tool_call_id="1", name="read_file"),
            AIMessage(content="answer"),
            HumanMessage(content="q2"),
        ]
        out = ensure_protocol_legal(msgs)
        assert len(out) == len(msgs)
        # repair 不动 + ensure_user_terminal 不动 → is 同一对象
        assert out is msgs

    def test_passes_through_empty(self) -> None:
        assert ensure_protocol_legal([]) == []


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
        # 期望：Human → AI(content+tool_calls=[1]) → Tool(1) → AI("done") → 末尾占位 Human
        assert len(out) == 5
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
        assert isinstance(out[4], HumanMessage)
        assert out[4].content  # 占位 prompt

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
        """transcript 里 ToolCall 没有匹配的 ToolResult（被中止）→ derive 后补占位。"""
        transcript = [
            UserText(content="q"),
            AssistantText(content="trying"),
            ToolCall(tool_call_id="orphan", tool_name="read_file", args={}),
            StepFinish(reason="interrupted"),
        ]
        out = derive_for_llm(transcript)
        # 顺序：Human → AI(content + tool_calls=[orphan]) → 合成 Tool(orphan, error)
        assert len(out) == 3
        assert isinstance(out[0], HumanMessage)
        assert isinstance(out[1], AIMessage)
        assert [tc["id"] for tc in out[1].tool_calls] == ["orphan"]
        assert isinstance(out[2], ToolMessage)
        assert out[2].tool_call_id == "orphan"
        assert out[2].status == "error"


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
