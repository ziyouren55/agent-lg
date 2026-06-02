"""Anthropic 协议合法化的单测。

从 tests/unit/transcript/test_derive.py 的 B 段（ensure_protocol_legal）搬来，
断言完全保留。这层职责从 transcript 模块移到 llm/compat/ 后，原文件 B 段删除
（在 Task 3 完成）。
"""

from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.llm.compat.anthropic import ensure_protocol_legal


def _tc_msg(name: str, tc_id: str, args: dict | None = None) -> dict:
    return {"name": name, "args": args or {}, "id": tc_id, "type": "tool_call"}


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
