"""normalize_for_anthropic + 内部辅助函数的归一行为测试。"""

from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_lg.graphs._messages import (
    ensure_user_terminal,
    normalize_for_anthropic,
    repair_orphan_tool_calls,
)


def _tc(name: str, tc_id: str) -> dict:
    return {"name": name, "args": {}, "id": tc_id, "type": "tool_call"}


def test_ensure_user_terminal_no_op_when_ends_with_human() -> None:
    msgs = [AIMessage(content="hi"), HumanMessage(content="user")]
    out = ensure_user_terminal(msgs)
    assert out is msgs


def test_ensure_user_terminal_no_op_when_ends_with_tool() -> None:
    msgs = [
        AIMessage(content="", tool_calls=[_tc("read_file", "1")]),
        ToolMessage(content="ok", tool_call_id="1"),
    ]
    out = ensure_user_terminal(msgs)
    assert out is msgs


def test_ensure_user_terminal_appends_when_ends_with_ai() -> None:
    msgs = [HumanMessage(content="q"), AIMessage(content="answer")]
    out = ensure_user_terminal(msgs)
    assert out is not msgs
    assert len(out) == len(msgs) + 1
    assert isinstance(out[-1], HumanMessage)
    assert out[-1].content
    # 原列表未被改动
    assert len(msgs) == 2


def test_ensure_user_terminal_appends_when_ends_with_system() -> None:
    """SystemMessage 也不算 user terminal——Anthropic 把 system 合并到顶层
    system 字段，留在 messages 里 langchain 的翻译路径不一定能正确处理。
    保守：当作非 user 终结，追加占位。"""
    msgs = [HumanMessage(content="q"), SystemMessage(content="reflection hint")]
    out = ensure_user_terminal(msgs)
    assert isinstance(out[-1], HumanMessage)
    assert len(out) == 3


def test_ensure_user_terminal_passes_through_empty() -> None:
    """空列表原样返回——让上层报错，不在归一层兜。"""
    out = ensure_user_terminal([])
    assert out == []


# ---- repair_orphan_tool_calls ----


def test_repair_no_op_when_all_tool_calls_paired() -> None:
    """完整 tool_calls + 全部 ToolMessage 配齐 → 无需修复。"""
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_tc("read_file", "1"), _tc("write_file", "2")]),
        ToolMessage(content="ok1", tool_call_id="1", name="read_file"),
        ToolMessage(content="ok2", tool_call_id="2", name="write_file"),
    ]
    out = repair_orphan_tool_calls(msgs)
    assert len(out) == len(msgs)
    # 原 ToolMessage 都在
    tool_ids = [m.tool_call_id for m in out if isinstance(m, ToolMessage)]
    assert tool_ids == ["1", "2"]


def test_repair_synthesizes_missing_tool_messages() -> None:
    """单个 tool_call 没匹配 → 合成 1 条 fake ToolMessage，content 标明被中断。"""
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_tc("read_file", "orphan-1")]),
        # 没有对应 ToolMessage，紧接着是中断兜底的 AIMessage
        AIMessage(content="⚠️ 已中止"),
    ]
    out = repair_orphan_tool_calls(msgs)
    # 中间应插入了一条 ToolMessage 占位
    assert len(out) == 4
    inserted = out[2]
    assert isinstance(inserted, ToolMessage)
    assert inserted.tool_call_id == "orphan-1"
    assert inserted.name == "read_file"
    assert inserted.status == "error"
    assert "中止" in inserted.content or "未执行" in inserted.content
    # 后面的 ⚠️ AIMessage 仍在
    assert isinstance(out[3], AIMessage)


def test_repair_handles_multiple_orphans_in_one_ai_message() -> None:
    """并行 tool_calls 全部孤儿 → 合成全部占位。"""
    msgs = [
        AIMessage(content="", tool_calls=[
            _tc("read_file", "a"), _tc("write_file", "b"), _tc("run_shell", "c"),
        ]),
        # 没有任何 ToolMessage 跟上
    ]
    out = repair_orphan_tool_calls(msgs)
    assert len(out) == 4  # 原 1 条 AI + 3 条合成 ToolMessage
    tool_msgs = [m for m in out if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["a", "b", "c"]
    assert all(m.status == "error" for m in tool_msgs)


def test_repair_partial_match_only_fills_missing() -> None:
    """部分 tool_call 配齐、部分孤儿 → 只补孤儿，不重复已有的。"""
    msgs = [
        AIMessage(content="", tool_calls=[
            _tc("read_file", "1"), _tc("write_file", "2"), _tc("run_shell", "3"),
        ]),
        ToolMessage(content="r1", tool_call_id="1", name="read_file"),
        ToolMessage(content="r3", tool_call_id="3", name="run_shell"),
        # 缺 id=2
    ]
    out = repair_orphan_tool_calls(msgs)
    tool_ids = [m.tool_call_id for m in out if isinstance(m, ToolMessage)]
    assert sorted(tool_ids) == ["1", "2", "3"]
    # id=2 那条是合成的（status=error）
    synth = next(m for m in out if isinstance(m, ToolMessage) and m.tool_call_id == "2")
    assert synth.status == "error"


def test_repair_doesnt_touch_ai_without_tool_calls() -> None:
    """普通 AIMessage（无 tool_calls）+ 后面任意消息 → 不动。"""
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="hello"),
        HumanMessage(content="q2"),
    ]
    out = repair_orphan_tool_calls(msgs)
    assert len(out) == len(msgs)
    assert all(type(a) is type(b) for a, b in zip(out, msgs))


def test_repair_handles_consecutive_ai_with_orphans() -> None:
    """连续两组 AIMessage(tool_calls) 都孤儿 → 各自补齐。"""
    msgs = [
        AIMessage(content="", tool_calls=[_tc("read_file", "x")]),
        AIMessage(content="", tool_calls=[_tc("write_file", "y")]),
    ]
    out = repair_orphan_tool_calls(msgs)
    assert len(out) == 4
    # 顺序：AI(x) → Tool(x) → AI(y) → Tool(y)
    assert isinstance(out[0], AIMessage) and out[0].tool_calls[0]["id"] == "x"
    assert isinstance(out[1], ToolMessage) and out[1].tool_call_id == "x"
    assert isinstance(out[2], AIMessage) and out[2].tool_calls[0]["id"] == "y"
    assert isinstance(out[3], ToolMessage) and out[3].tool_call_id == "y"


def test_repair_does_not_mutate_input() -> None:
    msgs = [
        AIMessage(content="", tool_calls=[_tc("read_file", "1")]),
        AIMessage(content="⚠️"),
    ]
    original_len = len(msgs)
    repair_orphan_tool_calls(msgs)
    assert len(msgs) == original_len


# ---- normalize_for_anthropic（chain 起来的端到端）----


def test_normalize_repairs_orphans_then_no_terminal_append_when_tool_msg_at_end() -> None:
    """孤儿补齐后末尾是合成的 ToolMessage（合法 user-side）→ 不再追加 Human 占位。"""
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_tc("read_file", "1")]),
        # 后面没东西，直接孤儿
    ]
    out = normalize_for_anthropic(msgs)
    assert isinstance(out[-1], ToolMessage)
    assert out[-1].tool_call_id == "1"
    # 没有占位 HumanMessage
    assert len([m for m in out if isinstance(m, HumanMessage)]) == 1


def test_normalize_appends_terminal_when_orphan_followed_by_ai() -> None:
    """孤儿补齐后末尾仍是 AIMessage（中断兜底的⚠️）→ 追加占位 HumanMessage。"""
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_tc("read_file", "1")]),
        AIMessage(content="⚠️ 已中止"),
    ]
    out = normalize_for_anthropic(msgs)
    # 顺序：Human → AI(call) → 合成 Tool → AI(⚠️) → 占位 Human
    assert len(out) == 5
    assert isinstance(out[2], ToolMessage)
    assert isinstance(out[3], AIMessage)
    assert isinstance(out[4], HumanMessage)


def test_normalize_idempotent_on_clean_history() -> None:
    """已经合法的 messages（无孤儿、合法收尾）→ normalize 等价于原样。"""
    msgs = [
        HumanMessage(content="q"),
        AIMessage(content="", tool_calls=[_tc("read_file", "1")]),
        ToolMessage(content="ok", tool_call_id="1", name="read_file"),
        AIMessage(content="answer"),
        HumanMessage(content="q2"),
    ]
    out = normalize_for_anthropic(msgs)
    assert len(out) == len(msgs)
    # repair 不动 + ensure_user_terminal 不动 → is 同一对象
    assert out is msgs


def test_normalize_passes_through_empty() -> None:
    assert normalize_for_anthropic([]) == []
