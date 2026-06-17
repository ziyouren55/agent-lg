"""prune_parts_for_llm 纯函数单元测。

case 列表:
1. 空 parts → 原样返回 + changed=False
2. 只有 1 个 UserText turn(不足 keep_turns=2)→ 原样返回 + changed=False
3. 3 个 turn,head 里 ToolResult 短于 max_chars → 不截断
4. 3 个 turn,head 里 ToolResult 长于 max_chars → 截断 + 标记 + stats 准确
5. head 里 task_write ToolResult 超长 → 不截断 + protected_tools_hit 命中
6. tail 里 ToolResult 不论多长都不动
7. 多个超长非保护 ToolResult → chars_saved 累加正确
8. 截断后的 ToolResult 仍保留 tool_call_id 与 tool_name
9. keep_turns=0 → 全部 parts 进 head,全截(压缩路径行为)
"""

from __future__ import annotations

from agent_lg.context.prune import prune_parts_for_llm
from agent_lg.transcript.parts import (
    AssistantText,
    StepStart,
    ToolCall,
    ToolResult,
    TurnEnd,
    UserText,
)

_MAX = 100  # 测试用短上限


def _tool_result(
    content: str,
    name: str = "read_file",
    call_id: str = "c1",
) -> ToolResult:
    return ToolResult(tool_call_id=call_id, tool_name=name, content=content)


def _make_3turn_parts(tool_content: str = "short") -> list:
    """3 个完整 user turn,每 turn 含一个 ToolResult。"""
    parts = []
    for i in range(3):
        u = UserText(content=f"q{i}")
        tc = ToolCall(tool_call_id=f"c{i}", tool_name="read_file", args={})
        tr = _tool_result(tool_content, call_id=f"c{i}")
        a = AssistantText(content=f"a{i}")
        te = TurnEnd()
        parts.extend([u, tc, tr, a, te])
    return parts


def test_empty_parts_returns_unchanged() -> None:
    out, stats = prune_parts_for_llm([], keep_turns=2,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset())
    assert out == []
    assert stats.changed is False
    assert stats.original_part_count == 0


def test_single_turn_under_threshold_unchanged() -> None:
    parts = [UserText(content="hi"), AssistantText(content="hello")]
    out, stats = prune_parts_for_llm(parts, keep_turns=2,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset())
    assert out == parts
    assert stats.changed is False
    assert stats.turns_kept_intact == 1


def test_short_tool_results_in_head_not_truncated() -> None:
    parts = _make_3turn_parts(tool_content="x" * 10)  # 10 < _MAX
    out, stats = prune_parts_for_llm(parts, keep_turns=2,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset())
    assert stats.truncated_tool_messages == 0
    assert stats.changed is False


def test_long_tool_result_in_head_truncated() -> None:
    parts = _make_3turn_parts(tool_content="x" * 500)  # 500 > _MAX
    out, stats = prune_parts_for_llm(parts, keep_turns=2,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset())
    assert stats.truncated_tool_messages == 1
    assert stats.changed is True
    # turn 0 in head → content truncated
    head_results = [p for p in out if isinstance(p, ToolResult) and p.tool_call_id == "c0"]
    assert len(head_results) == 1
    assert len(head_results[0].content) <= _MAX + 60  # truncated + marker
    assert "[truncated, original" in head_results[0].content


def test_protected_tool_result_not_truncated() -> None:
    parts = _make_3turn_parts()
    # Replace turn 0 ToolResult with oversized task_write
    for i, p in enumerate(parts):
        if isinstance(p, ToolResult) and p.tool_call_id == "c0":
            parts[i] = ToolResult(
                tool_call_id="c0", tool_name="task_write",
                content="x" * 500,
            )
            break
    out, stats = prune_parts_for_llm(parts, keep_turns=2,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset({"task_write"}))
    assert "task_write" in stats.protected_tools_hit
    tw = next(p for p in out if isinstance(p, ToolResult) and p.tool_name == "task_write")
    assert len(tw.content) == 500


def test_tail_tool_results_not_touched() -> None:
    """tail(最近 keep_turns=2 个 turn)内 ToolResult 不截。"""
    parts = _make_3turn_parts(tool_content="x" * 500)
    out, stats = prune_parts_for_llm(parts, keep_turns=2,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset())
    # turn 1, turn 2 in tail → content unchanged
    tail_results = [
        p for p in out
        if isinstance(p, ToolResult) and p.tool_call_id in ("c1", "c2")
    ]
    assert all(len(p.content) == 500 for p in tail_results)


def test_multiple_long_tool_results_chars_saved() -> None:
    """多个超长 ToolResult → chars_saved 累加正确。"""
    parts = _make_3turn_parts(tool_content="x" * 500)
    _, stats = prune_parts_for_llm(parts, keep_turns=1,
                                   tool_output_max_chars=_MAX,
                                   protected_tools=frozenset())
    assert stats.truncated_tool_messages == 2
    assert stats.chars_saved > 0


def test_truncated_result_preserves_ids() -> None:
    """截断后 ToolResult 保留 tool_call_id 和 tool_name。"""
    parts = _make_3turn_parts(tool_content="x" * 500)
    out, _ = prune_parts_for_llm(parts, keep_turns=2,
                                  tool_output_max_chars=_MAX,
                                  protected_tools=frozenset())
    for p in out:
        if isinstance(p, ToolResult) and p.tool_call_id == "c0":
            assert p.tool_name == "read_file"
            assert p.tool_call_id == "c0"


def test_keep_turns_zero_truncates_all() -> None:
    """keep_turns=0 → 所有 ToolResult 进 head,全部截(压缩路径行为)。"""
    parts = _make_3turn_parts(tool_content="x" * 500)
    out, stats = prune_parts_for_llm(parts, keep_turns=0,
                                     tool_output_max_chars=_MAX,
                                     protected_tools=frozenset())
    assert stats.truncated_tool_messages == 3  # all 3 turns truncated
    all_results = [p for p in out if isinstance(p, ToolResult)]
    assert all(len(p.content) <= _MAX + 60 for p in all_results)
