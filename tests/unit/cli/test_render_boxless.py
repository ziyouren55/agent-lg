import asyncio

from rich.console import Console
from rich.text import Text
from agent_lg.cli.render import _labeled_block, PanelRenderer
from langchain_core.messages import AIMessage, ToolMessage


def _render_to_str(renderables) -> str:
    console = Console(width=80, no_color=True)
    with console.capture() as cap:
        for r in renderables:
            console.print(r)
    return cap.get()


def _renderer():
    return PanelRenderer(Console(width=80, no_color=True), debug=False)


def test_labeled_block_no_box_chars():
    out = _render_to_str(_labeled_block("step 1 · answer", "hello world"))
    # 无框字符
    assert "╭" not in out and "│" not in out and "╰" not in out
    assert "step 1 · answer" in out
    assert "hello world" in out


def test_labeled_block_label_only():
    parts = _labeled_block("step 2 · tool_call read_file")
    assert len(parts) == 1  # 只有标签行
    out = _render_to_str(parts)
    assert "step 2 · tool_call read_file" in out


def test_labeled_block_body_is_indented():
    out = _render_to_str(_labeled_block("lbl", "X", indent=2))
    # body 行以两个空格缩进出现
    assert any(line.startswith("  X") for line in out.splitlines())


def test_render_ai_answer_no_box():
    r = _renderer()
    r.step = 3
    out_parts = r._render_ai(AIMessage(content="最终答案正文"))
    txt = _render_to_str(out_parts)
    assert "╭" not in txt and "│" not in txt
    assert "step 3 · answer" in txt
    assert "最终答案正文" in txt


def test_render_ai_tool_call_single_line_no_box():
    r = _renderer()
    r.step = 1
    msg = AIMessage(
        content="",
        tool_calls=[{"name": "read_file", "args": {"path": "a.py"}, "id": "x"}],
    )
    txt = _render_to_str(r._render_ai(msg))
    assert "╭" not in txt and "│" not in txt
    assert "read_file" in txt
    assert "step 1" in txt


def test_render_ai_thinking_expanded_no_box():
    r = _renderer()
    r.step = 2
    long_text = "x" * 400  # > THINKING_FOLD_MAX_CHARS(300)
    msg = AIMessage(
        content=long_text,
        tool_calls=[{"name": "read_file", "args": {}, "id": "y"}],
    )
    txt = _render_to_str(r._render_ai(msg))
    assert "╭" not in txt and "│" not in txt
    assert "thinking" in txt


def test_render_tool_result_no_box():
    r = _renderer()
    r.step = 4
    txt = _render_to_str(r._render_tool(ToolMessage(content="结果内容", tool_call_id="t")))
    assert "╭" not in txt and "│" not in txt
    assert "step 4 · tool_result" in txt
    assert "结果内容" in txt


def test_render_tool_task_write_no_box():
    r = _renderer()
    r.step = 5
    txt = _render_to_str(
        r._render_tool(ToolMessage(content="[ ] 任务A", tool_call_id="t"), tool_name="task_write")
    )
    assert "╭" not in txt and "│" not in txt
    assert "📋 任务清单" in txt
    assert "任务A" in txt


# ── Task 4: 其余 5 处 Panel 去框 ─────────────────────────────────────────────

def test_render_recursion_no_box():
    r = _renderer()
    txt = _render_to_str(r._render_recursion_limit(
        {"data": {"content": "本轮中止", "reason": "hard_ceiling"}}
    ))
    assert "╭" not in txt and "│" not in txt
    assert "已达 hard_ceiling" in txt


def test_render_recursion_no_box_grants_exhausted():
    r = _renderer()
    txt = _render_to_str(r._render_recursion_limit(
        {"data": {"content": "步数到顶", "reason": "grants_exhausted"}}
    ))
    assert "╭" not in txt and "│" not in txt
    assert "grants 已用尽" in txt


def test_render_permission_no_box():
    r = _renderer()
    txt = _render_to_str(r._render_permission_panel({
        "data": {
            "tool_name": "run_shell",
            "args_summary": "ls -la",
            "reason": "need to list files",
            "request_id": "req-1",
        }
    }))
    assert "╭" not in txt and "│" not in txt
    assert "审批请求" in txt
    assert "run_shell" in txt


def test_render_compact_breaker_no_box():
    """_render_compact_status 的 breaker_tripped 分支也应去框。"""
    r = _renderer()
    event = {
        "data": {
            "output": {
                "compact_events": [{
                    "noop": False,
                    "tokens_before": 60000,
                    "tokens_after": 60000,
                    "streak_after": 3,
                    "breaker_tripped": True,
                }]
            }
        }
    }
    txt = _render_to_str(r._render_compact_status(event))
    assert "╭" not in txt and "│" not in txt
    assert "熔断" in txt or "连续失败" in txt


def test_render_reflection_no_box():
    r = _renderer()
    r.step = 5
    ev = {
        "judgment": "stuck",
        "reasoning": "工具反复失败",
        "suggested_action": "inject_hint",
        "hint_message": "改用 glob_search",
        "triggered_by": "consecutive_tool_failures",
    }
    txt = _render_to_str([r._render_reflection_panel(ev)])
    assert "╭" not in txt and "│" not in txt
    assert "reflection" in txt


def test_render_prune_no_box():
    """_render_prune_panel 也应去框。"""
    from unittest.mock import MagicMock
    r = _renderer()
    r.step = 3
    ev = MagicMock()
    ev.turns_kept_intact = 2
    ev.truncated_tool_messages = 1
    ev.chars_saved = 500
    ev.protected_tools_hit = []
    txt = _render_to_str([r._render_prune_panel(ev)])
    assert "╭" not in txt and "│" not in txt
    assert "prune" in txt


def test_no_panel_symbol_in_render_module():
    # 回归护栏：确保 render.py 源码里不再残留 Panel( 调用
    import agent_lg.cli.render as rmod
    src = __import__("pathlib").Path(rmod.__file__).read_text(encoding="utf-8")
    assert "Panel(" not in src, "去框后不应再有 Panel( 调用"


# ── Task 5: Live/finalize/step 保留回归测试 ────────────────────────────────────


def test_task_write_still_recognized_for_live():
    """去框后 task_write 事件仍被 _is_task_write_panel 识别(Live 复用不破)"""
    r = _renderer()
    event = {"event": "on_tool_end", "name": "task_write"}
    renderable = r._render_tool(ToolMessage(content="x", tool_call_id="t"), "task_write")[0]
    assert r._is_task_write_panel(event, renderable) is True


def test_step_counter_advances_on_ai_end():
    """step 计数器在 AI 消息后仍自增"""
    r = _renderer()
    assert r.step == 0
    r._dispatch({"event": "on_chat_model_end", "data": {"output": AIMessage(content="hi")}})
    assert r.step == 1


def test_finalize_prints_separator():
    """finalize 仍打印分隔线"""
    console = Console(width=80, no_color=True)
    r = PanelRenderer(console, debug=False)
    with console.capture() as cap:
        asyncio.run(r.finalize())
    assert "─" in cap.get()  # _SEPARATOR 仍打印


# ── C1 回归护栏: task_write Live 路径标签不丢失 ───────────────────────────────


def test_task_write_render_tool_returns_single_renderable():
    """_render_tool task_write 分支必须返回单元素列表，否则两次 _emit 都走 Live，
    第二次会把第一次的标签覆盖。修复前返回 2 个 renderable（列表长度 == 2）。"""
    r = _renderer()
    r.step = 5
    result = r._render_tool(
        ToolMessage(content="[ ] 任务A\n[ ] 任务B", tool_call_id="t"),
        tool_name="task_write",
    )
    assert len(result) == 1, (
        f"task_write 分支应返回单个复合 renderable，实际返回 {len(result)} 个。"
        "多个 renderable 会导致 Live 路径把标签行覆盖。"
    )


def test_task_write_single_renderable_contains_label_and_body():
    """task_write 的单个 renderable 渲染后必须同时含标签文本和 body 内容。
    修复前：Live 第二次 update 只持 body（Padding），标签消失。"""
    r = _renderer()
    r.step = 5
    result = r._render_tool(
        ToolMessage(content="[ ] 任务A\n[ ] 任务B", tool_call_id="t"),
        tool_name="task_write",
    )
    console = Console(width=80, no_color=True)
    with console.capture() as cap:
        console.print(result[0])
    out = cap.get()
    assert "📋 任务清单" in out, f"标签丢失，渲染输出：{out!r}"
    assert "任务A" in out, f"body 内容丢失，渲染输出：{out!r}"
    assert "任务B" in out, f"body 内容丢失，渲染输出：{out!r}"
