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
