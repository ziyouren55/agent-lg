from rich.console import Console
from rich.text import Text
from agent_lg.cli.render import _labeled_block


def _render_to_str(renderables) -> str:
    console = Console(width=80, no_color=True)
    with console.capture() as cap:
        for r in renderables:
            console.print(r)
    return cap.get()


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
