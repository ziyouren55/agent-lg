"""render_user_message 渲染测试：用户消息回显整行底色 + 内容/附件正确。"""

from rich.console import Console

from agent_lg.cli.render import render_error, render_user_message


def _render(renderable, width: int = 40) -> str:
    # no_color=False 才能看到 ANSI 样式码；用带色 capture 验证底色是否覆盖。
    console = Console(width=width, force_terminal=True, color_system="standard")
    with console.capture() as cap:
        console.print(renderable)
    return cap.get()


def test_user_message_contains_text_and_prefix():
    out = _render(render_user_message("帮我看看 render.py"))
    assert "你 ›" in out
    assert "帮我看看 render.py" in out


def test_user_message_no_attachment_hint_when_zero():
    out = _render(render_user_message("普通问题", 0))
    assert "附件" not in out


def test_user_message_shows_attachment_count():
    out = _render(render_user_message("看这张图", 2))
    assert "+2 附件" in out


def test_user_message_has_background_ansi():
    # 整行底色：应含背景色 ANSI 码。grey23 在 standard color_system 下
    # 映射为亮黑背景(100)；truecolor 下为 48;2;* —— 两者都表示"有背景色"。
    out = _render(render_user_message("x"))
    assert "\x1b[" in out  # 有 ANSI 样式
    assert "100m" in out or "48;" in out, f"未见背景色码: {out!r}"


def test_user_message_background_fills_line_width():
    # 整行底色块应撑满终端宽度(内容短时右侧补空格到行宽)。
    # 裸 Text 背景只到文字末尾；用 Padding(style=...) 才撑满 —— 此测试守住这点。
    out = _render(render_user_message("短"), width=30)
    # 去掉 ANSI 后，可见行应接近行宽(内容+右填充空格)。
    import re
    visible = re.sub(r"\x1b\[[0-9;]*m", "", out).rstrip("\n")
    assert len(visible) >= 25, f"底色行未撑满,实际可见长度={len(visible)}: {visible!r}"


def test_render_error_no_box_chars():
    # 错误提示去框：无框字符,含 title + message。
    console = Console(width=60, no_color=True)
    with console.capture() as cap:
        for r in render_error("附件错误", "MediaError: 文件过大"):
            console.print(r)
    out = cap.get()
    assert "╭" not in out and "│" not in out and "╰" not in out
    assert "附件错误" in out
    assert "MediaError: 文件过大" in out

