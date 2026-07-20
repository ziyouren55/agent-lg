"""PanelRenderer 行为测试：

只测 _dispatch / _render_ai / _render_tool 三个分发函数对事件的解读，
不测 Rich 字符级渲染（那是 Rich 的事）。Panel 标题里包含 step 号 + 类型。
"""

from __future__ import annotations

import io
from io import StringIO
from typing import AsyncIterator

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.console import Console as RichConsole
from rich.text import Text

from agent_lg.cli.render import PanelRenderer


def _render_to_str(renderables) -> str:
    """把 renderable 列表渲成纯文本，便于断言内容而非类型。"""
    console = Console(width=80, no_color=True)
    with console.capture() as cap:
        for r in renderables:
            console.print(r)
    return cap.get()


def _ai_with_tool_calls(content: str = "", tool_calls: list[dict] | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


def _tc(name: str, args: dict, tc_id: str) -> dict:
    return {"name": name, "args": args, "id": tc_id, "type": "tool_call"}


def _make_renderer(debug: bool = False) -> PanelRenderer:
    return PanelRenderer(Console(), debug=debug)


def test_render_chat_model_end_with_only_content_emits_answer_panel() -> None:
    r = _make_renderer()
    event = {
        "event": "on_chat_model_end",
        "data": {"output": _ai_with_tool_calls(content="final answer")},
    }
    panels = r._dispatch(event)
    # answer は去框后输出 [label_text, Padding(Markdown)] 两项
    assert len(panels) == 2
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "answer" in txt
    assert "final answer" in txt
    assert r.step == 1


def test_render_chat_model_end_with_content_and_tool_calls_emits_thinking_plus_call() -> None:
    r = _make_renderer()
    event = {
        "event": "on_chat_model_end",
        "data": {"output": _ai_with_tool_calls(
            content="thinking out loud",
            tool_calls=[_tc("read_file", {"path": "x.md"}, "tc1")],
        )},
    }
    panels = r._dispatch(event)
    assert len(panels) == 2
    # 默认（非 debug）thinking 折叠成 dim 单行 Text，不是 Panel
    assert isinstance(panels[0], Text)
    assert "💭" in str(panels[0]) or "思考" in str(panels[0])
    # tool_call 去框后是 Text 单行（含工具名）
    txt = _render_to_str(panels[1:])
    assert "read_file" in txt
    assert "╭" not in txt and "│" not in txt


def test_render_tool_end_emits_tool_result_panel() -> None:
    r = _make_renderer()
    # step 必须 >0 才能在标题里写出来；render_tool 不自增 step
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {"output": ToolMessage(content="hello world", tool_call_id="tc1")},
    }
    panels = r._dispatch(event)
    # 去框后返回 [label_text, Padding(body)] 两项
    assert len(panels) == 2
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "tool_result" in txt
    assert "hello world" in txt


def test_render_tool_end_skips_non_tool_message_output() -> None:
    """wrap_tools 嵌套场景:外层 wrapper 的 on_tool_end output 是裸 str(_runner
    return),内层 ToolNode 才包成 ToolMessage。dispatcher 只渲染 ToolMessage
    那次,中间裸 str 跳过——避免 str.content AttributeError。
    """
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "name": "run_shell",
        "data": {"output": "exit code: 0\nhi\n"},
    }
    assert r._dispatch(event) == []


def test_render_step_increments_per_chat_model_end() -> None:
    r = _make_renderer()
    e = {
        "event": "on_chat_model_end",
        "data": {"output": _ai_with_tool_calls(content="x")},
    }
    r._dispatch(e)
    r._dispatch(e)
    assert r.step == 2


def test_render_ignores_unknown_events() -> None:
    r = _make_renderer()
    assert r._dispatch({"event": "on_chain_start", "data": {}}) == []
    assert r._dispatch({"event": "on_llm_new_token", "data": {}}) == []


def test_render_recursion_limit_emits_red_panel() -> None:
    """runtime 兜住 GraphRecursionError 后 yield on_recursion_limit 合成事件，
    render 应画一条红色 ⚠️ 去框块；step 跟着自增。"""
    r = _make_renderer()
    content = "⚠️ 已达最大推理步数（10 步），本轮中止。"
    panels = r._dispatch({
        "event": "on_recursion_limit",
        "data": {"content": content},
    })
    # 去框后返回 [label_text, Padding(Markdown)] 两项
    assert len(panels) == 2
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "已中止" in txt
    assert r.step == 1
    assert "已达最大推理步数" in txt


def test_render_recursion_limit_handles_missing_content() -> None:
    """防御性：data.content 缺失时不崩，画一条 generic 红色去框块。"""
    r = _make_renderer()
    panels = r._dispatch({"event": "on_recursion_limit", "data": {}})
    # 去框后返回 [label_text, Padding(Markdown)] 两项
    assert len(panels) == 2
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "本轮中止" in txt


async def test_render_consumes_async_event_stream() -> None:
    """端到端：render() 把异步事件流喂给 _dispatch、并打印到 console。
    我们只验"没崩"+"step 自增"，输出内容不 assert（Rich 字符级是 Rich 的事）。
    """
    r = _make_renderer()

    async def fake_events() -> AsyncIterator[dict]:
        yield {
            "event": "on_chat_model_end",
            "data": {"output": _ai_with_tool_calls(content="a")},
        }
        yield {
            "event": "on_chat_model_end",
            "data": {"output": _ai_with_tool_calls(content="b")},
        }

    await r.render(fake_events())
    assert r.step == 2


def _make_renderer_with_console(force_terminal: bool = True) -> tuple[PanelRenderer, io.StringIO]:
    """造一个把输出收到 StringIO 的 renderer，便于断言。

    force_terminal 控制 Rich 是否当作 TTY 渲染（影响 ANSI 序列）。
    """
    buf = io.StringIO()
    console = RichConsole(file=buf, force_terminal=force_terminal, width=120)
    return PanelRenderer(console), buf


def test_task_write_tool_message_renders_with_cyan_panel() -> None:
    """task_write 事件经 _dispatch 出去框标签行（routing 验证）。"""
    r, _ = _make_renderer_with_console()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "task_write",
            "output": ToolMessage(
                content="📋 任务清单（共 2 项）\n[▶] 1. a  ← 进行中\n[ ] 2. b",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    panels = r._dispatch(event)
    # 去框后 task_write 合成单 Group renderable（C1 修复：防 Live 双渲染丢标签）
    assert len(panels) == 1
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "任务清单" in txt


def test_non_task_write_tool_message_still_renders_yellow_panel() -> None:
    """回归保护：其他工具走去框 tool_result 标签行（无 Panel）。"""
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {
            "name": "read_file",
            "output": ToolMessage(content="hi", tool_call_id="tc1", name="read_file"),
        },
    }
    panels = r._dispatch(event)
    # 去框后 [label_text, Padding(body)] 两项
    assert len(panels) == 2
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "tool_result" in txt


def test_task_write_routes_via_top_level_event_name() -> None:
    """回归保护：LangGraph astream_events v2 把工具名放顶层 event["name"]，
    不放 data["name"]。早期实现误读 data["name"] 导致 task_write 永远走
    通用黄色面板——这条断言钉死真实事件形状。"""
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "name": "task_write",
        "data": {
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
            ),
        },
    }
    panels = r._dispatch(event)
    # 去框后 task_write 合成单 Group renderable（C1 修复：防 Live 双渲染丢标签）
    assert len(panels) == 1
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "任务清单" in txt


def test_task_write_routes_via_tool_message_name_fallback() -> None:
    """回归保护：当顶层 event["name"] 缺失，用 ToolMessage.name 兜底。"""
    r = _make_renderer()
    r.step = 1
    event = {
        "event": "on_tool_end",
        "data": {
            "output": ToolMessage(
                content="📋 任务清单（共 1 项）\n[ ] 1. x",
                tool_call_id="tc1",
                name="task_write",
            ),
        },
    }
    panels = r._dispatch(event)
    # 去框后 task_write 合成单 Group renderable（C1 修复：防 Live 双渲染丢标签）
    assert len(panels) == 1
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "任务清单" in txt


async def test_first_task_write_starts_live() -> None:
    """第一次遇到 task_write ToolMessage 时，启动 Live 持有面板。"""
    out = StringIO()
    console = Console(file=out, force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(
        content="清单 v1",
        tool_call_id="x",
        name="task_write",
    )
    event = {
        "event": "on_tool_end",
        "name": "task_write",
        "data": {"output": tool_msg},
    }

    async def stream() -> AsyncIterator[dict]:
        yield event

    await renderer.render(stream())
    assert renderer._task_live is not None
    # 收尾防止 Live 残留影响后续测试
    await renderer.finalize()


async def test_second_task_write_updates_live_in_place() -> None:
    """同一 turn 内多次 task_write：复用同一个 Live，update 而非新建。"""
    out = StringIO()
    console = Console(file=out, force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    def make_event(content: str) -> dict:
        return {
            "event": "on_tool_end",
            "name": "task_write",
            "data": {"output": ToolMessage(
                content=content, tool_call_id="x", name="task_write",
            )},
        }

    async def stream() -> AsyncIterator[dict]:
        yield make_event("清单 v1")
        yield make_event("清单 v2")

    await renderer.render(stream())
    assert renderer._task_live is not None
    # 注：内容更新断言依赖 rich.live 内部 API，这里只断言 live 句柄稳定持有
    await renderer.finalize()


async def test_finalize_stops_task_live_and_clears_handle() -> None:
    """finalize 后 _task_live 清成 None。"""
    console = Console(file=StringIO(), force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(content="x", tool_call_id="y", name="task_write")

    async def stream() -> AsyncIterator[dict]:
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg}}

    await renderer.render(stream())
    assert renderer._task_live is not None

    await renderer.finalize()
    assert renderer._task_live is None


async def test_finalize_without_task_live_only_prints_separator() -> None:
    """没起过 Live 的 turn，finalize 仅打分隔线。"""
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    renderer = PanelRenderer(console)
    await renderer.finalize()
    assert "─" in out.getvalue()


async def test_finalize_resets_for_next_turn() -> None:
    """finalize 后 step 不动，但 _task_live 清掉，下轮可以重新起。"""
    console = Console(file=StringIO(), force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(content="t1", tool_call_id="a", name="task_write")

    async def stream1() -> AsyncIterator[dict]:
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg}}

    await renderer.render(stream1())
    await renderer.finalize()
    assert renderer._task_live is None

    tool_msg2 = ToolMessage(content="t2", tool_call_id="b", name="task_write")

    async def stream2() -> AsyncIterator[dict]:
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg2}}

    await renderer.render(stream2())
    assert renderer._task_live is not None  # 第二轮重新起
    await renderer.finalize()


def test_answer_panel_renders_markdown_with_code_block() -> None:
    """answer 去框后内容以 Markdown 渲染（无 Panel 包装）。"""
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True)
    renderer = PanelRenderer(console)

    ai = AIMessage(content="这是 `code`")
    parts = renderer._render_ai(ai)
    # 去框后是 [label_text, Padding(Markdown)] 两项
    assert len(parts) == 2
    txt = _render_to_str(parts)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "answer" in txt
    assert "code" in txt


def test_answer_panel_normalizes_anthropic_content_block_list() -> None:
    """msg.content 是 [{"type":"text","text":"..."}] 形态时不能直接 str(),
    否则 Markdown 拿到 dict-repr,表格等结构全报废。

    Anthropic / extended-thinking 模型在某些路径下 content 不是 str 而是
    blocks list, render 必须归一成纯文本再喂 Markdown。
    """
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True, width=120)
    renderer = PanelRenderer(console)

    blocks = [
        {"type": "text", "text": "## 标题\n\n| 列1 | 列2 |\n|---|---|\n| a | b |", "index": 0},
    ]
    ai = AIMessage(content=blocks)  # type: ignore[arg-type]
    parts = renderer._render_ai(ai)
    # 去框后两项
    assert len(parts) == 2
    txt = _render_to_str(parts)
    # 无框字符
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    # dict-repr 痕迹不能出现
    assert "{'type'" not in txt
    # Markdown 内容正确渲染（标题、表格文字）
    assert "标题" in txt
    assert "列1" in txt


def test_answer_panel_skips_thinking_and_tool_use_blocks() -> None:
    """blocks list 里 thinking / tool_use 类型不进 answer panel,
    只把 type=='text' 拼进去。"""
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True, width=120)
    renderer = PanelRenderer(console)

    blocks = [
        {"type": "thinking", "thinking": "内部推理不展示"},
        {"type": "text", "text": "正式回答"},
        {"type": "tool_use", "id": "x", "name": "y", "input": {}},
    ]
    # 注意: 只有 content 非空且 tool_calls 为空才走 answer 分支;
    # 这里模拟"模型同时输出 text + tool_use"在 _render_ai 入口的 content 形态,
    # 但 langchain 会把 tool_use 提到 msg.tool_calls 里,这里测纯归一函数行为.
    ai = AIMessage(content=blocks)  # type: ignore[arg-type]
    parts = renderer._render_ai(ai)
    # 去框后两项 [label_text, Padding(Markdown)]；has_tool_calls=False → answer 分支
    assert len(parts) == 2
    txt = _render_to_str(parts)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "正式回答" in txt
    assert "内部推理" not in txt
    assert "tool_use" not in txt


def test_thinking_panel_normalizes_anthropic_content_block_list() -> None:
    """同时有 content + tool_calls 时, thinking(展开形态)的
    content 也要归一,不能 str(list) 化."""
    out = StringIO()
    console = Console(file=out, force_terminal=False, no_color=True, width=120)
    renderer = PanelRenderer(console)
    renderer.debug = True  # 强制展开 thinking

    blocks = [{"type": "text", "text": "思考内容"}]
    ai = AIMessage(
        content=blocks,  # type: ignore[arg-type]
        tool_calls=[{"name": "read_file", "args": {"path": "x"}, "id": "1"}],
    )
    parts = renderer._render_ai(ai)
    # debug=True + has_tool_calls=True → thinking 去框 [label, Padding(body)] + tool_call Text
    # = 3 items (label, padding, tool_call_text)
    assert len(parts) == 3
    txt = _render_to_str(parts)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "thinking" in txt
    assert "思考内容" in txt
    assert "{'type'" not in txt


def test_renderer_dispatches_reflection_event_in_debug() -> None:
    r, _ = _make_renderer_with_console(force_terminal=True)
    r.debug = True
    r.step = 5
    event = {
        "event": "on_chain_end",
        "name": "reflect",
        "data": {
            "output": {
                "reflection_events": [
                    {
                        "judgment": "stuck",
                        "reasoning": "工具反复失败",
                        "suggested_action": "inject_hint",
                        "hint_message": "改用 glob_search",
                        "triggered_by": "consecutive_tool_failures",
                    }
                ]
            }
        },
    }
    panels = r._dispatch(event)
    # 去框后一条 reflection 返回 [label_text, Padding(body)] 两项
    assert len(panels) == 2
    txt = _render_to_str(panels)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "reflection" in txt


def test_renderer_skips_reflection_in_non_debug() -> None:
    r, _ = _make_renderer_with_console(force_terminal=True)
    r.debug = False
    event = {
        "event": "on_chain_end",
        "name": "reflect",
        "data": {
            "output": {
                "reflection_events": [
                    {
                        "judgment": "stuck",
                        "reasoning": "x",
                        "suggested_action": "continue",
                        "hint_message": None,
                        "triggered_by": "near_recursion_limit",
                    }
                ]
            }
        },
    }
    panels = r._dispatch(event)
    assert panels == []


def test_renderer_reflection_panel_includes_hint_when_present() -> None:
    r, buf = _make_renderer_with_console(force_terminal=False)
    r.debug = True
    r.step = 3
    event = {
        "event": "on_chain_end",
        "name": "reflect",
        "data": {
            "output": {
                "reflection_events": [
                    {
                        "judgment": "stuck",
                        "reasoning": "x",
                        "suggested_action": "inject_hint",
                        "hint_message": "改用 glob_search 找文件",
                        "triggered_by": "consecutive_tool_failures",
                    }
                ]
            }
        },
    }
    panels = r._dispatch(event)
    for p in panels:
        r.console.print(p)
    out = buf.getvalue()
    assert "改用 glob_search 找文件" in out


def test_thinking_collapsed_to_dim_line_in_non_debug() -> None:
    """has_content + has_tool_calls 且 debug=False：出 Text 单行，不出 thinking 块。"""
    console = Console(file=StringIO(), force_terminal=False, no_color=True)
    renderer = PanelRenderer(console, debug=False)

    ai = AIMessage(
        content="先想一想",
        tool_calls=[{"id": "x", "name": "read_file", "args": {"path": "a.py"}}],
    )
    items = renderer._render_ai(ai)
    # 第一项是 thinking 折叠后的 Text 单行
    assert isinstance(items[0], Text)
    rendered = str(items[0])
    assert "💭" in rendered or "思考" in rendered
    # 第二项是 tool_call Text 单行（去框），含工具名
    txt = _render_to_str(items[1:])
    assert "read_file" in txt
    assert "╭" not in txt and "│" not in txt


def test_thinking_panel_shown_in_debug() -> None:
    """debug=True：展开 thinking（去框：标签行 + 缩进 body），不折叠。"""
    console = Console(file=StringIO(), force_terminal=False, no_color=True)
    renderer = PanelRenderer(console, debug=True)
    ai = AIMessage(
        content="先想一想",
        tool_calls=[{"id": "x", "name": "read_file", "args": {"path": "a.py"}}],
    )
    items = renderer._render_ai(ai)
    txt = _render_to_str(items)
    assert "thinking" in txt
    assert "先想一想" in txt
    assert "╭" not in txt and "│" not in txt and "╰" not in txt


def test_thinking_long_content_expands_in_non_debug() -> None:
    """非 debug 但 content 超阈值时也展开（去框：标签行 + 缩进 body）。

    兜底场景：模型偶尔不听 prompt，把代码块/最终答案塞进工具循环 content。
    若仍折叠成单行，用户在非 debug 模式下完全看不到内容。
    """
    console = Console(file=StringIO(), force_terminal=False, no_color=True)
    renderer = PanelRenderer(console, debug=False)
    long_content = "x" * (PanelRenderer.THINKING_FOLD_MAX_CHARS + 1)
    ai = AIMessage(
        content=long_content,
        tool_calls=[{"id": "x", "name": "read_file", "args": {"path": "a.py"}}],
    )
    items = renderer._render_ai(ai)
    txt = _render_to_str(items)
    # 展开：含 thinking 标签，无框字符
    assert "thinking" in txt
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    # 没有 dim 折叠单行（折叠时 items[0] 是 Text 含 "💭"）
    assert not any("💭" in str(x) for x in items)


def test_thinking_at_threshold_still_collapses() -> None:
    """边界：长度恰等于阈值仍折叠（严格大于才展开）。"""
    console = Console(file=StringIO(), force_terminal=False, no_color=True)
    renderer = PanelRenderer(console, debug=False)
    boundary_content = "x" * PanelRenderer.THINKING_FOLD_MAX_CHARS
    ai = AIMessage(
        content=boundary_content,
        tool_calls=[{"id": "x", "name": "read_file", "args": {"path": "a.py"}}],
    )
    items = renderer._render_ai(ai)
    assert isinstance(items[0], Text)


def test_tool_call_renders_single_line_for_known_tool() -> None:
    """read_file → path 单行，去框（Text，无 Panel）。"""
    console = Console(file=StringIO(), force_terminal=False, no_color=True)
    renderer = PanelRenderer(console)
    ai = AIMessage(
        content="",
        tool_calls=[{"id": "x", "name": "read_file", "args": {"path": "src/a.py"}}],
    )
    items = renderer._render_ai(ai)
    txt = _render_to_str(items)
    assert "src/a.py" in txt
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    # 单行：渲染结果只有一行实质内容（去掉空行后）
    non_empty = [ln for ln in txt.splitlines() if ln.strip()]
    assert len(non_empty) == 1


def test_tool_call_renders_write_file_with_size() -> None:
    """write_file 显示 path + 字数。"""
    from agent_lg.cli.render import _format_tool_call_summary
    summary = _format_tool_call_summary("write_file", {"path": "x.py", "content": "abc"})
    assert "x.py" in summary
    assert "3" in summary  # 3 字


def test_tool_call_renders_run_shell_truncated() -> None:
    """run_shell 长命令截断到 60 字。"""
    from agent_lg.cli.render import _format_tool_call_summary
    long_cmd = "echo " + "x" * 200
    summary = _format_tool_call_summary("run_shell", {"command": long_cmd})
    assert len(summary) <= 60
    assert summary.endswith("...")


def test_tool_call_renders_task_write_with_count() -> None:
    """task_write 显示 tasks 项数（schema 字段名是 tasks，不是 todos）。"""
    from agent_lg.cli.render import _format_tool_call_summary
    args = {
        "tasks": [
            {"content": "a", "status": "pending"},
            {"content": "b", "status": "in_progress"},
            {"content": "c", "status": "completed"},
        ]
    }
    summary = _format_tool_call_summary("task_write", args)
    assert "3 项" in summary


def test_tool_call_task_write_empty_tasks_shows_zero() -> None:
    """task_write tasks 为空数组时显示 0 项（边界用例，不抛异常）。"""
    from agent_lg.cli.render import _format_tool_call_summary
    summary = _format_tool_call_summary("task_write", {"tasks": []})
    assert "0 项" in summary


def test_tool_call_falls_back_for_unknown_tool() -> None:
    """未知工具：取 args 第一个键值对截断。"""
    from agent_lg.cli.render import _format_tool_call_summary
    s = _format_tool_call_summary("mystery_tool", {"foo": "bar"})
    assert "foo" in s and "bar" in s


def test_tool_call_fallback_no_args() -> None:
    from agent_lg.cli.render import _format_tool_call_summary
    s = _format_tool_call_summary("mystery_tool", {})
    assert "无参数" in s


def test_tool_call_renderer_exception_falls_back_safely() -> None:
    """已知工具的渲染器抛异常时，降级到 fallback 而非崩溃。"""
    from agent_lg.cli.render import _format_tool_call_summary
    # write_file 期望 path/content；缺 content 时 len("") = 0，不抛
    # 真造一个会抛的：args 是 None 让 dict.get 抛
    s = _format_tool_call_summary("write_file", None)  # type: ignore[arg-type]
    # fallback 接住
    assert isinstance(s, str)


def test_renderer_dispatches_compact_started_in_debug() -> None:
    r, _ = _make_renderer_with_console(force_terminal=True)
    r.debug = True
    event = {
        "event": "on_chain_start",
        "name": "compact",
        "data": {},
    }
    items = r._dispatch(event)
    # 至少出一条 dim 提示（Text or 类似）
    from rich.text import Text
    assert any(isinstance(i, Text) for i in items) or items != []


def test_renderer_dispatches_compact_ended_success() -> None:
    from rich.text import Text
    r, _ = _make_renderer_with_console(force_terminal=True)
    r.debug = False
    event = {
        "event": "on_chain_end",
        "name": "compact",
        "data": {
            "output": {
                "compact_events": [{
                    "noop": False,
                    "tokens_before": 60000,
                    "tokens_after": 32500,
                    "breaker_tripped": False,
                }]
            }
        },
    }
    items = r._dispatch(event)
    assert len(items) == 2
    assert isinstance(items[0], Text)
    assert "压缩" in str(items[0])
    assert "60" in str(items[0])


def test_renderer_dispatches_compact_ended_noop_head_empty() -> None:
    """方向 4 新增: noop head_empty 走 yellow 跳过文字."""
    from rich.text import Text
    r, _ = _make_renderer_with_console(force_terminal=True)
    event = {
        "event": "on_chain_end",
        "name": "compact",
        "data": {
            "output": {
                "compact_events": [{
                    "noop": True,
                    "noop_reason": "head_empty",
                    "tail_budget_tokens": 8000,
                    "tokens_before": 200,
                    "tokens_after": 200,
                    "breaker_tripped": False,
                }]
            }
        },
    }
    items = r._dispatch(event)
    assert len(items) == 1
    assert isinstance(items[0], Text)
    text = str(items[0])
    assert "head_empty" in text or "装下" in text or "跳过" in text
    assert "压缩完成" not in text


def test_renderer_dispatches_compact_ended_noop_tail_too_large() -> None:
    """方向 4 新增: noop tail_too_large 走 yellow 跳过文字."""
    from rich.text import Text
    r, _ = _make_renderer_with_console(force_terminal=True)
    event = {
        "event": "on_chain_end",
        "name": "compact",
        "data": {
            "output": {
                "compact_events": [{
                    "noop": True,
                    "noop_reason": "tail_too_large",
                    "tail_budget_tokens": 8000,
                    "tokens_before": 12000,
                    "tokens_after": 12000,
                    "breaker_tripped": False,
                }]
            }
        },
    }
    items = r._dispatch(event)
    assert len(items) == 1
    assert isinstance(items[0], Text)
    text = str(items[0])
    assert "tail_too_large" in text or "末步" in text or "超" in text
    assert "压缩完成" not in text


def test_renderer_dispatches_compact_ended_breaker_tripped() -> None:
    """方向 4 新增: breaker_tripped 出去框红色块。"""
    r, _ = _make_renderer_with_console(force_terminal=True)
    event = {
        "event": "on_chain_end",
        "name": "compact",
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
        },
    }
    items = r._dispatch(event)
    # 去框后 [label_text, Padding(body)] 两项
    assert len(items) == 2
    txt = _render_to_str(items)
    assert "╭" not in txt and "│" not in txt and "╰" not in txt
    assert "熔断" in txt or "连续失败" in txt


def test_renderer_skips_compact_event_without_events_list() -> None:
    """data.output 里没 compact_events 时不崩。"""
    r, _ = _make_renderer_with_console(force_terminal=True)
    event = {
        "event": "on_chain_end",
        "name": "compact",
        "data": {"output": {}},
    }
    out = r._dispatch(event)
    assert out == [] or all(out)


async def test_render_exception_path_stops_live_and_clears_handle() -> None:
    """render() 中途抛异常时，兜底 stop Live 并清 handle，避免泄漏。

    场景：reflection 节点崩、事件流上游异常等情况下，REPL 来不及调
    finalize()，Live 留在 started 会污染下一轮终端状态。
    """
    console = Console(file=StringIO(), force_terminal=True, no_color=True)
    renderer = PanelRenderer(console)

    tool_msg = ToolMessage(content="清单 v1", tool_call_id="x", name="task_write")

    async def stream() -> AsyncIterator[dict]:
        # 第一条事件先把 Live 起起来
        yield {"event": "on_tool_end", "name": "task_write", "data": {"output": tool_msg}}
        # 第二条事件抛异常，模拟下游崩溃
        raise RuntimeError("simulated downstream crash")

    import pytest
    with pytest.raises(RuntimeError, match="simulated downstream crash"):
        await renderer.render(stream())

    # 关键断言：异常冒出去之前 Live 已经被兜底清了
    assert renderer._task_live is None


def test_tool_result_long_content_is_truncated() -> None:
    """超过 15 行的 tool_result 只显示前 15 行 + 折叠提示。"""
    r = _make_renderer()
    r.step = 1
    long_content = "\n".join(f"line {i}" for i in range(40))
    event = {
        "event": "on_tool_end",
        "name": "read_file",
        "data": {"output": ToolMessage(content=long_content, tool_call_id="tc1")},
    }
    panels = r._dispatch(event)
    # 去框后 [label_text, Padding(body)] 两项
    assert len(panels) == 2
    body = _render_to_str(panels)
    # 前 15 行出现
    assert "line 0" in body
    assert "line 14" in body
    # 第 16 行不出现
    assert "line 15" not in body
    # 有折叠提示
    assert "省略" in body or "折叠" in body


def test_tool_result_short_content_not_truncated() -> None:
    """不足 15 行的 tool_result 全量显示，无折叠提示。"""
    r = _make_renderer()
    r.step = 1
    short_content = "line 1\nline 2\nline 3"
    event = {
        "event": "on_tool_end",
        "name": "read_file",
        "data": {"output": ToolMessage(content=short_content, tool_call_id="tc1")},
    }
    panels = r._dispatch(event)
    body = _render_to_str(panels)
    assert "line 1" in body
    assert "line 3" in body
    assert "省略" not in body


def test_tool_result_not_truncated_in_debug() -> None:
    """debug 模式不截断，全量显示。"""
    r = _make_renderer(debug=True)
    r.step = 1
    long_content = "\n".join(f"line {i}" for i in range(40))
    event = {
        "event": "on_tool_end",
        "name": "read_file",
        "data": {"output": ToolMessage(content=long_content, tool_call_id="tc1")},
    }
    panels = r._dispatch(event)
    body = _render_to_str(panels)
    assert "line 39" in body
    assert "省略" not in body


def test_task_write_tool_result_not_truncated() -> None:
    """task_write 的结果不截断，无论多少行。"""
    r = _make_renderer()
    r.step = 1
    long_content = "\n".join(f"task {i}" for i in range(40))
    event = {
        "event": "on_tool_end",
        "name": "task_write",
        "data": {"output": ToolMessage(content=long_content, tool_call_id="tc1", name="task_write")},
    }
    panels = r._dispatch(event)
    body = _render_to_str(panels)
    assert "task 39" in body
    assert "省略" not in body


def test_compact_start_shows_dim_text_in_non_debug() -> None:
    """非 debug 模式：compact 开始显示单行 dim 文字。"""
    r = _make_renderer()
    event = {"event": "on_chain_start", "name": "compact", "data": {}}
    items = r._dispatch(event)
    assert len(items) == 1
    text = str(items[0])
    assert "压缩" in text


def test_compact_end_success_shows_dim_text() -> None:
    """compact 完成（成功）显示单行含 token 数的 dim 文字，不是 Panel。"""
    from rich.text import Text

    r = _make_renderer()
    event = {
        "event": "on_chain_end",
        "name": "compact",
        "data": {"output": {"compact_events": [
            {"noop": False, "tokens_before": 3000, "tokens_after": 1800,
             "breaker_tripped": False}
        ]}},
    }
    items = r._dispatch(event)
    assert len(items) == 2
    assert isinstance(items[0], Text)
    text = str(items[0])
    assert "3" in text   # tokens_before
    assert "1" in text   # tokens_after
    assert "压缩" in text


def test_compact_end_noop_shows_warning_text() -> None:
    """compact noop 显示黄色跳过文字。"""
    r = _make_renderer()
    event = {
        "event": "on_chain_end",
        "name": "compact",
        "data": {"output": {"compact_events": [
            {"noop": True, "noop_reason": "head_empty",
             "tail_budget_tokens": 8000,
             "tokens_before": 200, "tokens_after": 200,
             "breaker_tripped": False}
        ]}},
    }
    items = r._dispatch(event)
    assert len(items) == 1
    text = str(items[0])
    assert "跳过" in text or "head_empty" in text or "装下" in text


async def test_render_extension_granted_panel() -> None:
    """on_extension_granted 事件出去框黄块, 含 grant_no/grants_total/new_limit/step。"""
    console = Console(file=StringIO(), width=80, force_terminal=True, no_color=True, highlight=False)
    renderer = PanelRenderer(console)

    async def gen():
        yield {
            "event": "on_extension_granted",
            "data": {
                "grant_no": 2,
                "grants_total": 3,
                "new_limit": 50,
                "step": 50,
                "hard_ceiling": 500,
            },
        }

    await renderer.render(gen())
    output = console.file.getvalue()
    assert "自动延展" in output
    assert "2/3" in output or "2 / 3" in output
    assert "50" in output


async def test_render_recursion_limit_red_panel_with_reason() -> None:
    """on_recursion_limit 含 reason=grants_exhausted 时面板提示原因。"""
    console = Console(file=StringIO(), width=80, force_terminal=True)
    renderer = PanelRenderer(console)

    async def gen():
        yield {
            "event": "on_recursion_limit",
            "data": {
                "content": "⚠️ 已达最大推理步数",
                "reason": "grants_exhausted",
                "step": 200,
            },
        }

    await renderer.render(gen())
    output = console.file.getvalue()
    assert "grants 已用尽" in output


def test_mcp_tool_summary_shows_server_and_tool() -> None:
    """mcp__filesystem__read_file → 摘要含 'filesystem: read_file' + arg 值。"""
    from agent_lg.cli.render import _format_tool_call_summary

    s = _format_tool_call_summary(
        "mcp__filesystem__read_file",
        {"path": "/tmp/x.txt"},
    )
    # 具体格式由 implementer 定,但两个关键信息必须在
    assert "filesystem" in s
    assert "read_file" in s
    assert "/tmp/x.txt" in s


def test_mcp_tool_summary_empty_args() -> None:
    """无 args → 只显示 server:tool 也 OK,不抛。"""
    from agent_lg.cli.render import _format_tool_call_summary

    s = _format_tool_call_summary("mcp__gh__list_issues", {})
    assert "gh" in s
    assert "list_issues" in s


def test_mcp_tool_summary_long_arg_truncated() -> None:
    """arg 值过长 → 截断到 60 字。"""
    from agent_lg.cli.render import _format_tool_call_summary

    long_val = "x" * 200
    s = _format_tool_call_summary("mcp__srv__do", {"query": long_val})
    assert len(s) < 120  # 大致上限,给格式化留余量


def test_mcp_tool_summary_falls_back_on_unusual_args() -> None:
    """args 含嵌套 dict / list → fallback 不抛。"""
    from agent_lg.cli.render import _format_tool_call_summary

    s = _format_tool_call_summary(
        "mcp__srv__do",
        {"nested": {"a": [1, 2, 3]}},
    )
    assert "srv" in s
    assert "do" in s


def test_non_mcp_tool_uses_existing_renderer() -> None:
    """回归:read_file 走原本的表分派(不因加了 MCP 分支破坏)。"""
    from agent_lg.cli.render import _format_tool_call_summary

    s = _format_tool_call_summary("read_file", {"path": "/tmp/x"})
    assert s == "/tmp/x"
