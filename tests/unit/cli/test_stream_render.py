"""PanelRenderer 流式渲染测试：on_chat_model_stream 逐 token 累加 + Live 起/刷。

被测契约：PanelRenderer 消费真实形状 astream_events 事件 dict 的行为。
不 mock 被测层本身，喂真事件 dict。
"""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console

from agent_lg.cli.render import PanelRenderer


def _text_chunk(text: str) -> dict:
    """构造 on_chat_model_stream 的正文 token 事件(Anthropic list 形状)。"""
    chunk = SimpleNamespace(content=[{"type": "text", "text": text, "index": 0}])
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def _make_renderer() -> PanelRenderer:
    return PanelRenderer(Console(force_terminal=True, width=60))


def test_text_delta_starts_live_and_accumulates():
    r = _make_renderer()
    for ev in (_text_chunk("你"), _text_chunk("好"), _text_chunk("吗")):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    assert r._answer_buf == "你好吗"
    assert r._answer_live is not None
    assert r._saw_answer_delta is True


def _tool_param_chunk(partial: str) -> dict:
    """构造 tool 参数流事件(input_json_delta,非正文,不可进 answer)。"""
    chunk = SimpleNamespace(
        content=[{"partial_json": partial, "type": "input_json_delta", "index": 0}]
    )
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def test_tool_param_stream_does_not_start_answer_live():
    r = _make_renderer()
    for ev in (_tool_param_chunk('{"path": "p'), _tool_param_chunk('yproject.toml"}')):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False


def test_answer_live_vertical_overflow_visible():
    # 防回归：rich 15 默认 ellipsis 会截断超一屏正文；answer Live 必须 visible。
    r = _make_renderer()
    ev = _text_chunk("x")
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._answer_live is not None
    assert r._answer_live.vertical_overflow == "visible"


def _end_event(content) -> dict:
    return {"event": "on_chat_model_end", "data": {"output": AIMessage(content=content)}}


def _drive(r: PanelRenderer, ev: dict) -> str:
    """喂一个事件,捕获 console 输出。"""
    out_console = r.console
    with out_console.capture() as cap:
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    return cap.get()


def test_streamed_answer_end_swaps_to_markdown_no_dup():
    r = PanelRenderer(Console(force_terminal=True, width=60))
    # 流两块正文
    for ev in (_text_chunk("使用 "), _text_chunk("`uv`")):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    step_after_stream = r.step
    # end 落定
    out = _drive(r, _end_event("使用 `uv`"))
    # Live 已停,状态清空
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False
    # end 未重复递增 step（首块已 +1）
    assert r.step == step_after_stream
    # 落定输出含正文,且只出现一次
    assert out.count("使用") == 1


def test_non_streamed_end_falls_back_to_render_ai():
    # 没流过（fake LLM 不发 stream）→ 走原 _render_ai 分支,step 在 end +1
    r = PanelRenderer(Console(force_terminal=True, width=60))
    before = r.step
    out = _drive(r, _end_event("直接回答"))
    assert r.step == before + 1
    assert "直接回答" in out


def test_task_write_live_stops_answer_live():
    # 先流 answer,再来 task_write → answer Live 应被 stop（互斥）
    r = PanelRenderer(Console(force_terminal=True, width=60))
    ev = _text_chunk("思考中")
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._answer_live is not None
    # 构造 task_write 的 on_tool_end
    tw = ToolMessage(content="- [ ] 任务A", tool_call_id="t1", name="task_write")
    tw_ev = {"event": "on_tool_end", "name": "task_write", "data": {"output": tw}}
    for renderable in r._dispatch(tw_ev):
        r._emit(tw_ev, renderable)
    assert r._answer_live is None  # 被互斥 stop


def test_finalize_stops_answer_live():
    r = PanelRenderer(Console(force_terminal=True, width=60))
    ev = _text_chunk("x")
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._answer_live is not None
    asyncio.run(r.finalize())
    assert r._answer_live is None


def test_render_exception_cleans_answer_live():
    async def _boom_events():
        # 先发一个正文 delta,再抛
        yield _text_chunk("半截")
        raise RuntimeError("boom")

    r = PanelRenderer(Console(force_terminal=True, width=60))
    with_err = False
    try:
        asyncio.run(r.render(_boom_events()))
    except RuntimeError:
        with_err = True
    assert with_err
    assert r._answer_live is None
    assert r._answer_buf == ""


# ---------------------------------------------------------------------------
# I1 回归：流式前言 + 同条消息带 tool_call → tool_call 行不丢渲染
# ---------------------------------------------------------------------------

def _end_event_with_tool_call(prose: str, tool_name: str, tool_args: dict) -> dict:
    """构造 on_chat_model_end 事件：output 同时有 content(前言) 和 tool_calls。"""
    msg = AIMessage(
        content=prose,
        tool_calls=[{"name": tool_name, "args": tool_args, "id": "t1", "type": "tool_call"}],
    )
    return {"event": "on_chat_model_end", "data": {"output": msg}}


def test_streamed_prose_plus_tool_call_renders_both():
    """I1：前言文本流 + 同条消息带 tool_call → 落定输出含前言，也含 tool_call ▸ 行。

    期望：
    - 输出包含前言关键词（说明 prose 正常落定）
    - 输出包含 ▸ read_file（说明 tool_call 行被补渲染，未被丢弃）
    - step 未在 end 再 +1（首块流时已 +1 过）
    """
    r = PanelRenderer(Console(force_terminal=True, width=80))
    prose = "我来查一下这个文件"
    # 先流两块前言
    for ev in (_text_chunk("我来查"), _text_chunk("一下这个文件")):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    step_after_stream = r.step

    # end：同条消息带 tool_call
    end_ev = _end_event_with_tool_call(prose, "read_file", {"path": "x/y.py"})
    with r.console.capture() as cap:
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    out = cap.get()

    # prose 落定（Markdown 版）
    assert "查" in out or "文件" in out, f"prose not in output: {out!r}"
    # tool_call ▸ 行被渲染
    assert "read_file" in out, f"tool_call line missing from output: {out!r}"
    assert "▸" in out, f"▸ marker missing from output: {out!r}"
    # step 未在 end 重复递增
    assert r.step == step_after_stream, (
        f"step incremented again at end: before={step_after_stream}, after={r.step}"
    )
    # 状态清空
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False


# ---------------------------------------------------------------------------
# M1 回归：流过但 end content 抽后为空 → 流式正文不消失
# ---------------------------------------------------------------------------

def _end_event_empty_content() -> dict:
    """构造 on_chat_model_end 事件：output.content 是 _extract_text 抽不出文字的 list。

    模拟 Anthropic extended-thinking: content=[{"type": "thinking", ...}]，
    _extract_text 遍历后 parts 全空 → 返回 ""。
    """
    msg = AIMessage(content=[{"type": "thinking", "thinking": "内部推理内容"}])
    return {"event": "on_chat_model_end", "data": {"output": msg}}


def test_empty_end_content_preserves_streamed_text():
    """M1：流了正文但 end.content 抽后为空 → 流式正文不被擦除，状态正常清空。

    期望：
    - 不抛异常
    - _answer_live 已 stop（is None）
    - _answer_buf 清空
    - _saw_answer_delta 清空
    - 输出中流式正文（"半截答案"）仍可见（Live 帧保留在屏，不被空 Markdown 覆盖）
    """
    r = PanelRenderer(Console(force_terminal=True, width=80))
    streamed_text = "半截答案"
    ev = _text_chunk(streamed_text)
    # 先流一块
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._answer_live is not None
    assert r._answer_buf == streamed_text

    # end：content 抽后为空（thinking-only block）
    end_ev = _end_event_empty_content()
    # 捕获输出（主要看 _finalize_answer_stream 没有打空 Markdown 覆盖）
    with r.console.capture() as cap:
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    out = cap.get()

    # 状态清空
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False
    # 关键：流式正文不应被空 Markdown 抹掉
    # Live stop 时会做 final-refresh，把流式帧写到 console（Console capture 里可见）
    assert streamed_text in out, (
        f"streamed text '{streamed_text}' should still be visible in output, got: {out!r}"
    )
