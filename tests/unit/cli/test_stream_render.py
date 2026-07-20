"""PanelRenderer 流式渲染测试：on_chat_model_stream 逐 token 累加 + Live 起/刷。

被测契约：PanelRenderer 消费真实形状 astream_events 事件 dict 的行为。
不 mock 被测层本身，喂真事件 dict。
"""

from types import SimpleNamespace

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


from langchain_core.messages import AIMessage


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
