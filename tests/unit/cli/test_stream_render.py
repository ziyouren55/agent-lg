"""PanelRenderer 渲染测试（v3）：spinner 进度 + 落定完整 Markdown。

v3 决策(见 spec)：老 REPL 放弃 rich Live 流式正文渲染(rich 主屏做不了 CC 的超屏
流式,连撞三次机制墙)。改为:
- on_chat_model_start → 起单行 spinner「思考中」
- on_chat_model_stream → 不渲染正文;首个正文 token 把 spinner 切「生成中」
- on_chat_model_end → 停 spinner,走 _render_ai 一次性 print 完整 Markdown 高亮

被测契约：PanelRenderer 消费真实形状 astream_events 事件 dict 的行为。
不 mock 被测层本身，喂真事件 dict。
"""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console

from agent_lg.cli.render import PanelRenderer


def _make_renderer() -> PanelRenderer:
    return PanelRenderer(Console(force_terminal=True, width=60))


def _start_event() -> dict:
    return {"event": "on_chat_model_start", "data": {}}


def _text_chunk(text: str) -> dict:
    """构造 on_chat_model_stream 的正文 token 事件(Anthropic list 形状)。"""
    chunk = SimpleNamespace(content=[{"type": "text", "text": text, "index": 0}])
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def _tool_param_chunk(partial: str) -> dict:
    """构造 tool 参数流事件(input_json_delta,非正文)。"""
    chunk = SimpleNamespace(
        content=[{"partial_json": partial, "type": "input_json_delta", "index": 0}]
    )
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def _end_event(content) -> dict:
    return {"event": "on_chat_model_end", "data": {"output": AIMessage(content=content)}}


def _drive(r: PanelRenderer, ev: dict) -> str:
    """喂一个事件,捕获 console 输出。"""
    with r.console.capture() as cap:
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    return cap.get()


def _renderable_text(obj: object) -> str:
    """从被 print 的 renderable 提取可判定文本(Text.plain/Markdown.markup/Padding 递归)。"""
    plain = getattr(obj, "plain", None)
    if isinstance(plain, str):
        return plain
    markup = getattr(obj, "markup", None)
    if isinstance(markup, str):
        return markup
    renderable = getattr(obj, "renderable", None)
    if renderable is not None:
        return _renderable_text(renderable)
    return ""


class _PrintSpy:
    """spy console.print,收集全程被 print 的 renderable(= 进 scrollback 的内容)。

    v3:正文只在 on_chat_model_end 走 _render_ai 一次性 print。spinner 是 Live
    (不走 console.print)。用法:
        with _PrintSpy(r) as spy:
            <喂事件>
        spy.text()          # 所有被 print 的 renderable 文本拼接
        spy.answer_labels()  # "step N · answer" 出现次数(不翻倍应 <=1)
    """

    def __init__(self, r: PanelRenderer) -> None:
        self._r = r
        self.printed: list[object] = []
        self._orig = None

    def __enter__(self) -> "_PrintSpy":
        self._orig = self._r.console.print
        self._r.console.print = lambda *a, **k: self.printed.append(a[0] if a else None)  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        self._r.console.print = self._orig  # type: ignore[method-assign]

    def text(self) -> str:
        return "\n".join(_renderable_text(o) for o in self.printed)

    def answer_labels(self) -> int:
        return sum(1 for o in self.printed if "· answer" in _renderable_text(o))


# ---------------------------------------------------------------------------
# spinner 起 / 切 / 停
# ---------------------------------------------------------------------------

def test_model_start_starts_thinking_spinner():
    r = _make_renderer()
    ev = _start_event()
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._thinking_live is not None  # spinner 已起
    assert r._saw_answer_delta is False  # 还没正文 token
    r._stop_thinking()  # 收尾避免 Live 泄漏


def test_text_delta_switches_spinner_no_body_render():
    # v3:正文 token 不渲染正文,只把 spinner 切「生成中」(标记 _saw_answer_delta)
    r = _make_renderer()
    with _PrintSpy(r) as spy:
        for ev in (_start_event(), _text_chunk("你"), _text_chunk("好")):
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
    assert r._thinking_live is not None  # spinner 仍在(生成中)
    assert r._saw_answer_delta is True   # 已见正文 token
    # 正文没被渲染进 scrollback(spinner 是 Live 不走 print;正文等 end)
    assert "你" not in spy.text()
    assert "好" not in spy.text()
    r._stop_thinking()


def test_tool_param_stream_does_not_switch_spinner():
    # tool 参数流(input_json_delta)非正文,不应把 spinner 切生成中
    r = _make_renderer()
    for ev in (_start_event(), _tool_param_chunk('{"path": "p'), _tool_param_chunk('y"}')):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    assert r._saw_answer_delta is False  # 未见正文 token
    r._stop_thinking()


# ---------------------------------------------------------------------------
# 落定:停 spinner + _render_ai 完整 Markdown
# ---------------------------------------------------------------------------

def test_end_stops_spinner_and_renders_full_markdown():
    r = _make_renderer()
    with _PrintSpy(r) as spy:
        for ev in (_start_event(), _text_chunk("使用 "), _text_chunk("`uv`")):
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        step_before_end = r.step
        end_ev = _end_event("使用 `uv`")
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    assert r._thinking_live is None          # spinner 停
    assert r._saw_answer_delta is False      # 状态清空
    assert r.step == step_before_end + 1     # end +1(v3 无流式首块 +1,统一在 end)
    # 完整正文一次性 print,只一份(不翻倍)
    assert "使用" in spy.text()
    assert spy.answer_labels() == 1


def test_end_code_block_full_not_split():
    # 核心回归:代码块整块进 _render_ai(Markdown),不被拆碎(v2+flush 曾把代码块
    # 拦腰切成纯文本+Markdown 两半、__name__ 被当粗体)。v3 无 flush,整块渲染。
    r = _make_renderer()
    full = '解释:\n\n```python\nif __name__ == "__main__":\n    x = compute(1)\n```'
    with _PrintSpy(r) as spy:
        for ev in [_start_event()] + [_text_chunk(ch) for ch in full]:
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        end_ev = _end_event(full)
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    assert r._thinking_live is None
    # answer 定稿含完整代码(__name__ / compute(1) 都在,未被拆/当粗体)。
    # _render_ai 的 answer 是 _labeled_block(Markdown),Markdown 包在 Padding 内,
    # 用 _renderable_text 递归取(spy.text() 即全程递归拼接)。
    committed = spy.text()
    assert "__name__" in committed, f"代码不完整(被拆?): {committed!r}"
    assert "compute(1)" in committed
    # 只一份 answer(不翻倍)
    assert spy.answer_labels() == 1


def test_non_streamed_end_renders_ai():
    # 没 start/stream(fake LLM 直接 end)→ 走 _render_ai,step +1
    r = _make_renderer()
    before = r.step
    out = _drive(r, _end_event("直接回答"))
    assert r.step == before + 1
    assert "直接回答" in out
    assert r._thinking_live is None


def test_end_with_tool_call_renders_tool_line():
    # end 带 tool_call → _render_ai 出 ▸ tool_call 行(prose 若有也渲染)
    r = _make_renderer()
    msg = AIMessage(
        content="我来查一下",
        tool_calls=[{"name": "read_file", "args": {"path": "x/y.py"}, "id": "t1", "type": "tool_call"}],
    )
    end_ev = {"event": "on_chat_model_end", "data": {"output": msg}}
    for ev in (_start_event(), _text_chunk("我来查")):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    out = _drive(r, end_ev)
    assert "read_file" in out
    assert "▸" in out
    assert r._thinking_live is None


# ---------------------------------------------------------------------------
# 三处收尾:停 spinner
# ---------------------------------------------------------------------------

def test_task_write_stops_spinner():
    # 流式中来 task_write → spinner 停(互斥),task_live 起
    r = _make_renderer()
    for ev in (_start_event(), _text_chunk("思考")):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    assert r._thinking_live is not None
    tw = ToolMessage(content="- [ ] 任务A", tool_call_id="t1", name="task_write")
    tw_ev = {"event": "on_tool_end", "name": "task_write", "data": {"output": tw}}
    for renderable in r._dispatch(tw_ev):
        r._emit(tw_ev, renderable)
    assert r._thinking_live is None   # spinner 让位
    assert r._task_live is not None   # task_write Live 起


def test_finalize_stops_spinner():
    r = _make_renderer()
    ev = _start_event()
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._thinking_live is not None
    asyncio.run(r.finalize())
    assert r._thinking_live is None


def test_render_exception_stops_spinner():
    async def _boom_events():
        yield _start_event()
        raise RuntimeError("boom")

    r = _make_renderer()
    raised = False
    try:
        asyncio.run(r.render(_boom_events()))
    except RuntimeError:
        raised = True
    assert raised
    assert r._thinking_live is None


# ---------------------------------------------------------------------------
# 交错:stream → task_write → resume → end
# ---------------------------------------------------------------------------

def test_stream_taskwrite_resume_end_interleave():
    # 交错:start/stream → task_write 打断 → 再 start/stream → end。
    # 验:spinner 让位/重起正常;末段 end 出完整 answer;step 正常递增。
    r = _make_renderer()
    with _PrintSpy(r) as spy:
        for ev in (_start_event(), _text_chunk("先")):
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        assert r._thinking_live is not None
        # task_write 打断
        tw = ToolMessage(content="- [ ] A", tool_call_id="t1", name="task_write")
        tw_ev = {"event": "on_tool_end", "name": "task_write", "data": {"output": tw}}
        for renderable in r._dispatch(tw_ev):
            r._emit(tw_ev, renderable)
        assert r._thinking_live is None
        assert r._task_live is not None
        # resume:新 start/stream
        for ev in (_start_event(), _text_chunk("后")):
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        assert r._thinking_live is not None
        assert r._task_live is None  # 起 spinner 前 stop 了 task_live(单 Live 不变式)
        # end 落定
        end_ev = _end_event("最终答案")
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    assert r._thinking_live is None
    assert "最终答案" in spy.text()
    assert spy.answer_labels() == 1
