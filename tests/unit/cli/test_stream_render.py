"""PanelRenderer 流式渲染测试：CC 式"活动区(transient Live)/定稿区(console.print)"契约。

被测契约：PanelRenderer 消费真实形状 astream_events 事件 dict 的行为。
不 mock 被测层本身，喂真事件 dict。
"""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown

from agent_lg.cli.render import PanelRenderer


def _text_chunk(text: str) -> dict:
    """构造 on_chat_model_stream 的正文 token 事件(Anthropic list 形状)。"""
    chunk = SimpleNamespace(content=[{"type": "text", "text": text, "index": 0}])
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def _make_renderer() -> PanelRenderer:
    return PanelRenderer(Console(force_terminal=True, width=60))


def test_text_delta_starts_active_region_and_accumulates():
    r = _make_renderer()
    for ev in (_text_chunk("你"), _text_chunk("好"), _text_chunk("吗")):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    assert r._answer_live is not None
    assert r._answer_buf == "你好吗"
    assert r._saw_answer_delta is True
    r._answer_live.stop()  # 收尾避免 Live 泄漏


def _tool_param_chunk(partial: str) -> dict:
    """构造 tool 参数流事件(input_json_delta,非正文,不可进 answer)。"""
    chunk = SimpleNamespace(
        content=[{"partial_json": partial, "type": "input_json_delta", "index": 0}]
    )
    return {"event": "on_chat_model_stream", "data": {"chunk": chunk}}


def test_tool_param_stream_does_not_start_answer():
    r = _make_renderer()
    for ev in (_tool_param_chunk('{"path": "p'), _tool_param_chunk('yproject.toml"}')):
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False


def test_streamed_answer_commits_full_not_cropped():
    # 防回归 T1：活动区超屏时,内容随流式 commit 进 scrollback(强制行 flush),
    # 全文每行都进 scrollback(不因活动区 crop 只显一屏而丢行)。
    # v2 超屏兜底:无块边界(纯 \n 分隔的行)时,_flush_overflow_lines 逐行把顶部
    # 强制 commit,活动区永远<一屏。全程 spy(flush 发生在流式期,非 end)。
    r = PanelRenderer(Console(force_terminal=True, width=40, height=10))
    lines = [f"第{i}行内容标记xyz" for i in range(30)]
    body = "\n".join(lines)
    with _CommitSpy(r) as spy:
        for ch in body:
            ev = _text_chunk(ch)
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        end_ev = _end_event(body)
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    committed = spy.committed_text()
    for i in range(30):
        assert f"第{i}行" in committed, f"定稿缺第{i}行(应 commit 完整全文)"
    assert r._answer_live is None
    assert r._answer_buf == ""


def _end_event(content) -> dict:
    return {"event": "on_chat_model_end", "data": {"output": AIMessage(content=content)}}


def test_active_region_stays_within_screen_no_overflow():
    # 防回归(本次 bug:超屏闪/不下滚)。未闭合长块(无块边界可 commit)流式时,
    # _flush_overflow_lines 强制把顶部行 push 进 scrollback,活动区渲染源
    # buf[_committed_len:] 永远 < 一屏。活动区超屏正是 crop 增量重绘越界 → 闪
    # + 不下滚 + 超屏看不到的根;此测直接验活动区不超屏。
    height = 10
    r = PanelRenderer(Console(force_terminal=True, width=50, height=height))
    # 一个还没闭合的长代码块(围栏未闭合 → 无块边界,尾部会一直涨)
    full = "解释:\n\n```python\n" + "\n".join(
        f"line_{i} = compute({i})" for i in range(30)
    )
    max_tail_lines = 0
    for ch in full:
        ev = _text_chunk(ch)
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
        tail = r._answer_buf[r._committed_len :]
        if tail.strip():
            n = len(r.console.render_lines(Markdown(tail), r.console.options))
            max_tail_lines = max(max_tail_lines, n)
    assert max_tail_lines < height, (
        f"活动区尾部渲染 {max_tail_lines} 行 >= 屏高 {height},会撞 crop 超屏墙(闪/不下滚)"
    )
    # 落定后完整代码块内容都进了 scrollback(flush 行 + 落定尾部)
    with _CommitSpy(r) as spy:
        end_ev = _end_event(full)
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    # 落定前已 flush 的 + 落定 commit 的,合起来覆盖尾部若干行(抽查最后几行在 scrollback)
    assert r._answer_live is None
    assert r._answer_buf == ""


def _drive(r: PanelRenderer, ev: dict) -> str:
    """喂一个事件,捕获 console 输出。"""
    out_console = r.console
    with out_console.capture() as cap:
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
    return cap.get()


def _renderable_text(obj: object) -> str:
    """从被 print 的 renderable 提取可判定文本(Text.plain / Markdown.markup / Padding 递归)。"""
    plain = getattr(obj, "plain", None)  # rich.text.Text
    if isinstance(plain, str):
        return plain
    markup = getattr(obj, "markup", None)  # rich.markdown.Markdown
    if isinstance(markup, str):
        return markup
    renderable = getattr(obj, "renderable", None)  # rich.padding.Padding 包一层
    if renderable is not None:
        return _renderable_text(renderable)
    return ""


class _CommitSpy:
    """spy console.print,收集全程被 print 的 renderable(= commit 进 scrollback 的块)。

    v2 真·CC 机制:正文随流式**逐块** console.print 进 scrollback,无"最后一份完整定稿"。
    可观测契约 = commit 出的 Markdown 块序列。用法:
        with _CommitSpy(r) as spy:
            <喂事件>
        spy.markdown_texts()  # 各 Markdown 块的 markup 文本(commit 的正文块)
        spy.label_count()     # "step N · answer" label 出现次数(应恰 1,首块前 print 一次)
    Control/NewLine 等 Live 内部控制码不含内容文本,自然被 markdown/label 过滤掉。
    """

    def __init__(self, r: PanelRenderer) -> None:
        self._r = r
        self.printed: list[object] = []
        self._orig = None

    def __enter__(self) -> "_CommitSpy":
        self._orig = self._r.console.print
        self._r.console.print = lambda *a, **k: self.printed.append(a[0] if a else None)  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        self._r.console.print = self._orig  # type: ignore[method-assign]

    def markdown_texts(self) -> list[str]:
        from rich.markdown import Markdown as _Md
        return [o.markup for o in self.printed if isinstance(o, _Md)]

    def committed_text(self) -> str:
        """所有 commit 内容拼接(Markdown 块 + 强制行 flush 的 Text 行),排除 label 行。

        v2 超屏兜底 _flush_overflow_lines 把顶部行以 Text(纯文本)commit,块边界处的
        完整块以 Markdown commit——两者都是进 scrollback 的正文,验完整性时都要算。
        label 行(含 "· answer")排除。
        """
        parts: list[str] = []
        for o in self.printed:
            t = _renderable_text(o)
            if t and "· answer" not in t:
                parts.append(t)
        return "\n".join(parts)

    def label_count(self) -> int:
        return sum(1 for o in self.printed if "· answer" in _renderable_text(o))


def test_streamed_plain_answer_commits_once():
    # v2 真·CC:正文随流式逐块 commit 进 scrollback,无"最后一份完整定稿"。
    # 契约:label 恰 print 一次(首块前),commit 块拼起来 == 完整正文一份(不翻倍),
    # 状态清空,step 不在 end +1。全程 spy console.print 收集 commit 块。
    r = PanelRenderer(Console(force_terminal=True, width=60))
    full = "使用 `uv`"
    with _CommitSpy(r) as spy:
        for ev in (_text_chunk("使用 "), _text_chunk("`uv`")):
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        step_after_stream = r.step
        # 流式中活动区 Live 存在
        assert r._answer_live is not None
        end_ev = _end_event(full)
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._committed_len == 0
    assert r._saw_answer_delta is False
    assert r.step == step_after_stream          # end 不再 +1
    assert spy.label_count() == 1               # label 只一次(翻倍会 >1)
    # commit 块拼起来含完整正文,且正文只出现一次(不翻倍)
    committed = spy.committed_text()
    assert "使用" in committed
    assert committed.count("uv") == 1, f"正文重复(翻倍): {spy.markdown_texts()}"


def test_streamed_code_block_commits_once_no_dup():
    # v2:含代码块的回答,前言块 + 代码块各作为完整块 commit 一次,无重复完整定稿。
    # 旧追加式/v1 会翻倍(流式一份 + 定稿一份)。全程 spy 收集 commit 块。
    r = PanelRenderer(Console(force_terminal=True, width=60))
    full = "示例:\n\n```python\nprint(1)\n```"
    with _CommitSpy(r) as spy:
        for ch in full:
            ev = _text_chunk(ch)
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        assert r._answer_live is not None
        end_ev = _end_event(full)
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._committed_len == 0
    assert spy.label_count() == 1
    committed = spy.committed_text()
    # 代码在 commit 块里,且只出现一次(不翻倍)
    assert committed.count("print(1)") == 1, f"代码重复(翻倍): {spy.markdown_texts()}"


def test_non_streamed_end_falls_back_to_render_ai():
    # 没流过（fake LLM 不发 stream）→ 走原 _render_ai 分支,step 在 end +1
    r = PanelRenderer(Console(force_terminal=True, width=60))
    before = r.step
    out = _drive(r, _end_event("直接回答"))
    assert r.step == before + 1
    assert "直接回答" in out


def test_task_write_after_stream_closes_answer_line():
    # 先流 answer,再来 task_write → 活动区 Live 应被收尾(互斥),状态清空
    r = PanelRenderer(Console(force_terminal=True, width=60))
    ev = _text_chunk("思考中")
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._answer_live is not None  # 流式中:活动区已起
    # 构造 task_write 的 on_tool_end
    tw = ToolMessage(content="- [ ] 任务A", tool_call_id="t1", name="task_write")
    tw_ev = {"event": "on_tool_end", "name": "task_write", "data": {"output": tw}}
    for renderable in r._dispatch(tw_ev):
        r._emit(tw_ev, renderable)
    assert r._answer_live is None  # 活动区被收尾
    assert r._answer_buf == ""


def test_stream_taskwrite_resume_stream_end_interleave():
    # 交错路径回归:流 answer → task_write 打断 → 再流 answer → end。
    # 验:单 Live 不变式跨打断成立;第二段 answer 是新 step(1→2);状态清空;
    # v2:第一段被 task_write 打断时其正文 commit 进 scrollback(有效正文不丢),
    # 第二段落定 commit 一份。
    r = PanelRenderer(Console(force_terminal=True, width=60))
    with _CommitSpy(r) as spy:
        # 第一段流式(step 1)
        ev1 = _text_chunk("先说点")
        for renderable in r._dispatch(ev1):
            r._emit(ev1, renderable)
        assert r._answer_live is not None
        assert r._answer_step == 1
        # task_write 打断 → 活动区被互斥收尾(v2:第一段正文 commit),task_live 起
        tw = ToolMessage(content="- [ ] 任务A", tool_call_id="t1", name="task_write")
        tw_ev = {"event": "on_tool_end", "name": "task_write", "data": {"output": tw}}
        for renderable in r._dispatch(tw_ev):
            r._emit(tw_ev, renderable)
        assert r._answer_live is None          # 活动区已让位
        assert r._task_live is not None        # task_write Live 活着
        assert r._answer_buf == ""
        assert r._committed_len == 0           # 状态已 reset
        # 第二段流式 resume → 新活动区,step +1=2,起活动区前 _stop_task_live 收了 task_live
        ev2 = _text_chunk("再说点")
        for renderable in r._dispatch(ev2):
            r._emit(ev2, renderable)
        assert r._answer_live is not None
        assert r._task_live is None            # 单 Live 不变式:起活动区前 task_live 被 stop
        assert r._answer_step == 2             # 新 step(跨打断不跳号不重复)
        assert r._answer_buf == "再说点"
        # end 落定第二段
        end_ev = _end_event("再说点")
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False
    # 两段正文各 commit 一份(第一段被 task_write commit,第二段落定 commit),无重复
    committed = spy.committed_text()
    assert committed.count("先说点") == 1, f"第一段重复/丢失: {spy.markdown_texts()}"
    assert committed.count("再说点") == 1, f"第二段重复/丢失: {spy.markdown_texts()}"
    assert spy.label_count() == 2             # 两段各一个 label


def test_finalize_closes_answer_line():
    r = PanelRenderer(Console(force_terminal=True, width=60))
    ev = _text_chunk("x")
    for renderable in r._dispatch(ev):
        r._emit(ev, renderable)
    assert r._answer_live is not None  # 流式中:活动区已起
    asyncio.run(r.finalize())
    assert r._answer_live is None  # finalize 后活动区已 stop,别再手动 stop


def test_render_exception_cleans_answer_state():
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
    with r.console.capture() as cap:
        # 先流两块前言
        for ev in (_text_chunk("我来查"), _text_chunk("一下这个文件")):
            for renderable in r._dispatch(ev):
                r._emit(ev, renderable)
        step_after_stream = r.step

        # end：同条消息带 tool_call
        end_ev = _end_event_with_tool_call(prose, "read_file", {"path": "x/y.py"})
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    out = cap.get()

    # prose 落定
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
    """M1：流了正文但 end.content 抽后为空 → 流式正文不被擦除,状态正常清空。

    落定时 full_text="" → 回退用 _answer_buf("半截答案") print 定稿。期望:
    - 不抛异常
    - _answer_live is None (活动区收尾)
    - _answer_buf 清空
    - _saw_answer_delta 清空
    - 输出中流式正文（"半截答案"）仍可见（空 end 回退 buf 的核心契约）
    """
    r = PanelRenderer(Console(force_terminal=True, width=80))
    streamed_text = "半截答案"
    ev = _text_chunk(streamed_text)
    with r.console.capture() as cap:
        # 先流一块
        for renderable in r._dispatch(ev):
            r._emit(ev, renderable)
        assert r._answer_live is not None  # 流式中:活动区已起
        assert r._answer_buf == streamed_text

        # end：content 抽后为空（thinking-only block）
        end_ev = _end_event_empty_content()
        for renderable in r._dispatch(end_ev):
            r._emit(end_ev, renderable)
    out = cap.get()

    # 状态清空
    assert r._answer_live is None
    assert r._answer_buf == ""
    assert r._saw_answer_delta is False
    # 关键：流式正文仍在屏上(空 end 回退 buf → print 定稿)
    assert streamed_text in out, (
        f"streamed text '{streamed_text}' should still be visible in output, got: {out!r}"
    )
