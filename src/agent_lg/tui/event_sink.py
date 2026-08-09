"""TuiEventSink：消费 astream_events dict → 驱动 Textual 会话区 widget。

（本文件 Task 1 只放 _extract_text_delta 纯函数；TuiEventSink 在 Task 3 加。）
"""

from __future__ import annotations

from langchain_core.messages import ToolMessage
from rich.markup import escape as _esc
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static
from textual.widgets.markdown import MarkdownStream

from agent_lg.tui.widgets import ToolCallLine


def _extract_text_delta(content: object, *, include_thinking: bool = False) -> str:
    """归一 chunk content（str | list[block dict]）→ 正文文本。

    默认只抽 type=='text' 的块；thinking / tool_use / input_json_delta 等非展示块跳过。
    include_thinking 参数保留（向后兼容 kwarg 签名），但 thinking 不再内联到返回值——
    streaming 路径下 thinking 以碎片 delta 到达，内联会产生一行一词的 blockquote 楼梯；
    正确做法是由调用方（_write_delta）单独缓冲，turn 结束后一次性作为独立 widget flush。
    逻辑等价 cli/render.py::_extract_text，复制到 tui 避免跨壳层 import（见 spec §2.4）。
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)  # 兜底
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


class TuiEventSink:
    """消费 astream_events dict → 驱动会话区 widget（tui 渲染契约）。

    全走 Textual widget（Markdown 流式 + Static 提示行），不碰 rich Console/Live。
    """

    def __init__(self, container: VerticalScroll) -> None:
        self._container = container
        self._stream: MarkdownStream | None = None
        self._current_md: Markdown | None = None
        # wrap_tool 双发去重：追踪外层 on_tool_start run_id。
        # 详见 _track_tool_start 注释。
        self._tool_start_run_ids: set[str] = set()   # 所有已见 on_tool_start run_id
        self._outer_tool_run_ids: set[str] = set()   # 外层（非嵌套）on_tool_start run_id
        self._debug: bool = False
        # debug 模式 thinking 缓冲：按 delta 累积原始 thinking 文本，
        # on_chat_model_end 时一次性作为独立 Markdown widget flush（避免流式碎片 blockquote）。
        self._thinking_buf: list[str] = []

    def set_debug(self, on: bool) -> None:
        """切换 debug：开时 thinking 块内联 + 工具行显完整 args。"""
        self._debug = on

    async def handle(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "on_chat_model_start":
            self._thinking_buf.clear()
            self._reset_tool_dedup()
            await self._start_stream()
        elif kind == "on_chat_model_stream":
            await self._write_delta(event)
        elif kind == "on_chat_model_end":
            await self._stop_stream()
            await self._flush_thinking()
        elif kind == "on_tool_start":
            self._track_tool_start(event)
        elif kind == "on_tool_end":
            await self._mount_tool_line(event)
        elif kind == "on_cancelled":
            await self._stop_stream()
            self._thinking_buf.clear()
            await self._mount_notice("[yellow]⋯ 已取消[/yellow]")
        elif kind == "on_recursion_limit":
            await self._stop_stream()
            self._thinking_buf.clear()
            content = str(event.get("data", {}).get("content", "已达最大推理步数，本轮中止。"))
            # content 是动态 graph 消息，可能含 [ ] 等 rich markup 元字符 → escape
            # （装饰 [red] 保留，插入内容 escape，对齐 ToolCallLine 模式）。
            await self._mount_notice(f"[red]{_esc(content)}[/red]")
        # 其他 event 忽略

    async def close_stream(self) -> None:
        """幂等：停止任何开着的 MarkdownStream 并清理状态。

        前端(AgentTuiApp._run_turn finally)拥有此调用，确保无论正常结束、
        异常还是 worker.cancel() 硬中断，都不会留下后台任务泄漏。
        _stop_stream 本身已幂等（已 None 则 no-op），此方法是其公开入口。
        """
        await self._stop_stream()

    # ------------------------------------------------------------------
    # wrap_tool 双发去重：on_tool_start 跟踪
    # ------------------------------------------------------------------

    def _reset_tool_dedup(self) -> None:
        """新一轮 LLM call 开始时清空去重状态（同一 turn 内多次工具调用需各自独立跟踪）。"""
        self._tool_start_run_ids = set()
        self._outer_tool_run_ids = set()

    def _track_tool_start(self, event: dict) -> None:
        """记录 on_tool_start，区分外层（wrap 层）与内层（原始工具层）run_id。

        wrap_tool._runner 内调 t.ainvoke 产生第 2 个 on_tool_start（内层），
        其 parent_ids 的最后一项是外层 on_tool_start 的 run_id。
        利用此关系：
          - 若当前 on_tool_start 的 parent_ids[-1] 已在 _tool_start_run_ids 中
            → 说明它嵌套在某个已见的工具 run 下面 → 内层，不记为外层。
          - 否则 → 外层（无论是 plain tool 还是 InjectedToolCallId 工具），记入
            _outer_tool_run_ids。

        此规则对以下场景均正确：
          - read_file / write_file 等普通工具（内层 output=str，外层 output=ToolMessage）
          - spawn_subagent 等 InjectedToolCallId 工具（内外层 output 均为 ToolMessage）
          - 同一 turn 内同名工具被调用多次（每次有独立的外层 run_id）

        参见 mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md。
        """
        run_id: str = event.get("run_id", "")
        parent_ids: list[str] = list(event.get("parent_ids") or [])
        # 先记录此 run_id 为"已见"
        self._tool_start_run_ids.add(run_id)
        # 判断：若直接父节点 (parent_ids[-1]) 是已见的某个工具 run → 内层
        if parent_ids and parent_ids[-1] in self._tool_start_run_ids:
            return  # 内层，不加入 outer set
        self._outer_tool_run_ids.add(run_id)

    # ------------------------------------------------------------------

    async def _start_stream(self) -> None:
        # 防御：若上一个流未正常关闭（on_chat_model_end 丢失），先停掉它。
        if self._stream is not None:
            await self._stop_stream()
        md = Markdown()
        await self._container.mount(md)
        self._container.anchor()  # 自动贴底
        self._current_md = md
        self._stream = Markdown.get_stream(md)

    async def _write_delta(self, event: dict) -> None:
        chunk = event.get("data", {}).get("chunk")
        content = getattr(chunk, "content", "") if chunk is not None else ""
        delta = _extract_text_delta(content)
        if delta and self._stream is not None:
            await self._stream.write(delta)
        # debug 模式：额外缓冲 thinking 文本（原始，不加前缀）；
        # 流式 thinking 以碎片 delta 到达，不可内联——turn 结束统一 flush。
        if self._debug and isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "thinking":
                    think = block.get("thinking", "")
                    if think:
                        self._thinking_buf.append(think)

    async def _stop_stream(self) -> None:
        if self._stream is not None:
            await self._stream.stop()
        self._stream = None
        self._current_md = None

    async def _flush_thinking(self) -> None:
        """debug モード：turn 終了時に thinking バッファを独立した Markdown widget として mount。

        streaming 路径下 thinking 以碎片 delta 到达；逐 delta 加 blockquote 前缀会产生
        一行一词的 blockquote 楼梯。此方法在 on_chat_model_end 时将整个 turn 累积的
        thinking 文本拼接为完整段落，再统一格式化为 Markdown blockquote，作为独立 widget
        挂载——答案 MarkdownStream 保持纯文本，thinking 是分离的有标签块。
        """
        if not self._debug or not self._thinking_buf:
            self._thinking_buf.clear()
            return
        full = "".join(self._thinking_buf)
        self._thinking_buf.clear()
        # Format as Markdown blockquote (one cohesive block, not per-delta fragments)
        quoted = "\n".join(f"> {line}" for line in full.splitlines())
        thinking_md = f"*— thinking —*\n\n{quoted}\n"
        thinking_widget = Markdown(thinking_md)
        await self._container.mount(thinking_widget)
        self._container.anchor()

    async def _mount_tool_line(self, event: dict) -> None:
        """只对外层 on_tool_end 挂 ToolCallLine（去重 wrap_tool 双发）。

        外层判断：event 的 run_id 在 _outer_tool_run_ids 中（由 _track_tool_start 记录）。
        没有 on_tool_start 记录（如直接用手写事件 dict 的单测）的兜底：若
        _outer_tool_run_ids 为空，退回 output 类型判断（output 为 ToolMessage 则渲染）
        —— 保证向后兼容。

        summary 从 output.content 提取（外层 output 总为 ToolMessage）；若 output
        非 ToolMessage 则 str(output) 兜底，不崩溃。
        """
        run_id: str = event.get("run_id", "")
        # 主路径：依赖 on_tool_start 追踪
        if self._outer_tool_run_ids:
            if run_id not in self._outer_tool_run_ids:
                return  # 内层事件，丢弃
        else:
            # 兜底路径（无 on_tool_start 记录，如纯手写测试事件）：
            # 用 output 类型判断——output 非 ToolMessage 则是内层 str 事件。
            output_fallback = event.get("data", {}).get("output")
            if not isinstance(output_fallback, ToolMessage):
                return

        name = str(event.get("name", "tool"))
        output = event.get("data", {}).get("output")
        summary = ""
        if isinstance(output, ToolMessage):
            raw = output.content
            if isinstance(raw, str):
                summary = raw.replace("\n", " ") if self._debug else raw.replace("\n", " ")[:80]
        elif output is not None:
            summary = str(output).replace("\n", " ") if self._debug else str(output).replace("\n", " ")[:80]
        await self._container.mount(ToolCallLine(name, summary))
        self._container.anchor()

    async def _mount_notice(self, markup: str) -> None:
        await self._container.mount(Static(markup))
        self._container.anchor()
