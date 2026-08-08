"""TuiEventSink：消费 astream_events dict → 驱动 Textual 会话区 widget。

（本文件 Task 1 只放 _extract_text_delta 纯函数；TuiEventSink 在 Task 3 加。）
"""

from __future__ import annotations

from langchain_core.messages import ToolMessage
from textual.containers import VerticalScroll
from textual.widgets import Markdown, Static
from textual.widgets.markdown import MarkdownStream

from agent_lg.tui.widgets import ToolCallLine


def _extract_text_delta(content: object) -> str:
    """归一 chunk content（str | list[block dict]）→ 正文文本。

    只抽 type=='text' 的块；thinking / tool_use / input_json_delta 等非展示块跳过。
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

    async def handle(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "on_chat_model_start":
            await self._start_stream()
        elif kind == "on_chat_model_stream":
            await self._write_delta(event)
        elif kind == "on_chat_model_end":
            await self._stop_stream()
        elif kind == "on_tool_end":
            await self._mount_tool_line(event)
        elif kind == "on_cancelled":
            await self._stop_stream()
            await self._mount_notice("[yellow]⋯ 已取消[/yellow]")
        elif kind == "on_recursion_limit":
            await self._stop_stream()
            content = str(event.get("data", {}).get("content", "已达最大推理步数，本轮中止。"))
            await self._mount_notice(f"[red]{content}[/red]")
        # 其他 event 忽略

    async def close_stream(self) -> None:
        """幂等：停止任何开着的 MarkdownStream 并清理状态。

        前端(AgentTuiApp._run_turn finally)拥有此调用，确保无论正常结束、
        异常还是 worker.cancel() 硬中断，都不会留下后台任务泄漏。
        _stop_stream 本身已幂等（已 None 则 no-op），此方法是其公开入口。
        """
        await self._stop_stream()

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

    async def _stop_stream(self) -> None:
        if self._stream is not None:
            await self._stream.stop()
        self._stream = None
        self._current_md = None

    async def _mount_tool_line(self, event: dict) -> None:
        # wrap_tool._runner 调内层 t.ainvoke 时会产生第 2 个 on_tool_end，
        # 其 output 是原始工具返回的 str，而非 ToolMessage（无 tool_call_id）。
        # 只处理 output 为 ToolMessage 的外层事件（对应真实逻辑工具调用），
        # 丢弃内层事件——这是消除双发双显的结构性辨别键。
        # 参见 mydocs/problems/2026-07-09-wrap-tool-double-emit-in-subagent.md。
        output = event.get("data", {}).get("output")
        if not isinstance(output, ToolMessage):
            return
        name = str(event.get("name", "tool"))
        summary = ""
        raw = output.content
        if isinstance(raw, str):
            summary = raw.replace("\n", " ")[:80]
        await self._container.mount(ToolCallLine(name, summary))
        self._container.anchor()

    async def _mount_notice(self, markup: str) -> None:
        await self._container.mount(Static(markup))
        self._container.anchor()
