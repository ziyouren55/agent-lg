"""astream_events dict → SSE 语义帧（PanelRenderer 姊妹实现）。

翻译逻辑与 cli/render.py::PanelRenderer._dispatch 高度平行（render.py:264-322
+ _render_ai render.py:541-583）。差异：
- CLI 渲染成 Rich Panel；web 渲染成 frames.py 的 pydantic 帧。
- web 额外消费 on_chat_model_stream 产 answer_delta（CLI 未用此事件）。

有状态：seq 自增计数、answer_delta/end 去重标记。subagent 帧翻译见本模块
Task 5 补的分支（方式 D 去重 + inner 提取）。
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, ToolMessage

from agent_lg.web.frames import (
    AnswerDeltaFrame,
    AnswerEndFrame,
    CancelledFrame,
    CompactFrame,
    ExtensionGrantedFrame,
    Frame,
    PermissionAskedFrame,
    RecursionLimitFrame,
    SubagentFrame,
    ThinkingFrame,
    ToolCallFrame,
    ToolResultFrame,
)

# thinking 折叠阈值，与 render.py THINKING_FOLD_MAX_CHARS 对齐
_THINKING_FOLD_MAX_CHARS = 300


def _extract_text(content: object) -> str:
    """把 AIMessage/ToolMessage.content 抽成纯文本。

    语义与 render.py::_extract_text 一致：content 可能是 str 或
    list[block dict]（Anthropic extended-thinking 形态）。
    <review gate：若此处逐字照抄 render.py:27，reviewer 决定是否抽公共模块>
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content) if content else ""


def _format_tool_call_summary(name: str, args: dict[str, object]) -> str:
    """tool_call 单行摘要。语义参照 render.py::_format_tool_call_summary。
    <review gate：同上>
    """
    if not args:
        return f"{name}()"
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{name}({arg_str})"


class SseTranslator:
    """有状态翻译器。每会话一个实例。"""

    def __init__(self, session_id: str) -> None:
        self._session_id = session_id
        self._seq = 0
        self._saw_delta = False

    def _next(self, frame_cls: type[Frame], **payload: object) -> Frame:
        frame = frame_cls(session_id=self._session_id, seq=self._seq, **payload)
        self._seq += 1
        return frame

    def translate(self, event: dict) -> list[Frame]:
        # subagent 内部事件（方式 D metadata 标记）：已在 _render_subagent 实现，
        # 但内层 astream_events 事件（由 subagent 自身发出）仍过滤，只取顶层封装的 on_custom_event subagent_event。
        metadata = event.get("metadata", {}) or {}
        if metadata.get("agent_lg_subagent"):
            return []

        kind = event.get("event")
        if kind == "on_chat_model_stream":
            chunk = event.get("data", {}).get("chunk")
            text = _extract_text(getattr(chunk, "content", "")) if chunk is not None else ""
            if text:
                self._saw_delta = True
                return [self._next(AnswerDeltaFrame, text=text)]
            return []
        if kind == "on_chat_model_end":
            output = event.get("data", {}).get("output")
            if not isinstance(output, AIMessage):
                return []
            return self._render_ai(output)
        if kind == "on_tool_end":
            output = event.get("data", {}).get("output")
            if not isinstance(output, ToolMessage):
                return []
            name = event.get("name") or getattr(output, "name", "") or ""
            return [self._next(
                ToolResultFrame,
                tool_call_id=getattr(output, "tool_call_id", "") or "",
                name=name,
                content=_extract_text(output.content),
                status=getattr(output, "status", "") or "ok",
            )]
        if kind == "on_extension_granted":
            data = event.get("data", {}) or {}
            return [self._next(
                ExtensionGrantedFrame,
                grant_no=int(data.get("grant_no", 0)),
                grants_total=int(data.get("grants_total", 0)),
                new_limit=int(data.get("new_limit", 0)),
                step=int(data.get("step", 0)),
                hard_ceiling=int(data.get("hard_ceiling", 0)),
            )]
        if kind == "on_recursion_limit":
            data = event.get("data", {}) or {}
            return [self._next(
                RecursionLimitFrame,
                content=str(data.get("content", "")),
                reason=str(data.get("reason", "")),
                step=int(data.get("step", 0)),
            )]
        if kind == "on_cancelled":
            data = event.get("data", {}) or {}
            return [self._next(CancelledFrame, reason=str(data.get("reason", "")))]
        if kind == "on_chain_end" and event.get("name") == "compact":
            data = event.get("data", {}) or {}
            output = data.get("output", {})
            if not isinstance(output, dict):
                return []
            events = output.get("compact_events") or []
            if not events:
                return []
            latest = events[-1]
            return [self._next(
                CompactFrame,
                tokens_before=int(latest.get("tokens_before", 0)),
                tokens_after=int(latest.get("tokens_after", 0)),
                noop=bool(latest.get("noop", False)),
                breaker_tripped=bool(latest.get("breaker_tripped", False)),
            )]
        if kind == "on_custom_event" and event.get("name") == "permission_asked":
            data = event.get("data", {}) or {}
            return [self._next(
                PermissionAskedFrame,
                request_id=str(data.get("request_id", "")),
                tool_name=str(data.get("tool_name", "")),
                args_summary=str(data.get("args_summary", "")),
                reason=str(data.get("reason", "")),
                options=list(data.get("options", []) or []),
            )]
        if kind == "on_custom_event" and event.get("name") == "subagent_event":
            return self._render_subagent(event)
        return []

    def _render_ai(self, msg: AIMessage) -> list[Frame]:
        frames: list[Frame] = []
        text = _extract_text(msg.content)
        has_content = bool(text)
        has_tool_calls = bool(msg.tool_calls)

        if has_content and has_tool_calls:
            n_chars = len(text)
            if n_chars > _THINKING_FOLD_MAX_CHARS:
                frames.append(self._next(ThinkingFrame, text=text, n_chars=n_chars))
            else:
                frames.append(self._next(ThinkingFrame, text=None, n_chars=n_chars))
        if has_tool_calls:
            for tc in msg.tool_calls:
                name = tc.get("name", "?")
                frames.append(self._next(
                    ToolCallFrame,
                    tool_call_id=tc.get("id", "") or "",
                    name=name,
                    summary=_format_tool_call_summary(name, tc.get("args", {}) or {}),
                ))
        elif has_content:
            frames.append(self._next(AnswerEndFrame, markdown=text))
            self._saw_delta = False
        return frames

    def _render_subagent(self, event: dict) -> list[Frame]:
        """subagent_event 通路 A → SubagentFrame（对齐 render.py:344-403）。

        坑2：inner 的 data.inner 是整个原始 event dict（含 LangChain 对象）。
        只抽标量展示字段（on_tool_start 的 name），绝不把 inner 原样塞进帧。
        """
        data = event.get("data", {}) or {}
        phase = data.get("phase")
        agent_name = str(data.get("agent_name", "?"))
        task_id = str(data.get("task_id", "?"))
        parent = data.get("parent_tool_call_id")
        parent_tool_call_id = str(parent) if parent is not None else None

        if phase == "start":
            return [self._next(
                SubagentFrame, phase="start", agent_name=agent_name,
                task_id=task_id, parent_tool_call_id=parent_tool_call_id,
            )]
        if phase == "end":
            return [self._next(
                SubagentFrame, phase="end", agent_name=agent_name,
                task_id=task_id, parent_tool_call_id=parent_tool_call_id,
                steps=int(data.get("steps", 0)),
                tool_calls=int(data.get("tool_calls", 0)),
                duration=float(data.get("duration_sec", 0.0)),
            )]
        if phase == "inner":
            inner = data.get("inner", {}) or {}
            if inner.get("event") == "on_tool_start":
                return [self._next(
                    SubagentFrame, phase="inner", agent_name=agent_name,
                    task_id=task_id, parent_tool_call_id=parent_tool_call_id,
                    tool_name=str(inner.get("name", "?")),
                )]
            return []  # 其他 inner event（对齐 render.py:398-400）
        return []  # 未知 phase 向前兼容

    def flush_answer(self) -> list[Frame]:
        """driver 在 done 前调；一版 answer_end 已定稿，通常返空。预留兜底。"""
        return []
