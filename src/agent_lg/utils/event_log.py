"""运行日志 sink：把 astream_events 流 tee 到按启动时间命名的文本文件。

每次应用启动创建一个新文件（session_YYYYMMDD_HHMMSS_mmm.log），
最多保留 max_files 个，超出时自动删除最旧的。

格式（每行）：
    HH:MM:SS.mmm [event_type  ] name

    完整内容（多行缩进，视事件类型而定）

事件记录策略：
- on_chat_model_start  : 记录 message 数量 + 每条 message 的角色和内容前 500 字
- on_chat_model_end    : 记录 token 数、finish_reason、output content 前 500 字
- on_tool_start        : 记录完整 input（截至 2000 字）
- on_tool_end          : 记录完整 output content（截至 2000 字）
- on_chain_start/end   : 仅标题行（太频繁，不展开内容）
- on_recursion_limit   : 记录友好文案
- on_chain_stream / on_chat_model_stream : 跳过（太啰嗦）
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_MAX_TOOL_CHARS = 2000
_MAX_LLM_CONTENT_CHARS = 500
_MAX_MSG_CONTENT_CHARS = 500


def open_session(
    log_dir: str = "logs",
    *,
    enabled: bool = True,
    max_files: int = 20,
) -> "EventLogSink":
    """应用启动时调一次，创建本次 session 的 sink。

    同时清理超出 max_files 的旧文件（按文件名字典序，最旧的先删）。
    """
    return EventLogSink(log_dir=log_dir, enabled=enabled, max_files=max_files)


class EventLogSink:
    """把事件写到 log_dir/session_YYYYMMDD_HHMMSS_mmm.log。

    每个实例对应一次应用启动。通过 open_session() 工厂创建。
    log_enabled=False 时所有方法变 no-op，不创建文件。
    """

    def __init__(
        self,
        log_dir: str = "logs",
        *,
        enabled: bool = True,
        max_files: int = 20,
    ) -> None:
        self._enabled = enabled
        if not enabled:
            self._file = None
            return

        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)

        # 清理旧文件：保留最新 (max_files - 1) 个，给本次留一个槽位
        _rotate(path, max_files=max_files)

        now = datetime.now()
        ts = now.strftime("%Y%m%d_%H%M%S_") + f"{now.microsecond // 1000:03d}"
        self._file = open(path / f"session_{ts}.log", "w", encoding="utf-8")  # noqa: SIM115
        self._file.write(f"=== session start {now.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} ===\n")
        self._file.flush()

    def turn_start(self, user_input: str = "") -> None:
        if not self._enabled or self._file is None:
            return
        ts = _now()
        snippet = user_input[:80].replace("\n", " ")
        self._file.write(f"\n{'─' * 72}\n")
        self._file.write(f"{ts} [turn start  ] {snippet!r}\n")
        self._file.write(f"{'─' * 72}\n")
        self._file.flush()

    def write(self, event: dict[str, Any]) -> None:
        if not self._enabled or self._file is None:
            return
        lines = _format_event(event)
        if lines:
            self._file.write(lines + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            ts = _now()
            self._file.write(f"\n=== session end {ts} ===\n")
            self._file.close()
            self._file = None


# ---------------------------------------------------------------------------
# File rotation
# ---------------------------------------------------------------------------

def _rotate(log_dir: Path, max_files: int) -> None:
    """删除超出 (max_files - 1) 的最旧 session_*.log 文件。"""
    existing = sorted(log_dir.glob("session_*.log"))  # 字典序 = 时间序
    to_delete = existing[: max(0, len(existing) - (max_files - 1))]
    for f in to_delete:
        try:
            f.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(tz=timezone.utc).astimezone().strftime("%H:%M:%S.%f")[:-3]


_SKIP_EVENTS = {
    "on_chain_stream",
    "on_chat_model_stream",
    "on_retriever_stream",
}

_SHORT_KIND: dict[str, str] = {
    "on_chain_start": "chain_start",
    "on_chain_end": "chain_end",
    "on_chat_model_start": "llm_start",
    "on_chat_model_end": "llm_end",
    "on_tool_start": "tool_start",
    "on_tool_end": "tool_end",
    "on_recursion_limit": "recursion!",
}


def _format_event(event: dict[str, Any]) -> str:
    kind: str = event.get("event", "")
    if kind in _SKIP_EVENTS:
        return ""

    name: str = event.get("name", "")
    data: dict[str, Any] = event.get("data") or {}
    short = _SHORT_KIND.get(kind, kind)
    ts = _now()
    header = f"{ts} [{short:12s}] {name}"

    try:
        detail = _detail(kind, name, data)
    except Exception:  # noqa: BLE001
        detail = ""

    if detail:
        # 细节内容缩进 4 空格，与标题行区分
        indented = "\n".join("    " + line for line in detail.splitlines())
        return f"{header}\n{indented}"
    return header


def _detail(kind: str, name: str, data: dict[str, Any]) -> str:
    """提取事件关键内容，返回多行字符串（空字符串 = 只保留标题行）。"""
    if kind == "on_tool_start":
        inp = data.get("input") or {}
        raw = json.dumps(inp, ensure_ascii=False, indent=2)
        return _trunc(raw, _MAX_TOOL_CHARS, label="input")

    if kind == "on_tool_end":
        output = data.get("output")
        if output is None:
            return "output: (none)"
        status = getattr(output, "status", None)
        content = getattr(output, "content", None)
        if content is None:
            content = str(output)
        status_str = f"  status={status}" if status else ""
        return f"output{status_str}:\n" + _trunc(str(content), _MAX_TOOL_CHARS, label="content")

    if kind == "on_chat_model_end":
        output = data.get("output")
        if output is None:
            return ""
        parts: list[str] = []
        usage = getattr(output, "usage_metadata", None) or {}
        if usage:
            parts.append(
                f"tokens: total={usage.get('total_tokens','?')} "
                f"in={usage.get('input_tokens','?')} "
                f"out={usage.get('output_tokens','?')}"
            )
        resp_meta = getattr(output, "response_metadata", None) or {}
        finish = resp_meta.get("finish_reason") or resp_meta.get("stop_reason", "")
        if finish:
            parts.append(f"finish_reason: {finish}")
        content = getattr(output, "content", "") or ""
        if content:
            parts.append("content:\n" + _trunc(str(content), _MAX_LLM_CONTENT_CHARS, label="llm_output"))
        tool_calls = getattr(output, "tool_calls", None) or []
        if tool_calls:
            tc_lines = []
            for tc in tool_calls:
                tc_name = tc.get("name", "?") if isinstance(tc, dict) else getattr(tc, "name", "?")
                tc_args = tc.get("args", {}) if isinstance(tc, dict) else getattr(tc, "args", {})
                tc_lines.append(f"  {tc_name}({json.dumps(tc_args, ensure_ascii=False)[:200]})")
            parts.append("tool_calls:\n" + "\n".join(tc_lines))
        return "\n".join(parts)

    if kind == "on_chat_model_start":
        # LangGraph v2 事件：消息在 data["input"]["messages"]，不是 data["messages"]
        inp = data.get("input") or {}
        msgs_raw = (inp.get("messages") if isinstance(inp, dict) else None) or data.get("messages") or []
        # messages 是 list[list[BaseMessage]]
        msgs = msgs_raw[0] if (msgs_raw and isinstance(msgs_raw[0], list)) else msgs_raw
        lines = [f"message_count: {len(msgs)}"]
        for m in msgs:
            role = getattr(m, "type", "?")
            content = getattr(m, "content", "") or ""
            tcs = getattr(m, "tool_calls", None) or []
            tc_hint = f" [{len(tcs)} tool_calls]" if tcs else ""
            lines.append(f"  [{role}{tc_hint}] {_oneline(str(content), _MAX_MSG_CONTENT_CHARS)}")
        return "\n".join(lines)

    if kind == "on_chain_end" and name == "compact":
        output = data.get("output") or {}
        events = output.get("compact_events") or []
        if events:
            ev = events[-1]
            return (
                f"chars: {ev.get('chars_before',0)} → {ev.get('chars_after',0)}  "
                f"success={ev.get('success')}"
            )
        return ""

    if kind == "on_chain_end" and name == "reflect":
        output = data.get("output") or {}
        transcript = output.get("transcript") or []
        for part in reversed(transcript):
            if hasattr(part, "metadata"):
                src = part.metadata.get("source", "")
                if src:
                    return f"source={src}"
        return ""

    if kind == "on_recursion_limit":
        return data.get("content", "")

    return ""


def _trunc(text: str, limit: int, *, label: str = "") -> str:
    if len(text) <= limit:
        return text
    suffix = f"\n... [{label} truncated: {len(text)} → {limit} chars]" if label else "\n... [truncated]"
    return text[:limit] + suffix


def _oneline(text: str, limit: int) -> str:
    """把多行文本压成一行，截断到 limit 字符。"""
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= limit:
        return flat
    return flat[:limit] + "…"
