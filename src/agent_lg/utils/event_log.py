"""运行日志 sink：把 astream_events 流 tee 到按天轮转的文本文件。

格式（每行）：
    HH:MM:SS.mmm [event_type  ] name          extra...

extra 按事件类型提取关键字段，其他字段丢弃——保持一行可读。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EventLogSink:
    """把事件写到 log_dir/agent_YYYY-MM-DD.log。

    log_enabled=False 时所有方法变 no-op，不创建文件。
    实例化和写入都是同步的——日志 I/O 远比 LLM 调用快，不值得异步化。
    """

    def __init__(self, log_dir: str = "logs", *, enabled: bool = True) -> None:
        self._enabled = enabled
        if not enabled:
            self._file = None
            return
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m-%d")
        self._file = open(path / f"agent_{date_str}.log", "a", encoding="utf-8")  # noqa: SIM115

    def turn_start(self, user_input: str = "") -> None:
        if not self._enabled or self._file is None:
            return
        ts = _now()
        snippet = user_input[:60].replace("\n", " ")
        self._file.write(f"\n=== turn start {ts}  {snippet!r} ===\n")
        self._file.flush()

    def write(self, event: dict[str, Any]) -> None:
        if not self._enabled or self._file is None:
            return
        line = _format_event(event)
        if line:
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(tz=timezone.utc).astimezone().strftime("%H:%M:%S.%f")[:-3]


def _format_event(event: dict[str, Any]) -> str:
    kind: str = event.get("event", "")
    name: str = event.get("name", "")
    data: dict[str, Any] = event.get("data") or {}

    # 只记录这几类，其余跳过（on_chain_stream 等太啰嗦）
    if kind not in {
        "on_chain_start",
        "on_chain_end",
        "on_chat_model_start",
        "on_chat_model_end",
        "on_tool_start",
        "on_tool_end",
        "on_recursion_limit",
    }:
        return ""

    # 缩写 event 类型，对齐到固定宽度
    short = _short_kind(kind)
    extra = _extra(kind, name, data)
    ts = _now()
    extra_str = f"  {extra}" if extra else ""
    return f"{ts} [{short:12s}] {name:<20s}{extra_str}"


def _short_kind(kind: str) -> str:
    return {
        "on_chain_start": "chain_start",
        "on_chain_end": "chain_end",
        "on_chat_model_start": "llm_start",
        "on_chat_model_end": "llm_end",
        "on_tool_start": "tool_start",
        "on_tool_end": "tool_end",
        "on_recursion_limit": "recursion!",
    }.get(kind, kind)


def _extra(kind: str, name: str, data: dict[str, Any]) -> str:
    try:
        if kind == "on_chain_end" and name == "compact":
            output = data.get("output") or {}
            events = output.get("compact_events") or []
            if events:
                ev = events[-1]
                return f"chars={ev.get('chars_before',0)}→{ev.get('chars_after',0)}  ok={ev.get('success')}"
            return ""

        if kind == "on_chain_end" and name == "reflect":
            output = data.get("output") or {}
            transcript = output.get("transcript") or []
            # 最后一个 AssistantText 的 source metadata 带 verdict
            for part in reversed(transcript):
                if hasattr(part, "metadata"):
                    src = part.metadata.get("source", "")
                    if src:
                        return f"source={src}"
            return ""

        if kind == "on_chat_model_end":
            output = data.get("output")
            if output is None:
                return ""
            usage = getattr(output, "usage_metadata", None) or {}
            tokens = usage.get("total_tokens", "?")
            finish = ""
            resp_meta = getattr(output, "response_metadata", None) or {}
            finish_reason = resp_meta.get("finish_reason") or resp_meta.get("stop_reason", "")
            if finish_reason:
                finish = f"  stop={finish_reason}"
            return f"tokens={tokens}{finish}"

        if kind == "on_chat_model_start":
            msgs = data.get("messages") or []
            # messages 是 list[list[BaseMessage]]
            count = sum(len(m) for m in msgs) if msgs and isinstance(msgs[0], list) else len(msgs)
            return f"msgs={count}"

        if kind == "on_tool_start":
            inp = data.get("input") or {}
            snippet = json.dumps(inp, ensure_ascii=False)[:80]
            return f"input={snippet}"

        if kind == "on_tool_end":
            output = data.get("output")
            if output is None:
                return "ok"
            status = getattr(output, "status", None)
            if status == "error":
                content = getattr(output, "content", "")
                return f"error  {str(content)[:60]}"
            return "ok"

        if kind == "on_recursion_limit":
            return data.get("content", "")[:60]

    except Exception:  # noqa: BLE001
        pass
    return ""
