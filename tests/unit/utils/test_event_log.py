"""EventLogSink 单测。"""
from __future__ import annotations

from pathlib import Path


def test_turn_start_writes_separator(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink
    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    sink.turn_start("hello world")
    sink.close()

    log_files = list(tmp_path.glob("agent_*.log"))
    assert len(log_files) == 1
    content = log_files[0].read_text()
    assert "turn start" in content
    assert "hello world" in content


def test_write_llm_end_event(tmp_path: Path) -> None:
    from langchain_core.messages import AIMessage

    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    msg = AIMessage(content="hi", usage_metadata={"total_tokens": 42, "input_tokens": 10, "output_tokens": 32})
    sink.write({
        "event": "on_chat_model_end",
        "name": "call_llm",
        "data": {"output": msg},
    })
    sink.close()

    content = list(tmp_path.glob("agent_*.log"))[0].read_text()
    assert "llm_end" in content
    assert "tokens=42" in content


def test_write_tool_start_event(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    sink.write({
        "event": "on_tool_start",
        "name": "read_file",
        "data": {"input": {"path": "README.md"}},
    })
    sink.close()

    content = list(tmp_path.glob("agent_*.log"))[0].read_text()
    assert "tool_start" in content
    assert "read_file" in content


def test_disabled_creates_no_file(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=False)
    sink.turn_start("hi")
    sink.write({"event": "on_chain_start", "name": "call_llm", "data": {}})
    sink.close()

    assert list(tmp_path.glob("*.log")) == []


def test_skips_noisy_events(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    sink.turn_start()
    sink.write({"event": "on_chain_stream", "name": "call_llm", "data": {}})
    sink.write({"event": "on_chat_model_stream", "name": "call_llm", "data": {}})
    sink.close()

    content = list(tmp_path.glob("agent_*.log"))[0].read_text()
    assert "chain_stream" not in content
    assert "model_stream" not in content
