"""EventLogSink 单测。"""
from __future__ import annotations

from pathlib import Path


def _read_log(tmp_path: Path) -> str:
    files = list(tmp_path.glob("session_*.log"))
    assert len(files) == 1, f"期望 1 个 session 文件，实际 {len(files)}: {files}"
    return files[0].read_text()


def test_turn_start_writes_separator(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink
    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    sink.turn_start("hello world")
    sink.close()

    content = _read_log(tmp_path)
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

    content = _read_log(tmp_path)
    assert "llm_end" in content
    assert "total=42" in content


def test_write_tool_start_event(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    sink.write({
        "event": "on_tool_start",
        "name": "read_file",
        "data": {"input": {"path": "README.md"}},
    })
    sink.close()

    content = _read_log(tmp_path)
    assert "tool_start" in content
    assert "read_file" in content
    assert "README.md" in content


def test_write_tool_end_event(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)

    class _FakeOutput:
        status = "ok"
        content = "file contents here"

    sink.write({
        "event": "on_tool_end",
        "name": "read_file",
        "data": {"output": _FakeOutput()},
    })
    sink.close()

    content = _read_log(tmp_path)
    assert "tool_end" in content
    assert "file contents here" in content


def test_write_llm_start_records_messages(tmp_path: Path) -> None:
    from langchain_core.messages import HumanMessage, SystemMessage

    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    # LangGraph v2 实际路径：data["input"]["messages"]
    sink.write({
        "event": "on_chat_model_start",
        "name": "call_llm",
        "data": {"input": {"messages": [[SystemMessage(content="sys"), HumanMessage(content="hello")]]}},
    })
    sink.close()

    content = _read_log(tmp_path)
    assert "llm_start" in content
    assert "message_count: 2" in content
    assert "sys" in content
    assert "hello" in content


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

    content = _read_log(tmp_path)
    assert "chain_stream" not in content
    assert "model_stream" not in content


def test_rotation_keeps_max_files(tmp_path: Path) -> None:
    """超过 max_files 时删除最旧的文件。"""
    import time
    from agent_lg.utils.event_log import EventLogSink

    # 先建 3 个老文件
    for i in range(3):
        f = tmp_path / f"session_20240101_00000{i}_000.log"
        f.write_text("old")
        time.sleep(0.01)  # 确保时间戳不同

    # max_files=3：建新 sink 后应该删掉 2 个旧的，保留 1 个旧 + 1 个新 = 2 个
    sink = EventLogSink(log_dir=str(tmp_path), enabled=True, max_files=3)
    sink.close()

    files = sorted(tmp_path.glob("session_*.log"))
    assert len(files) == 3, f"应保留 3 个文件（max_files=3），实际：{files}"
    # 最旧的那个应该被删掉了
    assert not (tmp_path / "session_20240101_000000_000.log").exists()


def test_session_file_has_start_and_end_markers(tmp_path: Path) -> None:
    from agent_lg.utils.event_log import EventLogSink

    sink = EventLogSink(log_dir=str(tmp_path), enabled=True)
    sink.close()

    content = _read_log(tmp_path)
    assert "session start" in content
    assert "session end" in content
