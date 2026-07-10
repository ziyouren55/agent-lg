"""SSE subagent 帧翻译：两通路去重 + inner 提取 + parent_tool_call_id。"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent_lg.web.frames import SubagentFrame
from agent_lg.web.sse import SseTranslator


def _custom(phase: str, **data) -> dict:
    return {
        "event": "on_custom_event",
        "name": "subagent_event",
        "data": {"phase": phase, "agent_name": "researcher", "task_id": "t1",
                 "parent_tool_call_id": "call_p", **data},
    }


def test_subagent_start_frame() -> None:
    tr = SseTranslator(session_id="s1")
    frames = tr.translate(_custom("start"))
    assert len(frames) == 1
    f = frames[0]
    assert isinstance(f, SubagentFrame)
    assert f.phase == "start"
    assert f.agent_name == "researcher"
    assert f.task_id == "t1"
    assert f.parent_tool_call_id == "call_p"


def test_subagent_end_frame_carries_stats() -> None:
    tr = SseTranslator(session_id="s1")
    frames = tr.translate(_custom("end", status="completed", steps=3, tool_calls=2, duration_sec=1.5))
    f = frames[0]
    assert f.phase == "end"
    assert f.steps == 3
    assert f.tool_calls == 2
    assert f.duration == 1.5


def test_subagent_inner_tool_start_extracts_tool_name() -> None:
    tr = SseTranslator(session_id="s1")
    inner = {"event": "on_tool_start", "name": "read_file"}
    frames = tr.translate(_custom("inner", inner=inner))
    assert len(frames) == 1
    f = frames[0]
    assert f.phase == "inner"
    assert f.tool_name == "read_file"


def test_subagent_inner_non_tool_start_yields_nothing() -> None:
    """inner 的非 on_tool_start event 返空（对齐 render.py:398-400）。"""
    tr = SseTranslator(session_id="s1")
    inner = {"event": "on_chat_model_end", "data": {"output": AIMessage(content="x")}}
    assert tr.translate(_custom("inner", inner=inner)) == []


def test_channel_b_metadata_events_dropped() -> None:
    """通路 B（metadata.agent_lg_subagent 标记的原始子事件）一版丢弃。"""
    tr = SseTranslator(session_id="s1")
    ev = {
        "event": "on_chat_model_end",
        "metadata": {"agent_lg_subagent": True, "agent_lg_subagent_task_id": "t1"},
        "data": {"output": AIMessage(content="inner answer")},
    }
    assert tr.translate(ev) == []


def test_subagent_inner_never_leaks_langchain_object() -> None:
    """inner 原始 dict 含 LangChain 对象，产出的帧必须 JSON 可序列化。"""
    tr = SseTranslator(session_id="s1")
    inner = {"event": "on_tool_start", "name": "read_file",
             "data": {"input": AIMessage(content="leak?")}}
    frames = tr.translate(_custom("inner", inner=inner))
    # 帧能 dump 成 json 不炸（只抽了 tool_name 标量）
    s = frames[0].model_dump_json()
    assert "read_file" in s
    assert "leak?" not in s
