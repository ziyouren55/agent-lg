"""route_compact 条件边：纯函数判定，不跑图。"""
from __future__ import annotations

from agent_lg.graphs.react import _route_compact
from agent_lg.transcript import UserText


def _state(transcript: list) -> dict:
    return {"transcript": transcript}


def test_disabled_returns_call_llm() -> None:
    transcript = [UserText(content="x" * 10_000)]
    out = _route_compact(_state(transcript), enabled=False, trigger_chars=100)
    assert out == "call_llm"


def test_below_threshold_returns_call_llm() -> None:
    transcript = [UserText(content="short")]
    out = _route_compact(_state(transcript), enabled=True, trigger_chars=10_000)
    assert out == "call_llm"


def test_above_threshold_returns_compact() -> None:
    transcript = [UserText(content="x" * 200)]
    out = _route_compact(_state(transcript), enabled=True, trigger_chars=100)
    assert out == "compact"


def test_empty_transcript_returns_call_llm() -> None:
    out = _route_compact(_state([]), enabled=True, trigger_chars=100)
    assert out == "call_llm"
