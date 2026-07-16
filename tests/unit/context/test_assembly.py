"""base_state_fields 单元测:值正确 + 反射守护漂移。"""
from __future__ import annotations

from agent_lg.context.assembly import base_state_fields
from agent_lg.graphs.state import ReactState


def test_base_state_fields_values():
    """返回 ReactState 的 non-transcript 字段默认值,值逐个正确。"""
    fields = base_state_fields()
    assert fields == {
        "reflection_count": 0,
        "reflection_events": [],
        "prune_events": [],
        "compact_events": [],
        "last_input_tokens": 0,
        "compact_failure_streak": 0,
    }


def test_base_state_fields_excludes_transcript():
    """不含 transcript —— transcript 由调用方按语义填。"""
    assert "transcript" not in base_state_fields()


def test_base_state_fields_covers_all_non_transcript_react_state_keys():
    """反射守护测:字段集合必须 == ReactState 全字段减 transcript。

    这是"加 state 字段忘同步 base_state_fields"的回归网。未来给 ReactState
    加字段却没更新 base_state_fields,此测立红。
    """
    react_keys = set(ReactState.__annotations__.keys())
    expected = react_keys - {"transcript"}
    assert set(base_state_fields().keys()) == expected
