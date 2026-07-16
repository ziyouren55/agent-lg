"""base_state_fields 单元测:值正确 + 反射守护漂移。"""
from __future__ import annotations

from agent_lg.context.assembly import base_state_fields, build_turn_inputs
from agent_lg.graphs.state import ReactState
from agent_lg.transcript import FilePart, UserText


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


def test_build_turn_inputs_cli_branch():
    """CLI 分支(history_parts=None):transcript 只含本轮 UserText,
    non-transcript == base_state_fields();entry_archive_parts == transcript。"""
    inputs, entry = build_turn_inputs("hello", None, None)
    transcript = inputs["transcript"]
    assert isinstance(transcript, list) and len(transcript) == 1
    assert transcript[0].type == "user_text" and transcript[0].content == "hello"
    # non-transcript 字段来自单一权威
    for key, expected in base_state_fields().items():
        assert inputs[key] == expected
    # archive 入口写本轮全部新 Part — 与 transcript 是同一列表内的同一对象
    assert entry == transcript


def test_build_turn_inputs_cli_branch_with_attachments():
    """CLI 分支带 attachments:transcript = [UserText, *attachments];entry 同。"""
    fp = FilePart(mime="image/png", ref="blob:abc", filename="x.png")
    inputs, entry = build_turn_inputs("look", [fp], None)
    transcript = inputs["transcript"]
    assert isinstance(transcript, list) and len(transcript) == 2
    assert transcript[0].type == "user_text" and transcript[0].content == "look"
    assert transcript[1] is fp
    assert entry == transcript


def test_build_turn_inputs_web_branch_prepends_history():
    """web 分支(history_parts 非 None):transcript = [*history, UserText, *attachments];
    entry_archive_parts 只含本轮新 Part(不含 history —— 防 archive 二次增长)。"""
    from agent_lg.transcript import AssistantText

    h0 = UserText(content="旧问题")
    h1 = AssistantText(content="旧回答")
    history = [h0, h1]
    inputs, entry = build_turn_inputs("新问题", None, history)
    transcript = inputs["transcript"]
    assert isinstance(transcript, list) and len(transcript) == 3
    assert transcript[0] is h0
    assert transcript[1] is h1
    assert transcript[2].type == "user_text" and transcript[2].content == "新问题"
    for key, expected in base_state_fields().items():
        assert inputs[key] == expected
    # entry 只写本轮新 UserText,绝不含 history
    assert len(entry) == 1
    assert entry[0].type == "user_text" and entry[0].content == "新问题"


def test_build_turn_inputs_web_branch_empty_history():
    """web 分支 history_parts=[](全新 session):transcript = [UserText];entry = [UserText]。"""
    inputs, entry = build_turn_inputs("q", None, [])
    transcript = inputs["transcript"]
    assert isinstance(transcript, list) and len(transcript) == 1
    assert transcript[0].type == "user_text" and transcript[0].content == "q"
    assert entry == transcript
