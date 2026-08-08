"""_extract_text_delta 纯函数测试：归一 chunk content → 正文文本。"""

from agent_lg.tui.event_sink import _extract_text_delta


def test_str_content_passthrough():
    assert _extract_text_delta("hello") == "hello"


def test_anthropic_text_blocks_joined():
    content = [
        {"type": "text", "text": "你", "index": 0},
        {"type": "text", "text": "好", "index": 0},
    ]
    assert _extract_text_delta(content) == "你好"


def test_non_text_blocks_skipped():
    # thinking / tool_use / input_json_delta 非正文，不抽
    content = [
        {"type": "text", "text": "答", "index": 0},
        {"type": "thinking", "thinking": "内心", "index": 0},
        {"partial_json": '{"x": 1}', "type": "input_json_delta", "index": 0},
    ]
    assert _extract_text_delta(content) == "答"


def test_empty_and_fallback():
    assert _extract_text_delta([]) == ""
    assert _extract_text_delta(None) == "None"  # 兜底 str()
