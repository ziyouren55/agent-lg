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


def test_include_thinking_collects_thinking_blocks():
    content = [
        {"type": "text", "text": "答", "index": 0},
        {"type": "thinking", "thinking": "内心", "index": 0},
    ]
    # 默认不含 thinking（现有行为，向后兼容）
    assert _extract_text_delta(content) == "答"
    # include_thinking kwarg 保留向后兼容签名，但 _extract_text_delta 本身不内联 thinking——
    # streaming 路径下 thinking 碎片化到达，须由 TuiEventSink._thinking_buf 缓冲后统一 flush。
    # 函数始终只返回 type=='text' 内容，kwarg 不改变返回值。
    out = _extract_text_delta(content, include_thinking=True)
    assert "答" in out
    # thinking text NOT in the return value — buffered by sink instead
    assert "内心" not in out


def test_include_thinking_empty_thinking_skipped():
    content = [
        {"type": "text", "text": "正文", "index": 0},
        {"type": "thinking", "thinking": "", "index": 0},
    ]
    out = _extract_text_delta(content, include_thinking=True)
    # 空 thinking 块不应添加任何标记/前缀
    assert out == "正文"


def test_include_thinking_false_keeps_existing_behavior():
    content = [
        {"type": "text", "text": "答", "index": 0},
        {"type": "thinking", "thinking": "内心", "index": 0},
        {"partial_json": '{"x": 1}', "type": "input_json_delta", "index": 0},
    ]
    # include_thinking=False（默认）与旧行为相同
    assert _extract_text_delta(content, include_thinking=False) == "答"
