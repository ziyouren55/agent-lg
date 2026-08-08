"""TuiEventSink：消费 astream_events dict → 驱动 Textual 会话区 widget。

（本文件 Task 1 只放 _extract_text_delta 纯函数；TuiEventSink 在 Task 3 加。）
"""

from __future__ import annotations


def _extract_text_delta(content: object) -> str:
    """归一 chunk content（str | list[block dict]）→ 正文文本。

    只抽 type=='text' 的块；thinking / tool_use / input_json_delta 等非展示块跳过。
    逻辑等价 cli/render.py::_extract_text，复制到 tui 避免跨壳层 import（见 spec §2.4）。
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)  # 兜底
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        if block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)
