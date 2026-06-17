"""从物理 head 抽出老摘要 Part。

职责单一:复用 transcript.filter_compacted 剥老对话原文,
抽出 is_summary AssistantText 文本,返回 (old_summary_text | None, head_clean)。

不重写切分逻辑 — transcript.filter_compacted 是权威实现。
"""

from __future__ import annotations

from agent_lg.transcript import Transcript
from agent_lg.transcript.parts import AssistantText, Part


def extract_old_summary(head: list[Part]) -> tuple[str | None, list[Part]]:
    """从物理 head 抽老摘要,其余作为 head_clean 返回。

    语义:
    - 首次压缩(head 无 Compaction / 无 is_summary AssistantText)
      → (None, head 经 filter_compacted 后的视图原样)
    - 第二次起(head 含老 summary AssistantText + 老 Compaction 锚点)
      → (老 summary 文本, 视图去掉首位老 summary 后的部分)
    - view 为空(生产不可达) → (None, [])
    """
    view = Transcript.from_parts(head).filter_compacted().parts
    if view and isinstance(view[0], AssistantText) and view[0].metadata.get("is_summary") is True:
        return view[0].content, list(view[1:])
    return None, list(view)
