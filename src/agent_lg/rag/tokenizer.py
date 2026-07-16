"""rag 自包含的 token 计数。

切分层按 token 计量长度。不复用 compaction/estimate.py：那里的 tokenizer
焊死 transcript 领域（import transcript.parts + convert_to_openai_tool），且带
LLM 校准系数逻辑。这里只要纯 encode 计数。复用同样的 cl100k_base + 模块级单例
模式（合理重复，非 DRY 违规——两者领域与演化方向不同）。

tiktoken>=0.7.0 已是项目硬依赖，零新增依赖。
"""
from __future__ import annotations

import logging

_logger = logging.getLogger(__name__)

# 模块级单例：get_encoding 有 IO，进程内复用。
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except ImportError:  # pragma: no cover
    _ENC = None
    _logger.warning(
        "tiktoken 未安装，RAG 切分 token 计量退到 chars//4 兜底。"
        "运行 `uv add tiktoken` 安装。"
    )


def count_tokens(text: str) -> int:
    """text 的 cl100k_base token 数。tiktoken 不可用时退到 chars//4 兜底。"""
    if _ENC is None:
        return max(1, len(text) // 4)
    return len(_ENC.encode(text))
