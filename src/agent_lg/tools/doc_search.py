"""doc_search 工具:在已索引的本地文档库中按语义检索。

同步 def——Chroma similarity_search 是同步 API,wrap_tool 已处理同步
工具的 cancel(tests/integration/runtime/test_tool_cancel_sync.py 已验)。

返回 markdown 字符串而非结构化对象——LangGraph ToolMessage.content 必须
是 str。每条带 [N] 编号 + source · section,LLM 能在最终答案里引用。
"""

from __future__ import annotations

from langchain_core.tools import tool

from agent_lg.rag.settings import RagSettings
from agent_lg.rag.store import open_store


@tool
def doc_search(query: str, top_k: int | None = None) -> str:
    """在已索引的本地文档库中检索相关片段。

    用于回答需要引用项目文档、笔记或参考资料的问题。返回若干最相关的
    文档片段,每条带源文件路径和章节标题,方便追溯原文。

    Args:
        query: 自然语言查询。
        top_k: 返回结果数,默认走 RAG_TOP_K 配置(默认 5)。
    """
    settings = RagSettings()
    store = open_store(settings, fresh=False)
    k = top_k or settings.top_k
    docs = store.similarity_search(query, k=k)

    if not docs:
        return "未找到相关文档。"

    blocks: list[str] = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        source = meta.get("source", "?")
        section = meta.get("section", "")
        body = meta.get("text") or doc.page_content
        header = f"[{i}] {source}" + (f" · {section}" if section else "")
        blocks.append(f"{header}\n{body}")
    return "\n\n---\n\n".join(blocks)
