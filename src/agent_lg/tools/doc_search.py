"""doc_search 工具:在已索引的本地文档库中按语义检索。

薄壳:调 rag core 的 search() 拿结构化结果,拼成给 LLM 看的 markdown。
检索逻辑在 core(rag.search / Retriever / ChromaStore);这里只负责格式化。

同步 def——search() 同步(Chroma 同步),wrap_tool 已处理同步工具 cancel
(tests/integration/runtime/test_tool_cancel_sync.py 已验)。
返回 markdown 字符串:LangGraph ToolMessage.content 必须是 str。
"""

from __future__ import annotations

from langchain_core.tools import tool


@tool
def doc_search(query: str, top_k: int | None = None) -> str:
    """在已索引的本地文档库中检索相关片段。

    用于回答需要引用项目文档、笔记或参考资料的问题。返回若干最相关的
    文档片段,每条带源文件路径和章节标题,方便追溯原文。

    Args:
        query: 自然语言查询。
        top_k: 返回结果数,默认走 RAG_TOP_K 配置(默认 5)。
    """
    from agent_lg.rag.search import search

    chunks = search(query, top_k=top_k)
    if not chunks:
        return "未找到相关文档。"

    blocks: list[str] = []
    for i, c in enumerate(chunks, 1):
        header = f"[{i}] {c.source}" + (f" · {c.section}" if c.section else "")
        blocks.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)
