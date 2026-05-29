"""web_search 工具：经 Tavily API 搜索网页，返回摘要列表。

设计原则（详见 mydocs/specs/2026-05-29-web-search-tool-design.md）：
- 摘要模式（search_depth="basic"），每条截取 200 字符
- 有 AI 直接答案时放在首行
- TAVILY_API_KEY 缺失时抛 ToolError，不静默降级
- asyncio.to_thread 包住同步 Tavily SDK，不阻塞事件循环
- client 懒初始化，避免 import 时因缺 key 崩
"""

from __future__ import annotations

import asyncio
import os

from langchain_core.tools import tool

from agent_lg.errors import ToolError

_MAX_RESULTS_MIN = 1
_MAX_RESULTS_MAX = 10
_SNIPPET_LEN = 200

_client = None  # 懒初始化


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ToolError(
                "TAVILY_API_KEY 未配置。请在 .env 中加入：TAVILY_API_KEY=tvly-..."
            )
        from tavily import TavilyClient
        _client = TavilyClient(api_key=api_key)
    return _client


@tool
async def web_search(query: str, max_results: int = 5) -> str:
    """用 Tavily 搜索网页，返回摘要列表供 LLM 推理。

    Args:
        query: 搜索词。不能为空。
        max_results: 返回条数，默认 5，范围 1~10。

    Returns:
        如有 AI 直接答案，首行返回；之后是编号摘要列表：
        "AI 直接答案：...\\n\\n[1] 标题\\n摘要...\\n来源：https://...\\n\\n[2] ..."
        无结果时返回 "未找到相关结果：<query>"

    限制：
        - 需配置环境变量 TAVILY_API_KEY，缺失时抛 ToolError
        - 摘要模式，每条截取 200 字符
    """
    if not query or not query.strip():
        raise ToolError("query 不能为空")
    if not (_MAX_RESULTS_MIN <= max_results <= _MAX_RESULTS_MAX):
        raise ToolError(
            f"max_results 必须在 {_MAX_RESULTS_MIN}~{_MAX_RESULTS_MAX} 之间，得到 {max_results}"
        )

    client = _get_client()
    response = await asyncio.to_thread(
        client.search,
        query=query,
        max_results=max_results,
        search_depth="basic",
        include_answer=True,
    )
    return _format_response(query, response)


def _format_response(query: str, response: dict) -> str:
    parts: list[str] = []

    answer = response.get("answer")
    if answer:
        parts.append(f"AI 直接答案：{answer}")

    results = response.get("results", [])
    if not results:
        return f"未找到相关结果：{query}"

    for i, item in enumerate(results, 1):
        title = item.get("title", "（无标题）")
        content = (item.get("content") or "")[:_SNIPPET_LEN]
        url = item.get("url", "")
        parts.append(f"[{i}] {title}\n{content}\n来源：{url}")

    return "\n\n".join(parts)
