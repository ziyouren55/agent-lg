"""web_search 工具测试。

策略：mock _get_client 返回的 client.search，不真实发网络请求。
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from agent_lg.errors import ToolError
from agent_lg.tools.web_search import (
    _MAX_RESULTS_MAX,
    _MAX_RESULTS_MIN,
    web_search,
)


async def test_web_search_rejects_empty_query():
    with pytest.raises(ToolError) as exc:
        await web_search.ainvoke({"query": ""})
    assert "不能为空" in str(exc.value)


async def test_web_search_rejects_whitespace_query():
    with pytest.raises(ToolError):
        await web_search.ainvoke({"query": "   \t\n  "})


async def test_web_search_rejects_max_results_below_min():
    with pytest.raises(ToolError) as exc:
        await web_search.ainvoke({"query": "test", "max_results": 0})
    assert "max_results" in str(exc.value)


async def test_web_search_rejects_max_results_above_max():
    with pytest.raises(ToolError):
        await web_search.ainvoke({"query": "test", "max_results": _MAX_RESULTS_MAX + 1})


async def test_web_search_missing_api_key_raises_tool_error(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    ws_mod = sys.modules["agent_lg.tools.web_search"]
    monkeypatch.setattr(ws_mod, "_client", None)
    with pytest.raises(ToolError) as exc:
        await web_search.ainvoke({"query": "test"})
    assert "TAVILY_API_KEY" in str(exc.value)


def _make_client_mock(answer=None, results=None):
    """构造 mock TavilyClient，search 返回预设响应。"""
    mock_client = MagicMock()
    mock_client.search.return_value = {
        "answer": answer,
        "results": results or [],
    }
    return mock_client


async def test_web_search_returns_formatted_results(monkeypatch):
    mock_client = _make_client_mock(
        results=[
            {"title": "标题一", "content": "内容一", "url": "https://example.com/1"},
            {"title": "标题二", "content": "内容二", "url": "https://example.com/2"},
        ]
    )
    ws_mod = sys.modules["agent_lg.tools.web_search"]
    monkeypatch.setattr(ws_mod, "_client", mock_client)

    result = await web_search.ainvoke({"query": "Python asyncio", "max_results": 2})

    assert "[1] 标题一" in result
    assert "[2] 标题二" in result
    assert "来源：https://example.com/1" in result
    assert result.startswith("[1]")  # 无 answer 时直接从条目开始


async def test_web_search_includes_ai_answer_when_present(monkeypatch):
    mock_client = _make_client_mock(
        answer="asyncio 是 Python 的异步 I/O 库",
        results=[{"title": "标题", "content": "内容", "url": "https://example.com"}],
    )
    ws_mod = sys.modules["agent_lg.tools.web_search"]
    monkeypatch.setattr(ws_mod, "_client", mock_client)

    result = await web_search.ainvoke({"query": "asyncio 是什么"})

    assert result.startswith("AI 直接答案：")
    assert "asyncio 是 Python 的异步 I/O 库" in result
    assert "[1]" in result


async def test_web_search_no_results_returns_not_found(monkeypatch):
    mock_client = _make_client_mock(results=[])
    ws_mod = sys.modules["agent_lg.tools.web_search"]
    monkeypatch.setattr(ws_mod, "_client", mock_client)

    result = await web_search.ainvoke({"query": "极不可能存在的查询词xyz"})

    assert "未找到相关结果" in result


async def test_web_search_truncates_long_snippet(monkeypatch):
    long_content = "x" * 500
    mock_client = _make_client_mock(
        results=[{"title": "标题", "content": long_content, "url": "https://example.com"}]
    )
    ws_mod = sys.modules["agent_lg.tools.web_search"]
    monkeypatch.setattr(ws_mod, "_client", mock_client)

    result = await web_search.ainvoke({"query": "test"})

    assert "x" * 201 not in result
    assert "x" * 200 in result


def test_web_search_in_builtin_tools():
    from agent_lg.tools import BUILTIN_TOOLS

    names = [t.name for t in BUILTIN_TOOLS]
    assert "web_search" in names
