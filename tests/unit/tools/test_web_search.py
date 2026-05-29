"""web_search 工具测试。

策略：mock _get_client 返回的 client.search，不真实发网络请求。
"""

from __future__ import annotations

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
    import agent_lg.tools.web_search as ws_mod
    monkeypatch.setattr(ws_mod, "_client", None)
    with pytest.raises(ToolError) as exc:
        await web_search.ainvoke({"query": "test"})
    assert "TAVILY_API_KEY" in str(exc.value)
