"""wrap_tools 单测。

设计见 mydocs/specs/2026-06-05-tool-registry-and-wrap-design.md。
"""

from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool

from agent_lg.errors import ToolError
from agent_lg.runtime.cancellation import CancellationToken, _set_current_token
from agent_lg.tools.wrap import wrap_tool


@tool
def _sample(path: str) -> str:
    """sample tool docstring."""
    return f"got {path}"


class TestMetadataPassthrough:
    def test_name_description_args_schema_preserved(self) -> None:
        wrapped = wrap_tool(_sample, timeout=30.0)
        assert wrapped.name == _sample.name
        assert wrapped.description == _sample.description
        assert wrapped.args_schema == _sample.args_schema


class TestNormalReturn:
    @pytest.mark.asyncio
    async def test_normal_return_passes_through(self) -> None:
        wrapped = wrap_tool(_sample, timeout=30.0)
        result = await wrapped.ainvoke({"path": "x"})
        assert result == "got x"


@tool
async def _slow_tool(secs: float) -> str:
    """sleeps."""
    await asyncio.sleep(secs)
    return "done"


class TestTimeoutNormalization:
    @pytest.mark.asyncio
    async def test_timeout_raises_tool_error(self) -> None:
        wrapped = wrap_tool(_slow_tool, timeout=0.05)
        with pytest.raises(ToolError) as exc_info:
            await wrapped.ainvoke({"secs": 1.0})
        msg = str(exc_info.value)
        assert "timed out" in msg
        assert _slow_tool.name in msg


class TestEntryTokenCheck:
    @pytest.mark.asyncio
    async def test_cancelled_token_raises_before_invoking(self) -> None:
        called = {"flag": False}

        @tool
        def _tracker(x: int) -> int:
            """tracker."""
            called["flag"] = True
            return x

        token = CancellationToken()
        token.cancel()
        _set_current_token(token)
        try:
            wrapped = wrap_tool(_tracker, timeout=30.0)
            with pytest.raises(asyncio.CancelledError):
                await wrapped.ainvoke({"x": 1})
            assert called["flag"] is False
        finally:
            from agent_lg.runtime.cancellation import _SENTINEL
            _set_current_token(_SENTINEL)


class TestCancelledErrorPassthrough:
    @pytest.mark.asyncio
    async def test_cancelled_error_from_fn_passes_through(self) -> None:
        @tool
        async def _self_cancel(x: int) -> int:
            """raises CancelledError."""
            raise asyncio.CancelledError()

        wrapped = wrap_tool(_self_cancel, timeout=30.0)
        with pytest.raises(asyncio.CancelledError):
            await wrapped.ainvoke({"x": 1})


@pytest.mark.asyncio
async def test_wrap_preserves_content_and_artifact():
    @tool(response_format="content_and_artifact")
    def media(x: str) -> tuple[str, list]:
        """media tool"""
        return f"summary {x}", [{"ref": "blob:xyz"}]

    wrapped = wrap_tool(media, timeout=30.0)
    assert wrapped.response_format == "content_and_artifact"
    # ToolNode invokes wrapped tools in ToolCall format:
    out = await wrapped.ainvoke(
        {"name": "media", "args": {"x": "hi"}, "type": "tool_call", "id": "c1"}
    )
    assert isinstance(out, ToolMessage)
    assert out.content == "summary hi"
    assert out.artifact == [{"ref": "blob:xyz"}]  # artifact survived


@pytest.mark.asyncio
async def test_wrap_content_tool_zero_regression():
    @tool
    def plain(x: str) -> str:
        """plain tool"""
        return f"got {x}"

    wrapped = wrap_tool(plain, timeout=30.0)
    assert wrapped.response_format == "content"
    out = await wrapped.ainvoke(
        {"name": "plain", "args": {"x": "hi"}, "type": "tool_call", "id": "c2"}
    )
    assert isinstance(out, ToolMessage)
    assert out.content == "got hi"
    assert getattr(out, "artifact", None) is None
