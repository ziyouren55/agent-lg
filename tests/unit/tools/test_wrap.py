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


@pytest.mark.asyncio
async def test_wrap_async_content_and_artifact_preserved():
    """async content_and_artifact 工具:artifact 同样存活(走 .coroutine 直调)。"""
    @tool(response_format="content_and_artifact")
    async def amedia(x: str) -> tuple[str, list]:
        """async media tool"""
        return f"summary {x}", [{"ref": "blob:async"}]

    wrapped = wrap_tool(amedia, timeout=30.0)
    out = await wrapped.ainvoke(
        {"name": "amedia", "args": {"x": "hi"}, "type": "tool_call", "id": "c3"}
    )
    assert isinstance(out, ToolMessage)
    assert out.content == "summary hi"
    assert out.artifact == [{"ref": "blob:async"}]


@pytest.mark.asyncio
async def test_content_and_artifact_emits_single_tool_end_event():
    """content_and_artifact 工具在事件流里只 emit 一次 on_tool_end(带 ToolMessage)。

    根因回归守护:wrap 的旧实现用 `t.ainvoke(ToolCall)` 调内层,会把内层的
    on_tool_end 冒泡出来,导致外层 wrapper 自己 astream 时出现两次带 ToolMessage
    的 on_tool_end —— CLI render 的 isinstance(ToolMessage) 过滤挡不住,面板画两次。
    根治后 _runner 直接调底层 func/coroutine 拿 (content, artifact),不嵌套事件。
    """
    @tool(response_format="content_and_artifact")
    def media(x: str) -> tuple[str, list]:
        """media tool"""
        return f"summary {x}", [{"ref": "blob:xyz"}]

    wrapped = wrap_tool(media, timeout=30.0)
    tool_end_with_toolmessage = 0
    async for ev in wrapped.astream_events(
        {"name": "media", "args": {"x": "hi"}, "type": "tool_call", "id": "c4"},
        version="v2",
    ):
        if ev.get("event") == "on_tool_end" and isinstance(
            ev["data"]["output"], ToolMessage
        ):
            tool_end_with_toolmessage += 1
    assert tool_end_with_toolmessage == 1, (
        f"应只 emit 一次带 ToolMessage 的 on_tool_end,实际 {tool_end_with_toolmessage} 次"
    )
