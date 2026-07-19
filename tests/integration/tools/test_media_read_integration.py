"""全链路集成测:read_media_file wrap→ToolNode→emit→ToolResult.attachments 闭合证明。

Task 8 — 装配 read_media_file 进 assemble_tools + 集成测。

两个测试:
1. test_wrapped_read_media_through_toolnode_preserves_attachment
   真跑 wrap_tool + ToolNode + part_from_tool_message,
   断 artifact 存活 + ToolResult.attachments 有 FilePart。
2. test_assemble_tools_includes_read_media_file
   真跑 assemble_tools,断 read_media_file 在工具列表里。

均不 monkeypatch 被测层(wrap_tool / to_messages / 工具本身)。

注:ToolNode.ainvoke 在当前 LangGraph 版本内需要 __pregel_runtime 运行时 config,
直接调用时用 langgraph.runtime.Runtime() 注入最小化 runtime(全 default 字段),
等同于图内节点运行时的行为。这不是 mock——是 LangGraph 要求的调用约定。
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest

from agent_lg.media.blob import FileBlobStore
from agent_lg.tools.media_read import make_read_media_tool
from agent_lg.tools.wrap import wrap_tool
from agent_lg.transcript.emit import part_from_tool_message
from agent_lg.transcript.parts import FilePart, ToolResult


def _red_png() -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
        + chunk(
            b"IDAT",
            zlib.compress(b"".join(b"\x00" + b"\xff\x00\x00" * 4 for _ in range(4))),
        )
        + chunk(b"IEND", b"")
    )


@pytest.mark.asyncio
async def test_wrapped_read_media_through_toolnode_preserves_attachment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """全链路:wrap_tool + ToolNode + part_from_tool_message。

    验证:
    - artifact 经 wrap_tool 透传后从 ToolNode 产出的 ToolMessage 里存活
    - part_from_tool_message 把 artifact 里的 FilePart 收进 ToolResult.attachments

    注:ToolNode.ainvoke 需要 langgraph.runtime.Runtime 注入 config(当前 LangGraph
    版本约定),用最小化 Runtime() 模拟图内运行时——不是 mock,是调用约定。
    """
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.runnables import RunnableConfig
    from langgraph._internal._runnable import CONFIG_KEY_RUNTIME
    from langgraph.prebuilt import ToolNode
    from langgraph.runtime import Runtime

    # wrap_tool 的审批关口内部调 get_settings() 读配置;chdir 到 tmp_path 后读不到
    # 项目 .env,会 ConfigError。注入最小完整配置 + 清 lru_cache,让此测试不依赖
    # cwd 下有 .env(对齐同文件 test_assemble_tools 的规避)。用 openai 直连场景
    # (只需 key,无需 base_url/model_provider),避免 litellm 网关的多字段校验。
    from agent_lg.config.settings import get_settings

    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_API_PROVIDER", "openai")
    monkeypatch.delenv("LLM_MODEL_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    get_settings.cache_clear()

    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "archive"
    (tmp_path / "shot.png").write_bytes(_red_png())

    tool = make_read_media_tool(FileBlobStore(archive))
    wrapped = wrap_tool(tool, timeout=30.0)
    node = ToolNode([wrapped], handle_tool_errors=True)

    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "read_media_file",
                "args": {"path": "shot.png"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    runtime = Runtime()
    config = RunnableConfig(configurable={CONFIG_KEY_RUNTIME: runtime})
    try:
        result = await node.ainvoke({"messages": [ai]}, config=config)
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        # artifact 经 wrap + ToolNode 链存活
        assert tool_msgs[0].artifact is not None
        assert len(tool_msgs[0].artifact) == 1
        assert isinstance(tool_msgs[0].artifact[0], FilePart)

        # emit 把 artifact 里的 FilePart 收进 ToolResult.attachments
        tr = part_from_tool_message(tool_msgs[0])
        assert isinstance(tr, ToolResult)
        assert len(tr.attachments) == 1
        assert tr.attachments[0].mime == "image/png"
    finally:
        # 清掉本测试注入的 Settings,避免污染后续依赖真 .env 的测试
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_assemble_tools_includes_read_media_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """assemble_tools 的输出工具列表中必须含 read_media_file。

    使用真实 Settings()(从项目 .env 读取);Settings 在 chdir 前构造以确保读到
    .env。archive_dir 默认 "" 由 resolve_archive_dir fallback 到
    cwd/.agent-lg/archive,monkeypatch.chdir(tmp_path) 隔离落点。
    """
    from agent_lg.config.settings import Settings
    from agent_lg.tools.assembly import assemble_tools

    # Settings 在 chdir 前构造——避免 tmp_path 里没有 .env 导致 LLM_API_KEY 缺失。
    settings = Settings()
    monkeypatch.chdir(tmp_path)
    tools, _registry, _skills = await assemble_tools(
        settings, FileBlobStore(tmp_path), mcp_manager=None
    )
    names = [t.name for t in tools]
    assert "read_media_file" in names
