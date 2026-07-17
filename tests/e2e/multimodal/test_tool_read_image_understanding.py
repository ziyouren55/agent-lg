"""E2E: 真 anthropic — agent 调 read_media_file 工具读取磁盘图片,模型回答须提及颜色。

跑法:
  E2E=true uv run pytest tests/e2e/multimodal/test_tool_read_image_understanding.py -v -s --run-e2e

场景:
  1. 在 tmp_path 构造一张纯红 PNG。
  2. monkeypatch.chdir(tmp_path) → read_media_file 解析相对路径落到 tmp_path。
  3. 真图 build_react_graph + assemble_tools + InMemorySaver → run_turn 跑完整 agent。
  4. agent 自行调用 read_media_file("red.png") → 工具返回 ToolResult(attachments=[FilePart(...)]).
  5. to_messages 把 tool_result 投成含图 block → 真 anthropic 模型看到图 → 回答提及红/red。

断言:
  - 回答包含 red / 红。
  - 事件流里至少出现一次 on_tool_end，name == "read_media_file"。
    这证明工具路径真正被走到，而不是模型凭命名猜颜色。

对齐 fake-test-audit 红线:
  - 不 mock to_messages / wrap_tool / read_media_file。
  - E2E 只在 E2E gate + anthropic 协议 guard 下运行,其余静默 skip。
"""
from __future__ import annotations

import os
import struct
import uuid
import zlib
from pathlib import Path
from typing import Any

import pytest

from agent_lg.config.settings import get_settings
from agent_lg.llm import create_chat_model
from agent_lg.llm.factory import resolve_client_protocol


# ---------------------------------------------------------------------------
# 红 PNG 生成器 — 与 test_image_understanding.py 完全一致
# ---------------------------------------------------------------------------

def _make_red_png(width: int = 64, height: int = 64) -> bytes:
    """手工生成一张纯红 PNG(不依赖 PIL)。RGB (255,0,0) 填满。"""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    # 每行前置 filter byte 0,后跟 width*3 字节 (255,0,0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    idat = zlib.compress(raw)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


# ---------------------------------------------------------------------------
# 最后一次 LLM 输出文本 — 与 test_compact_three_turns.py 完全一致
# ---------------------------------------------------------------------------

def _last_llm_content(events: list[dict[str, Any]]) -> str:
    """从事件流里取最后一次 on_chat_model_end 的输出文本。"""
    for ev in reversed(events):
        if ev.get("event") == "on_chat_model_end":
            output = ev.get("data", {}).get("output")
            if output is not None:
                return str(getattr(output, "content", "") or "")
    return ""


# ---------------------------------------------------------------------------
# E2E 测试
# ---------------------------------------------------------------------------

@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("E2E", "").lower() not in ("1", "true", "yes"),
    reason="e2e requires E2E=true and live LLM credentials",
)
@pytest.mark.asyncio
async def test_agent_reads_image_via_tool_and_sees_color(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真 anthropic — agent 用 read_media_file 读一张纯红图,回答须提及红色(red/红)。"""
    # ── 先 load_dotenv,确保 API_KEY 等进了 os.environ ────────────────────────
    # (必须在 chdir 之前调,否则相对路径 .env 找到 tmp_path 下的空目录)
    from dotenv import load_dotenv
    load_dotenv()

    monkeypatch.setenv("LOG_ENABLED", "false")
    get_settings.cache_clear()

    settings = get_settings()
    protocol = resolve_client_protocol(settings)
    if protocol != "anthropic":
        pytest.skip(f"本 E2E 只对 anthropic 协议有效,当前 {protocol}")

    # ── 准备红色 PNG 到 tmp_path,切换 cwd ──────────────────────────────────
    # resolve_archive_dir(settings) 当 archive_dir 为空时走 Path.cwd()/.agent-lg/archive/,
    # 所以 chdir 之后 read_media_file 存 blob 也会落在 tmp_path 下,无需二次 cache_clear。
    monkeypatch.chdir(tmp_path)
    (tmp_path / "red.png").write_bytes(_make_red_png())

    # ── 构建真实 graph(mirror test_compact_three_turns.py)────────────────────
    from agent_lg.archive.paths import resolve_archive_dir
    from agent_lg.graphs.react import build_react_graph
    from agent_lg.media.blob import FileBlobStore
    from agent_lg.runtime.checkpoint import make_repl_serde
    from agent_lg.runtime.turn import run_turn
    from agent_lg.tools.assembly import assemble_tools
    from langgraph.checkpoint.memory import InMemorySaver

    llm = create_chat_model()
    blob_store = FileBlobStore(resolve_archive_dir(settings))
    tools, _registry, _skills = await assemble_tools(settings, blob_store, mcp_manager=None)
    app = build_react_graph(
        llm=llm,
        tools=tools,
        checkpointer=InMemorySaver(serde=make_repl_serde()),
        blob_store=blob_store,
    )

    # ── 跑单轮,收集事件流 ───────────────────────────────────────────────────
    user_input = (
        "用 read_media_file 工具读取当前目录下的 red.png,"
        "然后只用一个词告诉我这张图主要是什么颜色?"
    )
    thread_id = str(uuid.uuid4())
    events: list[dict[str, Any]] = []
    async for ev in run_turn(app, user_input, thread_id=thread_id):
        events.append(ev)

    # ── 断言 1: 事件流里至少有一次 read_media_file 工具调用完成 ────────────
    tool_end_events = [
        ev for ev in events
        if ev.get("event") == "on_tool_end" and ev.get("name") == "read_media_file"
    ]
    assert tool_end_events, (
        "未检测到 read_media_file 的 on_tool_end 事件——工具路径未被走到。\n"
        f"全部事件 names: {[ev.get('name') for ev in events if ev.get('event','').startswith('on_tool')]}"
    )

    # ── 断言 2: 模型回答提及红色 ─────────────────────────────────────────────
    reply = _last_llm_content(events)
    print(f"\n[e2e tool-read multimodal] model reply: {reply!r}")
    assert "red" in reply.lower() or "红" in reply, (
        f"模型未提及红色,可能没真看到工具读回的图。reply={reply!r}"
    )
