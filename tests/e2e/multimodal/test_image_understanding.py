"""E2E:真 anthropic + 真图,模型回答须提及图片内容(验真看到图)。

跑法: E2E=true uv run pytest tests/e2e/multimodal/test_image_understanding.py -v -s

构造一张纯红 PNG(内容可判定)→ store_blob → 经真投影层(Transcript.to_messages
protocol=anthropic)投成中立多模态 block → 真 client.call → 断回答提及 red/红。
证明模型真看到图,而非空壳。对齐 fake-test-audit 红线:E2E 不许静默 skip 成"写了不跑"。
"""
from __future__ import annotations

import os
import struct
import zlib

import pytest

from agent_lg.config.settings import get_settings
from agent_lg.llm import create_chat_model
from agent_lg.llm.client import DefaultLLMClient
from agent_lg.llm.factory import resolve_client_protocol
from agent_lg.media.blob import store_blob
from agent_lg.transcript import FilePart, Transcript, UserText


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


@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("E2E", "").lower() not in ("1", "true", "yes"),
    reason="e2e requires E2E=true and live LLM credentials",
)
@pytest.mark.asyncio
async def test_anthropic_model_describes_red_image(tmp_path) -> None:
    """真 anthropic 看一张纯红图,回答须提及红色(red/红)。"""
    settings = get_settings()
    protocol = resolve_client_protocol(settings)
    if protocol != "anthropic":
        pytest.skip(f"本 E2E 只对 anthropic 协议有效,当前 {protocol}")

    red_png = _make_red_png()
    ref = store_blob(tmp_path, red_png, "image/png")
    fp = FilePart(mime="image/png", ref=ref, filename="red.png")

    # 真投影层:UserText + FilePart → block-list HumanMessage(中立多模态 block)
    transcript = Transcript.from_parts([
        UserText(content="这张图片主要是什么颜色?只用一个词回答。"),
        fp,
    ])
    messages = transcript.to_messages(protocol=protocol, archive_dir=tmp_path)
    assert isinstance(messages[0].content, list), "投影应产 block-list content"

    llm = create_chat_model()
    client = DefaultLLMClient(llm, provider=protocol)
    reply = await client.call(system="你是一个视觉助手。", messages=messages, tools=[])

    text = (reply.content if isinstance(reply.content, str) else str(reply.content)).lower()
    print(f"\n[e2e multimodal] model reply: {text!r}")
    assert "red" in text or "红" in text, (
        f"模型未提及红色,可能没真看到图。reply={text!r}"
    )
