# tests/unit/transcript/test_to_messages_tool_result_media.py
import struct
import zlib
from pathlib import Path

from langchain_core.messages import HumanMessage, ToolMessage

from agent_lg.media.blob import FileBlobStore, store_blob
from agent_lg.transcript.parts import FilePart, ToolResult
from agent_lg.transcript.transcript import Transcript


def _store_png(archive: Path) -> FilePart:
    # minimal 1x1 PNG bytes; content doesn't matter for structure assertions
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
           + chunk(b"IEND", b""))
    ref = store_blob(archive, png, "image/png")
    return FilePart(mime="image/png", ref=ref, filename="x.png")


def _transcript_with_tool_media(archive: Path) -> Transcript:
    fp = _store_png(archive)
    tr = ToolResult(tool_call_id="c1", tool_name="read_media_file",
                    content="已加载媒体文件 x.png", attachments=[fp])
    return Transcript(parts=[tr])


def test_anthropic_embeds_media_in_tool_message_content(tmp_path):
    archive = tmp_path / "archive"
    t = _transcript_with_tool_media(archive)
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(archive))
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    content = tool_msgs[0].content
    assert isinstance(content, list)  # block list, not str
    types = [b.get("type") for b in content]
    assert "text" in types and "image" in types
    img = next(b for b in content if b["type"] == "image")
    assert img["source_type"] == "base64"
    assert img["mime_type"] == "image/png"
    assert isinstance(img["data"], str) and len(img["data"]) > 0
    # no separate HumanMessage in anthropic path
    assert not any(isinstance(m, HumanMessage) for m in msgs)


def test_openai_extracts_media_to_trailing_human_message(tmp_path):
    archive = tmp_path / "archive"
    t = _transcript_with_tool_media(archive)
    msgs = t.to_messages(protocol="openai", blob_store=FileBlobStore(archive))
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    human_msgs = [m for m in msgs if isinstance(m, HumanMessage)]
    assert len(tool_msgs) == 1
    assert isinstance(tool_msgs[0].content, str)  # tool role stays pure text
    assert len(human_msgs) == 1
    # human message carries the image block
    blocks = human_msgs[0].content
    assert isinstance(blocks, list)
    assert any(b.get("type") == "image" for b in blocks)
    # ordering: ToolMessage comes before the synthetic HumanMessage
    assert msgs.index(tool_msgs[0]) < msgs.index(human_msgs[0])


def test_empty_attachments_is_plain_tool_message(tmp_path):
    archive = tmp_path / "archive"
    tr = ToolResult(tool_call_id="c1", tool_name="read_file", content="plain text")
    msgs = Transcript(parts=[tr]).to_messages(protocol="anthropic", blob_store=FileBlobStore(archive))
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "plain text"  # byte-for-byte plain string


def test_protocol_none_ignores_attachments_plain_string(tmp_path):
    """protocol=None (media_mode=False) → attachments 被忽略,返回纯字符串 ToolMessage。"""
    archive = tmp_path / "archive"
    fp = _store_png(archive)
    tr = ToolResult(tool_call_id="c1", tool_name="read_media_file",
                    content="已加载媒体文件 x.png", attachments=[fp])
    msgs = Transcript(parts=[tr]).to_messages(protocol=None, blob_store=FileBlobStore(archive))
    tool_msgs = [m for m in msgs if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].content == "已加载媒体文件 x.png"  # 纯字符串,非 block list
    assert not any(isinstance(m, HumanMessage) for m in msgs)


def test_openai_pdf_in_tool_result_degrades_to_placeholder(tmp_path):
    archive = tmp_path / "archive"
    # store a fake pdf blob
    ref = store_blob(archive, b"%PDF-1.4\n%%EOF", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="doc.pdf")
    tr = ToolResult(tool_call_id="c1", tool_name="read_media_file",
                    content="已加载 doc.pdf", attachments=[fp])
    msgs = Transcript(parts=[tr]).to_messages(protocol="openai", blob_store=FileBlobStore(archive))
    # PDF on openai → _file_part_block_or_placeholder degrades to a text block, no crash
    human_msgs = [m for m in msgs if isinstance(m, HumanMessage)]
    assert len(human_msgs) == 1
    blocks = human_msgs[0].content
    assert all(b.get("type") == "text" for b in blocks)  # image/file degraded to text
