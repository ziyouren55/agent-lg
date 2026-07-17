import struct
import zlib

import pytest

from agent_lg.errors import MediaError, MediaUnsupportedError, ToolError
from agent_lg.media.blob import FileBlobStore
from agent_lg.tools.media_read import make_read_media_tool
from agent_lg.transcript.parts import FilePart


def _red_png(w=8, h=8) -> bytes:
    def chunk(tag, data):
        return (
            struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@pytest.mark.asyncio
async def test_read_media_file_returns_summary_and_file_part(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "archive"
    (tmp_path / "shot.png").write_bytes(_red_png())
    tool = make_read_media_tool(FileBlobStore(archive))
    # content_and_artifact tool invoked in ToolCall format returns a ToolMessage
    from langchain_core.messages import ToolMessage
    out = await tool.ainvoke(
        {"name": "read_media_file", "args": {"path": "shot.png"},
         "type": "tool_call", "id": "c1"}
    )
    assert isinstance(out, ToolMessage)
    assert "shot.png" in out.content
    assert len(out.artifact) == 1
    fp = out.artifact[0]
    assert isinstance(fp, FilePart)
    assert fp.mime == "image/png"
    assert fp.ref.startswith("blob:")
    assert fp.filename == "shot.png"
    # blob really landed on disk
    assert (archive / "blobs").is_dir()
    assert len(list((archive / "blobs").iterdir())) == 1


@pytest.mark.asyncio
async def test_read_media_file_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = make_read_media_tool(FileBlobStore(tmp_path / "archive"))
    with pytest.raises(ToolError):
        await tool.ainvoke(
            {"name": "read_media_file", "args": {"path": "nope.png"},
             "type": "tool_call", "id": "c2"}
        )


@pytest.mark.asyncio
async def test_read_media_file_escape_cwd_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tool = make_read_media_tool(FileBlobStore(tmp_path / "archive"))
    with pytest.raises(ToolError):
        await tool.ainvoke(
            {"name": "read_media_file", "args": {"path": "../outside.png"},
             "type": "tool_call", "id": "c3"}
        )


@pytest.mark.asyncio
async def test_read_media_file_unsupported_type_raises(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    tool = make_read_media_tool(FileBlobStore(tmp_path / "archive"))
    with pytest.raises((MediaUnsupportedError, MediaError, ToolError)):
        await tool.ainvoke(
            {"name": "read_media_file", "args": {"path": "clip.mp4"},
             "type": "tool_call", "id": "c4"}
        )
