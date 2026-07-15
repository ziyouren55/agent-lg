import base64

import pytest
from langchain_core.messages import HumanMessage

from agent_lg.errors import MediaUnsupportedError
from agent_lg.media.blob import store_blob
from agent_lg.transcript import FilePart, Transcript, UserText


def _seed_image(tmp_path) -> FilePart:
    ref = store_blob(tmp_path, b"raw-image-bytes", "image/png")
    return FilePart(mime="image/png", ref=ref, filename="arch.png")


def test_text_only_unchanged_when_no_protocol(tmp_path):
    t = Transcript.from_parts([UserText(content="hi"), _seed_image(tmp_path)])
    msgs = t.to_messages()
    assert len(msgs) == 1
    assert isinstance(msgs[0], HumanMessage)
    assert msgs[0].content == "hi"


def test_usertext_plus_filepart_merge_into_one_human_message(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([UserText(content="看看这张图"), fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    assert len(msgs) == 1
    hm = msgs[0]
    assert isinstance(hm, HumanMessage)
    assert isinstance(hm.content, list)
    assert hm.content[0] == {"type": "text", "text": "看看这张图"}
    img = hm.content[1]
    assert img["type"] == "image"
    assert img["source_type"] == "base64"
    assert img["mime_type"] == "image/png"
    assert base64.b64decode(img["data"]) == b"raw-image-bytes"


def test_anthropic_pdf_produces_file_block(tmp_path):
    ref = store_blob(tmp_path, b"%PDF-1.4 fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="doc.pdf")
    t = Transcript.from_parts([UserText(content="读这个"), fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    blocks = msgs[0].content
    pdf_block = blocks[1]
    assert pdf_block["type"] == "file"
    assert pdf_block["source_type"] == "base64"
    assert pdf_block["mime_type"] == "application/pdf"


def test_openai_pdf_degrades_to_text_placeholder(tmp_path):
    ref = store_blob(tmp_path, b"%PDF-1.4 fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="doc.pdf")
    t = Transcript.from_parts([UserText(content="读这个"), fp])
    msgs = t.to_messages(protocol="openai", archive_dir=tmp_path)
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "doc.pdf" in block["text"]


def test_dangling_blob_degrades_to_text_placeholder(tmp_path):
    fp = FilePart(mime="image/png", ref="blob:deadbeef", filename="gone.png")
    t = Transcript.from_parts([UserText(content="看图"), fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "gone.png" in block["text"]


def test_openai_image_produces_neutral_image_block(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([UserText(content="pic"), fp])
    msgs = t.to_messages(protocol="openai", archive_dir=tmp_path)
    img = msgs[0].content[1]
    assert img["type"] == "image"
    assert img["source_type"] == "base64"
    assert img["mime_type"] == "image/png"


def test_filepart_alone_without_usertext_still_projects(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([fp])
    msgs = t.to_messages(protocol="anthropic", archive_dir=tmp_path)
    assert len(msgs) == 1
    assert msgs[0].content[0]["type"] == "image"


def test_helper_raises_media_unsupported_directly(tmp_path):
    from agent_lg.transcript._internal import _file_part_to_block
    ref = store_blob(tmp_path, b"%PDF fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="d.pdf")
    with pytest.raises(MediaUnsupportedError):
        _file_part_to_block(fp, "openai", tmp_path)
