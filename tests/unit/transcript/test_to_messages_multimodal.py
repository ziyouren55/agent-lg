import base64

import pytest
from langchain_core.messages import HumanMessage

from agent_lg.errors import MediaUnsupportedError
from agent_lg.media.blob import FileBlobStore, store_blob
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
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(tmp_path))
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
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(tmp_path))
    blocks = msgs[0].content
    pdf_block = blocks[1]
    assert pdf_block["type"] == "file"
    assert pdf_block["source_type"] == "base64"
    assert pdf_block["mime_type"] == "application/pdf"


def test_openai_pdf_degrades_to_text_placeholder(tmp_path):
    ref = store_blob(tmp_path, b"%PDF-1.4 fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="doc.pdf")
    t = Transcript.from_parts([UserText(content="读这个"), fp])
    msgs = t.to_messages(protocol="openai", blob_store=FileBlobStore(tmp_path))
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "doc.pdf" in block["text"]


def test_dangling_blob_degrades_to_text_placeholder(tmp_path):
    fp = FilePart(mime="image/png", ref="blob:deadbeef", filename="gone.png")
    t = Transcript.from_parts([UserText(content="看图"), fp])
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(tmp_path))
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "gone.png" in block["text"]


def test_openai_image_produces_neutral_image_block(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([UserText(content="pic"), fp])
    msgs = t.to_messages(protocol="openai", blob_store=FileBlobStore(tmp_path))
    img = msgs[0].content[1]
    assert img["type"] == "image"
    assert img["source_type"] == "base64"
    assert img["mime_type"] == "image/png"


def test_filepart_alone_without_usertext_still_projects(tmp_path):
    fp = _seed_image(tmp_path)
    t = Transcript.from_parts([fp])
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(tmp_path))
    assert len(msgs) == 1
    assert msgs[0].content[0]["type"] == "image"


def test_helper_raises_media_unsupported_directly(tmp_path):
    from agent_lg.transcript._internal import _file_part_to_block
    ref = store_blob(tmp_path, b"%PDF fake", "application/pdf")
    fp = FilePart(mime="application/pdf", ref=ref, filename="d.pdf")
    with pytest.raises(MediaUnsupportedError):
        _file_part_to_block(fp, "openai", FileBlobStore(tmp_path))


def test_unknown_mime_degrades_to_text_placeholder(tmp_path):
    # 未知 mime(非 image/非 pdf)走 _file_part_to_block 最后一行 raise,
    # 被 to_messages 的 placeholder wrapper 兜住 → 文本占位,不崩。
    ref = store_blob(tmp_path, b"video-bytes", "video/mp4")
    fp = FilePart(mime="video/mp4", ref=ref, filename="clip.mp4")
    t = Transcript.from_parts([UserText(content="看视频"), fp])
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(tmp_path))
    block = msgs[0].content[1]
    assert block["type"] == "text"
    assert "clip.mp4" in block["text"]


def test_multiple_fileparts_after_one_usertext_merge_into_one_message(tmp_path):
    # UserText 后连续 2 个 FilePart 应合成一个 HumanMessage(1 text + 2 image blocks),
    # 守护 lookahead 循环的 i 指针无 off-by-one。
    ref1 = store_blob(tmp_path, b"img-one", "image/png")
    ref2 = store_blob(tmp_path, b"img-two", "image/jpeg")
    fp1 = FilePart(mime="image/png", ref=ref1, filename="a.png")
    fp2 = FilePart(mime="image/jpeg", ref=ref2, filename="b.jpg")
    t = Transcript.from_parts([UserText(content="看这两张"), fp1, fp2])
    msgs = t.to_messages(protocol="anthropic", blob_store=FileBlobStore(tmp_path))
    assert len(msgs) == 1  # 合成一个,不是三个
    blocks = msgs[0].content
    assert len(blocks) == 3  # text + image + image
    assert blocks[0] == {"type": "text", "text": "看这两张"}
    assert blocks[1]["type"] == "image" and blocks[1]["mime_type"] == "image/png"
    assert blocks[2]["type"] == "image" and blocks[2]["mime_type"] == "image/jpeg"
