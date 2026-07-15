import pytest

from agent_lg.cli.attachments import parse_attachments
from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import load_blob


def test_parse_extracts_image_path_and_cleans_text(tmp_path):
    img = tmp_path / "arch.png"
    img.write_bytes(b"\x89PNG fake")
    text, parts = parse_attachments(f"看看这张图 @{img}", tmp_path)
    assert text.strip() == "看看这张图"
    assert len(parts) == 1
    assert parts[0].mime == "image/png"
    assert parts[0].filename == "arch.png"
    assert load_blob(tmp_path, parts[0].ref) == b"\x89PNG fake"


def test_no_at_token_returns_text_unchanged_and_empty_parts(tmp_path):
    text, parts = parse_attachments("just a normal message", tmp_path)
    assert text == "just a normal message"
    assert parts == []


def test_at_token_nonexistent_path_kept_as_text(tmp_path):
    # @后不是真实文件 → 当普通文字保留，不抛错（纯文字零影响）。
    text, parts = parse_attachments("讲讲 @main 函数", tmp_path)
    assert text == "讲讲 @main 函数"
    assert parts == []


def test_unsupported_extension_raises(tmp_path):
    bad = tmp_path / "clip.mp4"
    bad.write_bytes(b"video")
    with pytest.raises(MediaUnsupportedError):
        parse_attachments(f"@{bad}", tmp_path)


def test_oversize_image_rejected(tmp_path):
    big = tmp_path / "huge.png"
    big.write_bytes(b"x" * (10 * 1024 * 1024 + 1))
    with pytest.raises(MediaError):
        parse_attachments(f"@{big}", tmp_path)


def test_at_mention_preserved_alongside_real_attachment(tmp_path):
    # 一条消息里既有 @提及（非文件）又有真图附件：提及留文字，图当附件。
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG real")
    text, parts = parse_attachments(f"@alice 看看 @{img}", tmp_path)
    assert "@alice" in text          # 提及保留
    assert str(img) not in text      # 真附件 token 被剥掉
    assert len(parts) == 1
    assert parts[0].mime == "image/png"
