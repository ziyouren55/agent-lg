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


def test_missing_file_raises_media_error(tmp_path):
    with pytest.raises(MediaError):
        parse_attachments(f"@{tmp_path / 'nope.png'}", tmp_path)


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
