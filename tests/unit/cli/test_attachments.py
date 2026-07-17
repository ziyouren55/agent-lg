import pytest

from agent_lg.cli.attachments import parse_attachments
from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import FileBlobStore, load_blob


def test_parse_extracts_image_path_and_cleans_text(tmp_path):
    img = tmp_path / "arch.png"
    img.write_bytes(b"\x89PNG fake")
    blob_store = FileBlobStore(tmp_path)
    text, parts = parse_attachments(f"看看这张图 @{img}", blob_store)
    assert text.strip() == "看看这张图"
    assert len(parts) == 1
    assert parts[0].mime == "image/png"
    assert parts[0].filename == "arch.png"
    assert load_blob(tmp_path, parts[0].ref) == b"\x89PNG fake"


def test_no_at_token_returns_text_unchanged_and_empty_parts(tmp_path):
    text, parts = parse_attachments("just a normal message", FileBlobStore(tmp_path))
    assert text == "just a normal message"
    assert parts == []


def test_at_token_nonexistent_path_kept_as_text(tmp_path):
    # @后不是真实文件 → 当普通文字保留，不抛错（纯文字零影响）。
    text, parts = parse_attachments("讲讲 @main 函数", FileBlobStore(tmp_path))
    assert text == "讲讲 @main 函数"
    assert parts == []


def test_unsupported_extension_raises(tmp_path):
    bad = tmp_path / "clip.mp4"
    bad.write_bytes(b"video")
    with pytest.raises(MediaUnsupportedError):
        parse_attachments(f"@{bad}", FileBlobStore(tmp_path))


def test_oversize_image_rejected(tmp_path):
    big = tmp_path / "huge.png"
    big.write_bytes(b"x" * (10 * 1024 * 1024 + 1))
    with pytest.raises(MediaError):
        parse_attachments(f"@{big}", FileBlobStore(tmp_path))


def test_at_mention_preserved_alongside_real_attachment(tmp_path):
    # 一条消息里既有 @提及（非文件）又有真图附件：提及留文字，图当附件。
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG real")
    text, parts = parse_attachments(f"@alice 看看 @{img}", FileBlobStore(tmp_path))
    assert "@alice" in text          # 提及保留
    assert str(img) not in text      # 真附件 token 被剥掉
    assert len(parts) == 1
    assert parts[0].mime == "image/png"


def test_at_path_with_space_in_filename(tmp_path):
    # macOS 截图式文件名（带空格）能被识别成附件。
    img = tmp_path / "截屏 2026 shot.png"
    img.write_bytes(b"\x89PNG fake")
    text, parts = parse_attachments(f"@{img} 看看这个内容", FileBlobStore(tmp_path))
    assert len(parts) == 1, f"带空格路径未识别: parts={parts}"
    assert parts[0].mime == "image/png"
    assert text.strip() == "看看这个内容", f"尾随文字处理错: {text!r}"


def test_at_quoted_path_with_space(tmp_path):
    img = tmp_path / "my pic.png"
    img.write_bytes(b"\x89PNG fake")
    text, parts = parse_attachments(f'@"{img}" 描述一下', FileBlobStore(tmp_path))
    assert len(parts) == 1
    assert text.strip() == "描述一下"


def test_at_mention_with_space_still_kept_as_text(tmp_path):
    # @提及后跟空格文字，但没有真实文件 → 全当文字保留（回退砍到空仍非文件）。
    text, parts = parse_attachments("讲讲 @main 这个函数", FileBlobStore(tmp_path))
    assert parts == []
    assert "@main" in text


def test_at_bare_path_no_space_still_works(tmp_path):
    # 向后兼容：无空格裸路径照常。
    img = tmp_path / "plain.png"
    img.write_bytes(b"\x89PNG fake")
    text, parts = parse_attachments(f"看 @{img}", FileBlobStore(tmp_path))
    assert len(parts) == 1 and text.strip() == "看"
