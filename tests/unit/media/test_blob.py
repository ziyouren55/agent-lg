import pytest

from agent_lg.errors import MediaError
from agent_lg.media.blob import blob_path, load_blob, store_blob


def test_store_then_load_round_trip(tmp_path):
    data = b"\x89PNG\r\n\x1a\n fake png bytes"
    ref = store_blob(tmp_path, data, "image/png")
    assert ref.startswith("blob:")
    assert load_blob(tmp_path, ref) == data


def test_content_address_dedupes_identical_bytes(tmp_path):
    data = b"same bytes"
    ref1 = store_blob(tmp_path, data, "image/png")
    ref2 = store_blob(tmp_path, data, "image/png")
    assert ref1 == ref2
    blobs = list((tmp_path / "blobs").iterdir())
    assert len(blobs) == 1


def test_ext_derived_from_mime(tmp_path):
    ref = store_blob(tmp_path, b"pdf", "application/pdf")
    assert blob_path(tmp_path, ref).suffix == ".pdf"
    ref_jpg = store_blob(tmp_path, b"jpg", "image/jpeg")
    assert blob_path(tmp_path, ref_jpg).suffix == ".jpg"


def test_unknown_mime_uses_bin_ext(tmp_path):
    ref = store_blob(tmp_path, b"x", "application/octet-stream")
    assert blob_path(tmp_path, ref).suffix == ".bin"


def test_load_missing_blob_raises_media_error(tmp_path):
    with pytest.raises(MediaError):
        load_blob(tmp_path, "blob:deadbeef")


def test_load_malformed_ref_raises_media_error(tmp_path):
    with pytest.raises(MediaError):
        load_blob(tmp_path, "not-a-blob-ref")


def test_same_bytes_different_mime_stores_single_file(tmp_path):
    # 跨 mime 去重:同内容先 png 再 jpeg,只该存一份物理文件,ref 相同。
    data = b"identical bytes"
    ref_png = store_blob(tmp_path, data, "image/png")
    ref_jpg = store_blob(tmp_path, data, "image/jpeg")
    assert ref_png == ref_jpg
    blobs = list((tmp_path / "blobs").iterdir())
    assert len(blobs) == 1  # 只有第一次(png)那份,第二次跳过写
    assert load_blob(tmp_path, ref_png) == data


def test_empty_hash_ref_raises_media_error(tmp_path):
    from agent_lg.errors import MediaError
    with pytest.raises(MediaError):
        load_blob(tmp_path, "blob:")
