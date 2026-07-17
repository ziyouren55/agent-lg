"""FileBlobStore 薄封装单元测:经 store == 直接调旧自由函数。"""
from __future__ import annotations

from agent_lg.media.blob import FileBlobStore, blob_path, load_blob, store_blob


def test_file_blob_store_roundtrip(tmp_path):
    """store(data,mime) 写的 ref,load(ref) 读回原字节。"""
    bs = FileBlobStore(tmp_path)
    ref = bs.store(b"hello-bytes", "image/png")
    assert ref.startswith("blob:")
    assert bs.load(ref) == b"hello-bytes"


def test_file_blob_store_equals_free_functions(tmp_path):
    """经 store 写 == 直接 store_blob 写(同 archive_dir 同内容 → 同 ref)。"""
    bs = FileBlobStore(tmp_path)
    ref_via_store = bs.store(b"same", "image/png")
    ref_via_free = store_blob(tmp_path, b"same", "image/png")
    assert ref_via_store == ref_via_free  # 内容寻址,同字节同 ref
    assert bs.load(ref_via_store) == load_blob(tmp_path, ref_via_free)


def test_file_blob_store_path(tmp_path):
    """path(ref) 返回存在的文件路径。"""
    bs = FileBlobStore(tmp_path)
    ref = bs.store(b"x", "image/png")
    assert bs.path(ref).exists()
    assert bs.path(ref) == blob_path(tmp_path, ref)
