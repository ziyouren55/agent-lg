"""content-address blob 存储:字节写 <archive_dir>/blobs/<sha256>.<ext>。

同内容同 hash → 天然去重,重复 store 幂等。ref 形态 "blob:<sha256>"。
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol, runtime_checkable

from agent_lg.errors import MediaError

# mime → 文件扩展名。未知 mime 落 .bin(仍可 load,只是不带语义后缀)。
MIME_TO_EXT: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
    "application/pdf": "pdf",
}
_REF_PREFIX = "blob:"


def _ext_for_mime(mime: str) -> str:
    return MIME_TO_EXT.get(mime, "bin")


def _hash_from_ref(ref: str) -> str:
    """ref "blob:<sha256>" → "<sha256>"。形态非法抛 MediaError。"""
    if not ref.startswith(_REF_PREFIX):
        raise MediaError(f"malformed blob ref: {ref!r}")
    digest = ref[len(_REF_PREFIX):]
    if not digest:
        raise MediaError(f"empty blob hash in ref: {ref!r}")
    return digest


def store_blob(archive_dir: Path, data: bytes, mime: str) -> str:
    """字节写 <archive_dir>/blobs/<sha256>.<ext>,返回 ref "blob:<sha256>"。

    content-address:同内容 → 同 hash → 同 ref;已存在(任意 ext)则跳过写(防同内容不同 mime 写多份)。
    """
    digest = hashlib.sha256(data).hexdigest()
    blobs_dir = archive_dir / "blobs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    # 幂等去重:同 digest 只要已有任意 ext 的文件就不再写(防同内容不同 mime 写多份)。
    if not any(blobs_dir.glob(f"{digest}.*")):
        (blobs_dir / f"{digest}.{_ext_for_mime(mime)}").write_bytes(data)
    return f"{_REF_PREFIX}{digest}"


def blob_path(archive_dir: Path, ref: str) -> Path:
    """ref → 磁盘路径。ext 靠 glob <sha256>.* 恢复(store 时按 mime 定的)。

    找不到任何匹配文件抛 MediaError。
    """
    digest = _hash_from_ref(ref)
    blobs_dir = archive_dir / "blobs"
    matches = sorted(blobs_dir.glob(f"{digest}.*"))
    if not matches:
        raise MediaError(f"blob not found for ref {ref!r} under {blobs_dir}")
    return matches[0]


def load_blob(archive_dir: Path, ref: str) -> bytes:
    """ref → 读回字节。ref 非法或文件缺失抛 MediaError。"""
    return blob_path(archive_dir, ref).read_bytes()


@runtime_checkable
class BlobStore(Protocol):
    """媒体字节存储抽象。内容寻址,无会话身份。"""

    def store(self, data: bytes, mime: str) -> str: ...
    def load(self, ref: str) -> bytes: ...
    def path(self, ref: str) -> Path: ...


class FileBlobStore:
    """BlobStore 文件系统实现。持有 archive_dir,转发现有自由函数。"""

    def __init__(self, archive_dir: Path) -> None:
        self._archive_dir = archive_dir

    def store(self, data: bytes, mime: str) -> str:
        return store_blob(self._archive_dir, data, mime)

    def load(self, ref: str) -> bytes:
        return load_blob(self._archive_dir, ref)

    def path(self, ref: str) -> Path:
        return blob_path(self._archive_dir, ref)
