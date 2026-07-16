"""媒体(图片/PDF)旁挂字节存储。纯字节层,零业务逻辑。

transcript 只存 ref("blob:<sha256>"),字节在 <archive_dir>/blobs/ 目录,
content-address 去重。设计见 mydocs/specs/2026-07-15-multimodal-input-design.md §2.2。
"""

from agent_lg.media.blob import MIME_TO_EXT, BlobStore, FileBlobStore, blob_path, load_blob, store_blob

__all__ = ["MIME_TO_EXT", "BlobStore", "FileBlobStore", "blob_path", "load_blob", "store_blob"]
