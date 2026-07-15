"""CLI `@<path>` 附件解析：从输入行提取本地图/PDF 路径 → blob → FilePart。

纯文字输入（无 @token）零影响。设计见 spec §2.3。
"""
from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from agent_lg.errors import MediaError, MediaUnsupportedError
from agent_lg.media.blob import store_blob
from agent_lg.transcript import FilePart

# 大小上限（align Anthropic）：图 ≤10MB、PDF ≤32MB（spec §4）。
_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_PDF_BYTES = 32 * 1024 * 1024
_SUPPORTED_MIMES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"}
)
_AT_TOKEN = re.compile(r"@(\S+)")


def _mime_for(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def parse_attachments(line: str, archive_dir: Path) -> tuple[str, list[FilePart]]:
    """从 line 提取 @<path> token → 读字节（校验大小+类型）→ store_blob → FilePart。

    返回 (去掉 @token 的文本, FilePart 列表)。
    路径不存在 / 读失败 → MediaError；类型不支持 → MediaUnsupportedError；
    超大 → MediaError。调用方兜底展示，不让 REPL 崩。
    """
    parts: list[FilePart] = []
    for match in _AT_TOKEN.finditer(line):
        raw = match.group(1)
        path = Path(raw).expanduser()
        if not path.is_file():
            raise MediaError(f"附件路径不存在: {raw}")
        mime = _mime_for(path)
        if mime not in _SUPPORTED_MIMES:
            raise MediaUnsupportedError(f"不支持的附件类型 {mime}: {raw}")
        data = path.read_bytes()
        cap = _MAX_PDF_BYTES if mime == "application/pdf" else _MAX_IMAGE_BYTES
        if len(data) > cap:
            raise MediaError(f"附件过大({len(data)} 字节 > {cap}): {raw}")
        ref = store_blob(archive_dir, data, mime)
        parts.append(FilePart(mime=mime, ref=ref, filename=path.name))
    cleaned = _AT_TOKEN.sub("", line).strip()
    return cleaned, parts
